"""Tests: CLI parsing, config schema/validation, state transitions,
error-parsing regression (filename-402), metrics, backup, layout.
Run: python -m pytest tests/  or plain: python tests/test_sori.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sori.audio import (articulation_cps, backup_create, backup_verify,
                        silence_ratio)
from sori.cli import build_parser, main
from sori.config import (DEFAULTS, Layout, load_character, parse_yaml,
                         template_yaml, validate)
from sori.dataset import parse_http_stop
from sori.errors import ConfigError, StateError
from sori.state import State
from sori.tts import split_clauses


def test_http_stop_filename_not_misparsed():
    assert parse_http_stop(0, "wrote data/wav/clip_402.wav ok",
                           ["data/wav/clip_402.wav"]) is None
    assert parse_http_stop(1, "error writing clip_403.wav",
                           ["clip_403.wav"]) is None
    assert parse_http_stop(1, "HTTP 402 insufficient credit", []) == 402
    assert parse_http_stop(1, "status_code: 429 rate limited", []) == 429


def test_metrics_synthetic():
    sr = 32000
    tone = (np.sin(2 * np.pi * 200 * np.arange(sr) / sr) * 16000).astype(np.int16)
    y = np.concatenate([tone, np.zeros(sr, dtype=np.int16)])
    assert abs(silence_ratio(y) - 0.5) < 0.05
    assert abs(articulation_cps(y, "abcdefgh") - 8.0) < 0.5


def test_clause_split():
    assert split_clauses("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert split_clauses("single clause") == ["single clause"]


def test_backup_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        (src / "wav").mkdir(parents=True)
        wavfile.write(str(src / "wav" / "a.wav"), 32000,
                      np.zeros(3200, dtype=np.int16))
        (src / "train.list").write_text("x|y|ko|text\n", encoding="utf-8")
        dst = Path(td) / "backup"
        assert backup_create(src, dst) == 0
        assert backup_verify(dst) == 0
        (dst / "train.list").write_text("tampered\n", encoding="utf-8")
        assert backup_verify(dst) == 1


def test_config_template_valid_and_defaults():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "demo"
        base.mkdir()
        (base / "character.yaml").write_text(template_yaml("demo"),
                                            encoding="utf-8")
        cfg, layout = load_character("demo", root=base)
        assert cfg["training"]["s2_epochs"] == 6
        assert cfg["training"]["s1_checkpoints"] == [5, 10, 15]
        assert cfg["generation"]["modes"] == {"ko": "clause", "zh": "whole"}
        assert cfg["generation"]["text_split_method"] == "cut5"
        assert cfg["preprocess"]["internal_cap_s"] == 0.35
        assert layout.trim_list == base / "data" / "trim" / "train.list"
        assert layout.raw_wav == base / "data" / "raw" / "wav"


def test_config_validation_errors_human_readable():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "demo"
        base.mkdir()
        (base / "character.yaml").write_text(
            "name: demo\nbogus_key: 1\n", encoding="utf-8")
        try:
            load_character("demo", root=base)
            raise AssertionError("should have raised")
        except ConfigError as e:
            assert "bogus_key" in str(e)
        (base / "character.yaml").write_text(
            "name: demo\ntraining:\n  s2_epochs: -1\n"
            "generation:\n  text_split_method: cut1\n", encoding="utf-8")
        try:
            load_character("demo", root=base)
            raise AssertionError("should have raised")
        except ConfigError as e:
            assert "s2_epochs" in str(e) and "cut5" in str(e)


def test_config_yaml_subset_roundtrip():
    data = parse_yaml(template_yaml("demo"))
    assert data["languages"] == ["ko", "zh"]
    assert data["hosts"]["train"]["kind"] == "local"
    assert data["audition"]["combos"]["A"] == [15, 6]
    cfg = {**DEFAULTS, "name": "demo"}
    cfg["references"] = {k: {**v, "text": "spoken"}
                         for k, v in DEFAULTS["references"].items()}
    assert validate(cfg) == []


def test_legacy_config_still_loads():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "demo"
        base.mkdir()
        (base / "config.yaml").write_text(
            "name: demo\ngptsovits_dir: /opt/gsv\ntrain_host: my-pc\n"
            "train_user: YOU\ntrain:\n  s2_epochs: 6\n"
            "generate:\n  ref_ko: data/ref.wav\n  ref_ko_text: hello\n"
            "  ref_zh: data/zh.wav\n  ref_zh_text: hi\n"
            "audition:\n  ko_text: fixed ko\n  zh_text: fixed zh\n",
            encoding="utf-8")
        cfg, _ = load_character("demo", root=base)
        assert cfg["hosts"]["train"]["kind"] == "ssh"
        assert cfg["hosts"]["train"]["host"] == "my-pc"
        assert cfg["references"]["zh"]["path"] == "data/zh.wav"
        assert cfg["audition"]["sentences"]["ko"] == "fixed ko"


def test_state_machine_order_and_invalidation():
    with tempfile.TemporaryDirectory() as td:
        layout = Layout(Path(td) / "demo").ensure()
        st = State(layout)
        assert st.current is None
        try:
            st.require("train")
            raise AssertionError("should refuse out-of-order")
        except StateError as e:
            assert "preprocessed" in str(e)
        assert st.require("train", force=True) is True
        st.record("dataset", outputs=["x"])
        st.record("preprocessed")
        st.record("trained")
        assert st.current == "trained"
        assert st.summary()["next"].startswith("sori sweep")
        dropped = st.record("dataset")
        assert set(dropped) == {"preprocessed", "trained"}
        assert st.current == "dataset"
        assert State(layout).current == "dataset"
        data = json.loads(layout.state.read_text(encoding="utf-8"))
        assert "at" in data["stages"]["dataset"]


def test_cli_parsing_all_subcommands():
    parser = build_parser()
    cases = [
        ["init-character", "demo"],
        ["capture", "--character", "demo"],
        ["import", "--character", "demo", "--input", "x.mp4",
         "--language", "ko"],
        ["preprocess", "--character", "demo"],
        ["train", "--character", "demo"],
        ["sweep", "--character", "demo", "--s1", "a.ckpt", "--s2", "b.pth"],
        ["audition", "--character", "demo", "--label", "A",
         "--s1", "a.ckpt", "--s2", "b.pth"],
        ["approve", "--character", "demo"],
        ["generate", "--text", "hello"],
        ["score", "--dir", "audition"],
        ["backup", "verify", "--dir", "backup/x"],
        ["benchmark", "--character", "demo"],
        ["setup-pc", "--base", "/tmp/x"],
        ["doctor"],
        ["status"],
    ]
    for argv in cases:
        assert callable(parser.parse_args(argv).fn), argv


def test_cli_status_and_doctor_smoke():
    assert main(["status"]) == 0
    assert main(["doctor"]) in (0, 1)



def test_cli_parsing_03_commands():
    parser = build_parser()
    cases = [
        ["serve"], ["serve", "--port", "9999", "--idle-timeout", "60"],
        ["generate", "--text", "hi", "--resident"],
        ["import", "--character", "demo", "--input", "x.mp4",
         "--language", "ko", "--separate", "--transcribe", "whisper"],
        ["benchmark", "--character", "demo", "--resident"],
    ]
    for argv in cases:
        assert callable(parser.parse_args(argv).fn), argv


def _demo_cfg_layout(td):
    base = Path(td) / "demo"
    base.mkdir(parents=True)
    (base / "character.yaml").write_text(template_yaml("demo"),
                                         encoding="utf-8")
    cfg, layout = load_character("demo", root=base)
    layout.ensure()
    return cfg, layout


def test_fish_capture_adapter_mocked():
    """Fish adapter stays first-class: mocked helper, no network."""
    import os
    from sori import dataset
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        helper = Path(td) / "fake_fish.py"
        helper.write_text(
            "import sys, numpy as np\n"
            "from scipy.io import wavfile\n"
            "out = sys.argv[sys.argv.index('--output') + 1]\n"
            "sr = 32000\n"
            "y = (np.sin(2*np.pi*220*np.arange(sr*3)/sr)*12000)"
            ".astype(np.int16)\n"
            "wavfile.write(out, sr, y)\n"
            "print('ok clip_402.wav')\n", encoding="utf-8")
        sentences = Path(td) / "sentences.txt"
        sentences.write_text("ko|calm|hello world this is a test.\n"
                             "zh|calm|test chinese sentence here.\n",
                             encoding="utf-8")
        os.environ["FISH_REFERENCE_ID"] = "test-only"
        os.environ["FISH_HELPER"] = str(helper)
        try:
            out = dataset.capture(cfg, layout, sentences,
                                  model="s3-pro-free")
            assert out == [layout.raw_list]
            rows = layout.raw_list.read_text(encoding="utf-8").splitlines()
            assert len(rows) == 2
            # resume: valid clips skipped, still listed
            dataset.capture(cfg, layout, sentences, model="s3-pro")
            # API stop: explicit HTTP status + non-zero exit
            helper.write_text(
                "import sys; print('HTTP 402 insufficient credit');"
                " sys.exit(1)\n", encoding="utf-8")
            for wav in layout.raw_wav.glob("*.wav"):
                wav.unlink()
            try:
                dataset.capture(cfg, layout, sentences)
                raise AssertionError("should stop on HTTP 402")
            except SoriError as e:
                assert "402" in str(e)
        finally:
            os.environ.pop("FISH_REFERENCE_ID", None)
            os.environ.pop("FISH_HELPER", None)


def test_resident_engine_reuses_model():
    from sori.resident import ResidentEngine
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        loads = []
        engine = ResidentEngine(
            loader=lambda c, l, d: loads.append(d) or object(),
            renderer=lambda c, l, t, text, lang: (
                32000, np.zeros(32000, dtype=np.int16)))
        _, _, s1 = engine.generate(cfg, layout, "hi", "ko", device="cpu")
        _, _, s2 = engine.generate(cfg, layout, "hi again", "ko",
                                   device="cpu")
        assert len(loads) == 1 and s2["resident"] is True
        assert s1["loads"] == s2["loads"] == 1
        # weight change reloads
        cfg["generation"]["s1_weights"] = "weights/other.ckpt"
        engine.generate(cfg, layout, "hi", "ko", device="cpu")
        assert len(loads) == 2


def test_resident_server_ping_request_idle():
    import threading
    from sori.resident import request, serve
    port = 18799
    t = threading.Thread(
        target=serve, kwargs={"port": port, "idle_timeout_s": 2,
                              "handler": lambda req: {"ok": True,
                                                      "echo": req["text"]}},
        daemon=True)
    t.start()
    import time
    for _ in range(50):
        try:
            assert request({"ping": True}, port=port, timeout=1)["pong"]
            break
        except OSError:
            time.sleep(0.1)
    assert request({"text": "hello"}, port=port)["echo"] == "hello"
    t.join(timeout=5)
    assert not t.is_alive()  # idle timeout exited


def test_import_synthetic_with_transcribe_cmd():
    from sori import dataset
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        sr = 32000
        tone = (np.sin(2 * np.pi * 200 * np.arange(sr * 4) / sr)
                * 12000).astype(np.int16)
        y = np.concatenate([tone, np.zeros(sr, dtype=np.int16), tone])
        src = Path(td) / "src.wav"
        wavfile.write(str(src), sr, y)
        out = dataset.import_audio(
            cfg, layout, str(src), "ko",
            # echo is a shell builtin on Windows (no echo.exe)
            transcribe_cmd=(f'"{sys.executable}" -c '
                            '"print(\'imported sentence\')"'))
        assert out == [layout.import_list]
        rows = layout.import_list.read_text(encoding="utf-8").splitlines()
        assert rows and "imported sentence" in rows[0]


def test_import_missing_extra_graceful():
    from sori.dataset import _require_extra
    from sori.errors import SoriError
    try:
        _require_extra("definitely_not_a_real_module_xyz")
        raise AssertionError("should raise")
    except SoriError as e:
        assert "sori[import]" in str(e)


def test_status_metrics_summary():
    from sori.cli import _metrics_summary
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        assert _metrics_summary(layout) is None
        layout.reports.mkdir(parents=True, exist_ok=True)
        (layout.reports / "sweep.json").write_text(json.dumps({
            "rows": [{"config": "a", "cosine": 0.9,
                      "articulation_error_pct": 13.0}]}),
            encoding="utf-8")
        summary = _metrics_summary(layout)
        assert "cos=0.900" in summary and "+13.0%" in summary


def test_config_validate_bad_types_never_crashes():
    import copy
    base = copy.deepcopy(DEFAULTS)
    base["name"] = "demo"
    for ref in base["references"].values():
        ref["text"] = "spoken"
    bad = [
        ("generation", "temperature", "hot"),
        ("generation", "temperature", True),
        ("generation", "top_p", 99),
        ("generation", "top_k", True),
        ("generation", "seed", "x"),
        ("generation", "clause_pause_s", -1),
        ("generation", "device", "gpu"),
        ("training", "s1_epochs", True),
        ("training", "s1_checkpoints", [99]),
        ("training", "s1_checkpoints", [15, 5, 5]),
        ("capture", "parallel", 0),
        ("capture", "speed", -1),
        ("metrics", "cosine_min", 2),
    ]
    for section, key, value in bad:
        cfg = copy.deepcopy(base)
        cfg[section][key] = value
        problems = validate(cfg)  # must not raise
        assert problems, (section, key, value)
    cfg = copy.deepcopy(base)
    cfg["languages"] = ["ko", "ko"]
    assert any("duplicates" in p for p in validate(cfg))
    cfg = copy.deepcopy(base)
    cfg["audition"]["heldout"] = {"ko": "one sentence"}
    assert any("heldout" in p for p in validate(cfg))
    cfg = copy.deepcopy(base)
    cfg["audition"]["combos"] = {"A": "x"}
    assert any("combos" in p for p in validate(cfg))


def test_yaml_inline_quoted_commas_and_escapes():
    assert parse_yaml("\ufeffname: demo") == {"name": "demo"}  # BOM
    assert parse_yaml('a: [1, "x,y"]') == {"a": [1, "x,y"]}
    from sori.config import dump_yaml
    data = {"text": 'say "hi": ok \\ path'}
    assert parse_yaml("\n".join(dump_yaml(data))) == data


def test_state_corrupt_file_sanitized():
    for payload in ({"stages": []}, {"stages": "dataset"},
                    {"stages": {}}, {"character": "x",
                                      "stages": {"bogus": {},
                                                 "dataset": "yes"}}):
        with tempfile.TemporaryDirectory() as td:
            layout = Layout(Path(td) / "demo")
            layout.root.mkdir(parents=True)
            layout.state.write_text(json.dumps(payload), encoding="utf-8")
            st = State(layout)  # must not raise
            assert st.current is None
            assert st.summary()["character"] == "demo"


def test_status_unknown_character_errors():
    assert main(["status", "--character",
                 "no-such-character-xyz"]) == 2


def test_resident_shutdown_and_traceback():
    import threading
    import time
    from sori.resident import request, serve, stop_server

    def boom(req):
        raise RuntimeError("kaboom")

    port = 18798
    t = threading.Thread(
        target=serve, kwargs={"port": port, "idle_timeout_s": 0,
                              "handler": boom}, daemon=True)
    t.start()
    for _ in range(50):
        try:
            if request({"ping": True}, port=port, timeout=1).get("pong"):
                break
        except OSError:
            time.sleep(0.1)
    resp = request({"text": "x"}, port=port)
    assert resp["ok"] is False and "kaboom" in resp["error"]
    assert "RuntimeError" in resp["traceback"]
    assert stop_server(port=port) is True
    t.join(timeout=5)
    assert not t.is_alive()
    assert stop_server(port=port) is False  # already gone


def test_benchmark_peak_rss_platform_safe():
    from sori.evaluate import _peak_rss_gb
    v = _peak_rss_gb()  # must not raise on any platform
    assert v is None or v > 0

def test_torch_spec_by_python_version():
    from sori.setup_env import torch_spec
    assert torch_spec((3, 11, 9))[0] == "torch==2.7.1+cu126"
    assert torch_spec((3, 12, 3))[0] == "torch==2.7.1+cu126"
    t, ta, idx = torch_spec((3, 14, 11))
    assert t == "torch==2.11.0+cu128" and ta.endswith("+cu128")
    assert idx.endswith("/cu128")


def test_audit_032_regressions():
    # metrics/setup_env missing imports (NameError paths)
    import sori.metrics as metrics
    import sori.setup_env as setup_env
    assert hasattr(metrics, "sys") and hasattr(setup_env, "urllib")
    assert hasattr(setup_env, "zipfile")
    # float wav scoring must not zero out
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "f.wav"
        wavfile.write(str(f), 32000,
                      (0.5 * np.sin(np.linspace(0, 600, 32000))).astype("float32"))
        m = metrics.score_clip(f, "hello world test")
        assert m["duration_s"] == 1.0 and m["silence_ratio"] < 0.5
    # pareto tolerates None metrics
    rows = [{"config": "a", "articulation_error_pct": None, "cosine": 0.9},
            {"config": "b", "articulation_error_pct": 3.0, "cosine": 0.9}]
    assert [r["config"] for r in metrics.pareto(rows)] == ["b"]
    # reference fallback carries its own language
    from sori.config import DEFAULTS, Layout
    from sori.evaluate import _reference
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    cfg["references"] = {"ko": {"path": "refs/ref-ko.wav", "text": "x"}}
    _, _, lang = _reference(cfg, Layout("/tmp/x"), "zh")
    assert lang == "ko"
    # duplicate yaml keys rejected; custom combo names allowed
    try:
        parse_yaml("name: a\nname: b\n")
        raise AssertionError("duplicate key accepted")
    except ConfigError:
        pass
    cfg2 = copy.deepcopy(DEFAULTS)
    cfg2["name"] = "x"
    cfg2["references"]["ko"]["text"] = cfg2["references"]["zh"]["text"] = "t"
    cfg2["audition"]["combos"]["D"] = [5, 6]
    from sori.config import _merge
    assert _merge(DEFAULTS, {"audition": {"combos": {"D": [5, 6]}}})[
        "audition"]["combos"]["D"] == [5, 6]
    # malformed train list raises with line number
    from sori.audio import read_train_list
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "bad.list"
        f.write_text("only|three|fields\n", encoding="utf-8")
        try:
            read_train_list(f)
            raise AssertionError("bad list accepted")
        except ValueError as e:
            assert ":1:" in str(e)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
