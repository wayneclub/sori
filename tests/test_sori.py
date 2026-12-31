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



def test_subtitle_parse_and_segments():
    from sori.dataset import parse_subtitles, subtitle_segments
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        srt = Path(td) / "x.srt"
        srt.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\n<i>Hello</i> there\n\n"
            "2\n00:00:02,200 --> 00:00:04,500\nthis is a test\n\n"
            "3\n00:00:20,000 --> 00:00:21,000\ntoo short tail\n",
            encoding="utf-8")
        cues = parse_subtitles(srt)
        assert [c["text"] for c in cues][0] == "Hello there"
        segs = subtitle_segments(cues, duration=30)
        assert segs == [(0.0, 4.5, "Hello there this is a test")]
        # cues past media end clipped/dropped
        assert subtitle_segments(cues, duration=3.5)[0][1] == 3.5
        vtt = Path(td) / "x.vtt"
        vtt.write_text("WEBVTT\n\nNOTE ignore\n\ncue1\n"
                       "00:01.000 --> 00:04.500 align:start\n"
                       "Hello &amp; welcome\n", encoding="utf-8")
        assert parse_subtitles(vtt)[0]["text"] == "Hello & welcome"
        bad = Path(td) / "bad.srt"
        bad.write_text("1\nnot a timing line\ntext\n", encoding="utf-8")
        try:
            parse_subtitles(bad)
            raise AssertionError("bad subtitles accepted")
        except SoriError as e:
            assert "bad.srt" in str(e)
        # long cue splits proportionally
        long_cues = [{"start": 0.0, "end": 12.0,
                      "text": "one two three four five six"}]
        parts = subtitle_segments(long_cues)
        assert len(parts) == 2 and parts[0][1] == 6.0
        assert "one" in parts[0][2] and "six" in parts[1][2]


def _voice(f0, sec, sr=32000):
    t = np.arange(int(sr * sec)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3, 4))
    return (y / np.abs(y).max() * 12000).astype(np.int16)


def test_import_subtitles_diarize_and_preprocess_merge():
    from sori import dataset
    sr = 32000
    y = np.concatenate([_voice(110, 4), np.zeros(sr, np.int16),
                        _voice(320, 4), np.zeros(sr, np.int16),
                        _voice(110, 4)])
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        src = Path(td) / "src.wav"
        wavfile.write(str(src), sr, y)
        srt = Path(td) / "x.srt"
        srt.write_text(
            "1\n00:00:00,000 --> 00:00:04,000\nspeaker a first\n\n"
            "2\n00:00:05,000 --> 00:00:09,000\nspeaker b line\n\n"
            "3\n00:00:10,000 --> 00:00:14,000\nspeaker a second\n",
            encoding="utf-8")
        out = dataset.import_audio(cfg, layout, str(src), "ko",
                                   subtitles=str(srt), diarize=True)
        assert out == [layout.import_list]
        rows = layout.import_list.read_text(encoding="utf-8")
        assert "speaker a first" in rows and "speaker a second" in rows
        assert "speaker b" not in rows  # other speaker rejected
        rejected = list((layout.import_work / "rejected").glob("*.wav"))
        assert len(rejected) == 1
        # import-only dataset flows into preprocess (merged lists)
        dataset.preprocess(cfg, layout)
        assert len(layout.trim_list.read_text(
            encoding="utf-8").splitlines()) == 2
        # explicit speaker count + keep rank, bad rank errors
        from sori.dataset import cluster_speakers, diarize_clips
        from sori.errors import SoriError
        embs = [np.array([1.0, 0]), np.array([0.99, 0.1]),
                np.array([0.0, 1.0])]
        assert cluster_speakers(embs) == [0, 0, 1]
        clips = sorted(layout.raw_wav.glob("*.wav"))
        try:
            diarize_clips(clips, [4.0] * len(clips), keep=9)
            raise AssertionError("bad keep rank accepted")
        except SoriError:
            pass


def test_speech_rate_and_dtype_sr_metrics():
    from sori.audio import speech_rate_cps, to_int16
    from sori.metrics import rate_error_pct, score_clip
    sr = 16000  # non-32k clip: rates must use the file's own rate
    tone = (np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
            * 16000).astype(np.int16)
    y = np.concatenate([tone, np.zeros(sr, dtype=np.int16)])
    assert abs(speech_rate_cps(y, "abcdefgh", sr=sr) - 4.0) < 0.3
    with tempfile.TemporaryDirectory() as td:
        for name, rate, data in (
                ("a.wav", sr, y),
                ("b.wav", 32000,
                 np.concatenate([np.sin(np.linspace(0, 600, 32000)),
                                 np.zeros(32000)]).astype("float32")
                 * 0.5),
                ("c.wav", 32000,
                 (np.concatenate([np.sin(np.linspace(0, 600, 32000)),
                                  np.zeros(32000)]) * 2 ** 30)
                 .astype("int32"))):
            p = Path(td) / name
            wavfile.write(str(p), rate, data)
            m = score_clip(p, "abcdefgh")
            assert m["duration_s"] == 2.0, (name, m)
            assert abs(m["articulation_cps"] - 8.0) < 0.5, (name, m)
            assert abs(m["speech_rate_cps"] - 4.0) < 0.3, (name, m)
            assert m["voiced_s"] == 1.0 and m["pause_s"] == 1.0
    assert rate_error_pct(8.8, 8.0) == 10.0
    assert rate_error_pct(0, 8.0) is None
    assert to_int16(np.array([0, 128, 255], dtype=np.uint8))[1] == 0


def test_resident_error_paths():
    import socket
    import threading
    from sori.errors import SoriError
    from sori.resident import _handle, ensure_server, request, serve
    for fn in (lambda: request({"ping": True}, port=99999),
               lambda: serve(port=0),
               lambda: ensure_server(port=-1)):
        try:
            fn()
            raise AssertionError("bad port accepted")
        except SoriError:
            pass
    # non-sori garbage on the port -> clean error, not JSON traceback
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))  # ephemeral: fixed ports flake on rerun
    srv.listen(1)
    garbage_port = srv.getsockname()[1]

    def garbage():
        conn, _ = srv.accept()
        conn.recv(4096)
        conn.sendall(b"hello\n")
        conn.close()
        srv.close()
    threading.Thread(target=garbage, daemon=True).start()
    try:
        request({"ping": True}, port=garbage_port, timeout=2)
        raise AssertionError("garbage reply accepted")
    except SoriError as e:
        assert "not a sori" in str(e)
    # request field types validated before touching the engine
    try:
        _handle(None, {"character": 1, "text": "x", "output": "y"})
        raise AssertionError("non-string character accepted")
    except SoriError:
        pass


def test_remote_validation_and_zip_exact():
    import zipfile
    from sori import remote
    from sori.errors import SoriError
    cfg = {"name": "demo", "training": {"exp_name": "../evil"}}
    try:
        remote.exp_name(cfg)
        raise AssertionError("evil exp_name accepted")
    except SoriError:
        pass
    try:
        remote._validate_stages(["s2", "bogus; rm -rf"])
        raise AssertionError("unknown stage accepted")
    except SoriError:
        pass
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        layout.trim_wav.mkdir(parents=True, exist_ok=True)
        keep = layout.trim_wav / "clip_001.wav"
        wavfile.write(str(keep), 32000, _voice(150, 1))
        stray = layout.trim_wav / "stray.wav"
        wavfile.write(str(stray), 32000, _voice(150, 1))
        layout.trim_list.write_text(f"{keep}|demo|ko|hello\n",
                                    encoding="utf-8")
        zpath = remote.build_data_zip(cfg, layout, "demo600")
        names = zipfile.ZipFile(zpath).namelist()
        assert "wav/clip_001.wav" in names
        assert "wav/stray.wav" not in names  # exactly the listed clips
        layout.trim_list.write_text(
            f"{layout.trim_wav}/missing.wav|demo|ko|hello\n",
            encoding="utf-8")
        try:
            remote.build_data_zip(cfg, layout, "demo600")
            raise AssertionError("missing clip accepted")
        except SoriError:
            pass
    # ssh shell-unsafe host values rejected
    bad = {"hosts": {"train": {"kind": "ssh", "host": "pc;evil",
                               "user": "", "remote_dir": "C:/x",
                               "ssh_options": "", "venv_python": "py"}}}
    try:
        remote.Remote(bad, execute=False)
        raise AssertionError("unsafe host accepted")
    except SoriError:
        pass


def test_capture_and_import_option_guards():
    import os
    from sori import dataset
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        os.environ["FISH_REFERENCE_ID"] = "test-only"
        helper = Path(td) / "h.py"
        helper.write_text("pass\n", encoding="utf-8")
        os.environ["FISH_HELPER"] = str(helper)
        try:
            for kwargs, needle in (
                    ({"sentences_path": Path(td) / "nope.txt"},
                     "not found"),):
                try:
                    dataset.capture(cfg, layout, **kwargs)
                    raise AssertionError("missing sentences accepted")
                except SoriError as e:
                    assert needle in str(e)
            empty = Path(td) / "empty.txt"
            empty.write_text("# nothing\n", encoding="utf-8")
            try:
                dataset.capture(cfg, layout, empty)
                raise AssertionError("empty sentences accepted")
            except SoriError:
                pass
            wrong = Path(td) / "wrong.txt"
            wrong.write_text("fr|calm|bonjour le monde ici\n",
                             encoding="utf-8")
            try:
                dataset.capture(cfg, layout, wrong)
                raise AssertionError("unknown language accepted")
            except SoriError as e:
                assert "fr" in str(e)
        finally:
            os.environ.pop("FISH_REFERENCE_ID", None)
            os.environ.pop("FISH_HELPER", None)
        for kwargs in ({"separate": True, "vocal_isolation_cmd": "x"},
                       {"transcribe": "whisper",
                        "transcribe_cmd": "x"},
                       {"segment_min_s": 9, "segment_max_s": 3},
                       {"diarize_threshold": 2.0}):
            try:
                dataset.import_audio(cfg, layout, "x.wav", "ko",
                                     **kwargs)
                raise AssertionError(f"bad import options {kwargs}")
            except SoriError:
                pass


def test_score_dir_and_sweep_guards():
    from sori import evaluate
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        try:
            evaluate.score_dir(Path(td) / "nope")
            raise AssertionError("missing dir accepted")
        except SoriError:
            pass
        try:
            evaluate.score_dir(td)  # no wavs
            raise AssertionError("empty dir accepted")
        except SoriError:
            pass
        wavfile.write(str(Path(td) / "a-ko.wav"), 32000, _voice(150, 1))
        rows = evaluate.score_dir(td, out=str(Path(td) / "s.json"))
        data = json.loads(Path(rows[0]).read_text(encoding="utf-8"))
        assert "speech_rate_cps" in data[0]
        bad = Path(td) / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        try:
            evaluate.score_dir(td, manifest_path=bad)
            raise AssertionError("bad manifest accepted")
        except SoriError:
            pass


def test_cli_import_new_options_parse():
    parser = build_parser()
    args = parser.parse_args(
        ["import", "--character", "demo", "--input", "x.mp4",
         "--language", "ko", "--subtitles", "x.srt", "--diarize",
         "--speakers", "2", "--keep-speaker", "1",
         "--segment-min-s", "2.5", "--segment-max-s", "6"])
    assert args.subtitles == "x.srt" and args.diarize
    assert args.speakers == 2 and args.keep_speaker == "1"



def test_tts_gen_chdirs_into_checkout():
    import os
    from sori.tts import _gen
    seen = {}

    class FakeTTS:
        _sori_gptsovits_dir = None

        def run(self, req):
            seen["cwd"] = os.getcwd()
            yield 32000, np.zeros(3200, dtype=np.int16)
    with tempfile.TemporaryDirectory() as td:
        fake = FakeTTS()
        fake._sori_gptsovits_dir = td
        before = os.getcwd()
        sr, y = _gen(fake, "hello", "zh", "ref.wav", "ref", "zh")
        assert sr == 32000 and len(y) == 3200
        assert Path(seen["cwd"]).resolve() == Path(td).resolve()
        assert os.getcwd() == before


def test_audit_034_audio_and_config():
    import copy
    from sori.audio import (frame_silence, is_valid_clip, read_train_list,
                            to_int16, trim_clip)
    from sori.config import _merge, dump_yaml
    from sori.errors import SoriError
    # unsigned/int8/float dtype normalization (uint32 centre, int8 scale)
    assert to_int16(np.array([0, 2 ** 31, 2 ** 32 - 1],
                             dtype=np.uint32)).tolist() == \
        [-32768, 0, 32767]
    assert to_int16(np.array([-128, 0, 127], dtype=np.int8)).tolist() == \
        [-32768, 0, 32512]
    assert to_int16(np.array([np.nan, np.inf, -np.inf],
                             dtype=np.float32)).tolist() == \
        [0, 32767, -32767]
    # fast PCM clip validation agrees with the probe rules
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.wav"
        wavfile.write(str(good), 32000, _voice(150, 1))
        assert is_valid_clip(good)
        silent = Path(td) / "silent.wav"
        wavfile.write(str(silent), 32000, np.zeros(32000, np.int16))
        assert not is_valid_clip(silent)
        wrong_sr = Path(td) / "sr.wav"
        wavfile.write(str(wrong_sr), 16000, _voice(150, 1, sr=16000))
        assert not is_valid_clip(wrong_sr)
        stereo = Path(td) / "stereo.wav"
        wavfile.write(str(stereo), 32000,
                      np.stack([_voice(150, 1)] * 2, axis=1))
        assert not is_valid_clip(stereo)
        # backup: a pre-existing SHA256SUMS.txt must not self-invalidate
        src = Path(td) / "src"
        src.mkdir()
        (src / "SHA256SUMS.txt").write_text("stale\n", encoding="utf-8")
        (src / "a.txt").write_text("hi", encoding="utf-8")
        assert backup_create(src, Path(td) / "dst") == 0
        # train list: BOM tolerated, empty fields rejected
        lst = Path(td) / "t.list"
        lst.write_bytes(b"\xef\xbb\xbfx.wav|demo|ko|hello\n")
        assert read_train_list(lst)[0][0] == "x.wav"
        lst.write_text("x.wav|demo|ko|\n", encoding="utf-8")
        try:
            read_train_list(lst)
            raise AssertionError("empty text accepted")
        except ValueError:
            pass
    # frame_silence mask unchanged by the mean-square rewrite
    y = np.concatenate([_voice(150, 1), np.zeros(32000, np.int16)])
    sil = frame_silence(y)
    assert not sil[:90].any() and sil[110:].all()
    try:
        trim_clip(y, head_s=float("nan"))
        raise AssertionError("nan trim accepted")
    except ValueError:
        pass
    # YAML: same-indent block list, scalar-looking strings round-trip
    assert parse_yaml("languages:\n- ko\n- zh\n") == \
        {"languages": ["ko", "zh"]}
    for s in ("123", "true", "~", "1.5", " lead", "trail ", "- x"):
        data = {"k": s}
        assert parse_yaml("\n".join(dump_yaml(data))) == data, s
    # partial references merge keeps the other language's default
    merged = _merge(DEFAULTS, {"references": {"ko": {"text": "x"}}})
    assert set(merged["references"]) == {"ko", "zh"}
    # NaN/inf never validate; bad name/base_model rejected
    cfg = copy.deepcopy(DEFAULTS)
    cfg["name"] = "demo"
    for ref in cfg["references"].values():
        ref["text"] = "spoken"
    assert validate(cfg) == []
    for section, key, value in (
            ("generation", "clause_pause_s", float("nan")),
            ("preprocess", "head_s", float("inf")),
            ("metrics", "f0_error_pct_max", float("nan")),
            ("training", "base_model", "v2")):
        bad = copy.deepcopy(cfg)
        bad[section][key] = value
        assert validate(bad), (section, key)
    bad = copy.deepcopy(cfg)
    bad["name"] = "../evil"
    assert validate(bad)
    # top-level non-mapping config is a clean ConfigError
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "demo"
        base.mkdir()
        (base / "character.yaml").write_text("- a\n- b\n",
                                            encoding="utf-8")
        try:
            load_character("demo", root=base)
            raise AssertionError("list config accepted")
        except ConfigError:
            pass
    assert SoriError is not None


def test_audit_034_evaluate_remote_resident():
    from sori import evaluate, remote
    from sori.errors import SoriError
    from sori.resident import ResidentEngine
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        # audition label traversal / empty sentences / bad params all
        # fail before any model load
        for kwargs in ({"label": "../evil", "s1": "a", "s2": "b"},
                       {"label": "A", "s1": "a", "s2": "b",
                        "temperature": 0},
                       {"label": "A", "s1": "a", "s2": "b",
                        "device": "gpu"}):
            try:
                evaluate.audition(cfg, layout, **kwargs)
                raise AssertionError(f"bad audition {kwargs}")
            except SoriError:
                pass
        cfg["audition"]["sentences"] = {"ko": "", "zh": ""}
        try:
            evaluate.audition(cfg, layout, "A", "a", "b")
            raise AssertionError("empty audition accepted")
        except SoriError:
            pass
        # score: corrupt wav, manifest escape, missing sv ckpt
        d = Path(td) / "score"
        d.mkdir()
        (d / "a-ko.wav").write_bytes(b"not a wav" * 200)
        try:
            evaluate.score_dir(d, out=str(d / "s.json"))
            raise AssertionError("corrupt wav scored")
        except SoriError:
            pass
        wavfile.write(str(d / "a-ko.wav"), 32000, _voice(150, 1))
        man = d / "m.json"
        man.write_text(json.dumps(
            {"files": [{"path": "../outside.wav", "lang": "ko"}]}),
            encoding="utf-8")
        try:
            evaluate.score_dir(d, manifest_path=man,
                               out=str(d / "s.json"))
            raise AssertionError("manifest escape accepted")
        except SoriError:
            pass
        try:
            evaluate.score_dir(d, sv_ckpt=str(d / "nope.ckpt"),
                               out=str(d / "s.json"))
            raise AssertionError("missing sv ckpt accepted")
        except SoriError:
            pass
        # naturalness reuses a supplied f0 (no second YIN pass)
        from sori.metrics import naturalness
        nat = naturalness(d / "a-ko.wav",
                          f0={"median": 150.0, "p10": 100.0,
                              "p90": 200.0})
        assert nat["f0_median"] == 150.0
        assert naturalness(d / "a-ko.wav", f0=None) is None
        # resident: replacing weights in place reloads the model
        cfg2, layout2 = _demo_cfg_layout(str(Path(td) / "second"))
        w = layout2.resolve(cfg2["generation"]["s1_weights"])
        w.parent.mkdir(parents=True, exist_ok=True)
        w.write_bytes(b"v1")
        loads = []
        engine = ResidentEngine(
            loader=lambda c, l, dev: loads.append(1) or object(),
            renderer=lambda c, l, t, text, lang: (
                32000, np.zeros(3200, np.int16)))
        engine.generate(cfg2, layout2, "hi", "ko")
        w.write_bytes(b"v2-longer-weights")
        engine.generate(cfg2, layout2, "hi", "ko")
        assert len(loads) == 2
        # remote: dry-run validates stages; dash host rejected
        try:
            remote.train(cfg2, layout2, execute=False,
                         stages=["bogus"])
            raise AssertionError("dry-run bogus stage accepted")
        except SoriError:
            pass
        bad = {"hosts": {"train": {
            "kind": "ssh", "host": "-oProxyCommand=id", "user": "",
            "remote_dir": "C:/x", "ssh_options": "",
            "venv_python": "py"}}}
        try:
            remote.Remote(bad, execute=False)
            raise AssertionError("option-injection host accepted")
        except SoriError:
            pass
        bad["hosts"]["train"]["host"] = "pc"
        bad["hosts"]["train"]["ssh_options"] = '"unbalanced'
        try:
            remote.Remote(bad, execute=False)
            raise AssertionError("unbalanced ssh_options accepted")
        except SoriError:
            pass
        # pc_config carries checkpoints for the runner interval
        pc = remote.pc_config(cfg2, layout2, "demo600")
        assert pc["s2_checkpoints"] == [2, 4, 6]
        assert pc["s1_checkpoints"] == [5, 10, 15]


def test_audit_034_dataset_and_runner():
    from sori import dataset
    from sori.errors import SoriError
    from sori.pcrunner import Runner, _save_interval
    assert _save_interval([2, 4, 6], 2) == 2
    assert _save_interval([4, 6], 2) == 2
    assert _save_interval([5, 15], 5) == 5
    assert _save_interval(None, 5) == 5
    runner = Runner({"base_dir": "/tmp/x", "data_dir": "d",
                     "exp_name": "demo600",
                     "s2_checkpoints": [3, 6],
                     "s1_checkpoints": [10, 20]})
    assert runner.s2_save_every == 3 and runner.s1_save_every == 10
    try:
        Runner({"base_dir": "/tmp/x", "data_dir": "d",
                "exp_name": "demo600", "s2_epochs": "six"})
        raise AssertionError("bad pc config accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        # import guards: unknown language, bad transcribe/keep values
        for kwargs in ({"language": "fr"},
                       {"language": "ko", "transcribe": "bogus"},
                       {"language": "ko", "keep_speaker": "bogus"},
                       {"language": "ko", "segment_max_s": float("inf")}):
            try:
                dataset.import_audio(cfg, layout, "x.wav", **kwargs)
                raise AssertionError(f"bad import {kwargs}")
            except SoriError:
                pass
        # preprocess failure leaves the previous trim set untouched
        layout.raw_wav.mkdir(parents=True, exist_ok=True)
        good = layout.raw_wav / "clip_001.wav"
        wavfile.write(str(good), 32000, _voice(150, 2))
        layout.raw_list.write_text(f"{good}|demo|ko|hello there\n",
                                   encoding="utf-8")
        dataset.preprocess(cfg, layout)
        before = (layout.trim_wav / "clip_001.wav").read_bytes()
        silent = layout.raw_wav / "clip_002.wav"
        wavfile.write(str(silent), 32000, np.zeros(32000, np.int16))
        layout.raw_list.write_text(
            f"{good}|demo|ko|hello there\n"
            f"{silent}|demo|ko|silent clip\n", encoding="utf-8")
        try:
            dataset.preprocess(cfg, layout)
            raise AssertionError("silent clip preprocessed")
        except SoriError:
            pass
        assert (layout.trim_wav / "clip_001.wav").read_bytes() == before
        assert len(layout.trim_list.read_text(
            encoding="utf-8").splitlines()) == 1
        # clustering still separates the synthetic voices
        embs = [np.array([1.0, 0]), np.array([0.99, 0.1]),
                np.array([0.0, 1.0]), np.array([0.1, 0.99])]
        assert dataset.cluster_speakers(embs) == [0, 0, 1, 1]
        try:
            dataset.cluster_speakers([np.array([np.nan, 0])])
            raise AssertionError("nan embedding accepted")
        except SoriError:
            pass




def _free_port():
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.close()
    return port


def test_audit_035_workspace_and_packaging():
    import os
    from sori import __version__
    from sori.config import SENTENCES_EXAMPLE, workspace_root
    # version duplicated in pyproject must not drift
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproject
    assert "[tool.setuptools.package-data]" in pyproject
    # sentences seed shipped in code == template file (wheel installs
    # have no characters/_template to copy from)
    template = (ROOT / "characters" / "_template"
                / "sentences.example.txt").read_text(encoding="utf-8")
    assert SENTENCES_EXAMPLE == template
    # workspace resolution: SORI_HOME wins; a plain directory (wheel
    # install) is its own workspace, never site-packages
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("SORI_HOME")
        old_cwd = os.getcwd()
        try:
            os.environ["SORI_HOME"] = td
            assert workspace_root() == Path(td).resolve()
            del os.environ["SORI_HOME"]
            work = Path(td) / "work"
            work.mkdir()
            # simulate a wheel install: package parent is not a
            # checkout, so the cwd is the workspace
            fake_pkg = Path(td) / "site-packages"
            fake_pkg.mkdir()
            assert workspace_root(cwd=work, pkg_parent=fake_pkg) \
                == work.resolve()
            # ancestor with a registry is found from a subdir
            (work / "characters").mkdir()
            (work / "characters" / "registry.json").write_text(
                "{}", encoding="utf-8")
            sub = work / "characters" / "demo"
            sub.mkdir()
            assert workspace_root(cwd=sub, pkg_parent=fake_pkg) \
                == work.resolve()
        finally:
            os.chdir(old_cwd)
            if old_env is None:
                os.environ.pop("SORI_HOME", None)
            else:
                os.environ["SORI_HOME"] = old_env


def test_audit_035_config_fuzz():
    import copy
    from sori.config import dump_yaml
    # inconsistent indentation must not silently drop keys
    for bad in ("a:\n    b: 1\n  c: 2\n", "a:\n  b: 1\n c: 2\n",
                ": value\n", 'name: "demo\n', "languages: [ko, zh\n",
                "a: |\n  hello\n"):
        try:
            parse_yaml(bad)
            raise AssertionError(f"bad yaml accepted: {bad!r}")
        except ConfigError:
            pass
    # apostrophe in a word does not swallow the comment
    assert parse_yaml("name: don't # comment\n") == {"name": "don't"}
    assert parse_yaml('name: "a # b" # comment\n') == {"name": "a # b"}
    # control characters round-trip through dump->parse
    for s in ("a\rb", "a\x01b", "tab\there"):
        assert parse_yaml("\n".join(dump_yaml({"k": s}))) == {"k": s}
    # validate() is total: bad section types are problems, not crashes
    base = copy.deepcopy(DEFAULTS)
    base["name"] = "demo"
    for ref in base["references"].values():
        ref["text"] = "spoken"
    assert validate(base) == []
    for mutate in (
            lambda c: c["paths"].update(fish_helper=123),
            lambda c: c["audition"].update(heldout="nope"),
            lambda c: c["audition"].update(combos="nope"),
            lambda c: c.update(audition="nope"),
            lambda c: c.update(hosts="nope"),
            lambda c: c.update(generation="nope"),
            lambda c: c.update(references=["ko"])):
        cfg = copy.deepcopy(base)
        mutate(cfg)
        assert validate(cfg), mutate
    assert validate("nope") and validate(None)
    # legacy config non-mapping sections error cleanly
    with tempfile.TemporaryDirectory() as td:
        base_dir = Path(td) / "demo"
        base_dir.mkdir()
        (base_dir / "config.yaml").write_text(
            "name: demo\ngenerate: [1, 2]\n", encoding="utf-8")
        try:
            load_character("demo", root=base_dir)
            raise AssertionError("legacy list section accepted")
        except ConfigError:
            pass


def test_audit_035_capture_import_fuzz():
    import os
    from sori import dataset
    from sori.audio import read_train_list
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        helper = Path(td) / "h.py"
        helper.write_text("pass\n", encoding="utf-8")
        os.environ["FISH_REFERENCE_ID"] = "test-only"
        os.environ["FISH_HELPER"] = str(helper)
        try:
            bom = Path(td) / "bom.txt"
            bom.write_bytes(
                b"\xef\xbb\xbfko|calm|hello world test sentence\n")
            # BOM no longer poisons the first language code; the
            # failure below is the no-op helper producing no clips
            try:
                dataset.capture(cfg, layout, bom)
                raise AssertionError("no-op helper capture succeeded")
            except SoriError as e:
                assert "language" not in str(e), e
            bad = Path(td) / "bad.txt"
            bad.write_bytes(b"ko|calm|\xff\xfe\n")
            for kwargs in ({"sentences_path": bad},
                           {"sentences_path": bom, "model": 123}):
                try:
                    dataset.capture(cfg, layout, **kwargs)
                    raise AssertionError(f"bad capture {kwargs}")
                except SoriError:
                    pass
        finally:
            os.environ.pop("FISH_REFERENCE_ID", None)
            os.environ.pop("FISH_HELPER", None)
        # import option types: bool/float must not coerce to ranks
        for kwargs in ({"keep_speaker": True},
                       {"keep_speaker": 1.5},
                       {"diarize_threshold": True},
                       {"segment_min_s": True},
                       {"transcribe": "whisper", "whisper_model": ""}):
            try:
                dataset.import_audio(cfg, layout, "x.wav", "ko",
                                     **kwargs)
                raise AssertionError(f"bad import {kwargs}")
            except SoriError:
                pass
        # uppercase URL scheme is a URL, not a missing local file
        orig_download = dataset._download_url
        dataset._download_url = lambda src, work: (_ for _ in ()).throw(
            SoriError("download sentinel"))
        try:
            dataset.import_audio(cfg, layout,
                                 "HTTPS://example.com/a.mp3", "ko")
            raise AssertionError("url import succeeded")
        except SoriError as e:
            assert "sentinel" in str(e)
        finally:
            dataset._download_url = orig_download
        # multi-line transcript cannot corrupt the train list
        sr = 32000
        tone = (np.sin(2 * np.pi * 200 * np.arange(sr * 4) / sr)
                * 12000).astype(np.int16)
        src = Path(td) / "src.wav"
        wavfile.write(str(src), sr,
                      np.concatenate([tone, np.zeros(sr, np.int16),
                                      tone]))
        dataset.import_audio(
            cfg, layout, str(src), "ko",
            transcribe_cmd=(f'"{sys.executable}" -c '
                            '"print(\'line one\'); '
                            'print(\'line two\')"'))
        rows = read_train_list(layout.import_list)
        assert rows and rows[0][3] == "line one line two"
        # corrupt transcripts.todo fails before cutting clips
        before = sorted(p.name for p in layout.raw_wav.glob("*.wav"))
        layout.transcripts_todo.write_bytes(b"\xff\xfe bad\n")
        try:
            dataset.import_audio(cfg, layout, str(src), "ko",
                                 start_index=3001)
            raise AssertionError("corrupt todo accepted")
        except SoriError:
            pass
        assert sorted(p.name for p in layout.raw_wav.glob("*.wav")) \
            == before  # no orphan clips
        layout.transcripts_todo.unlink()
        # failing transcribe command rolls back this run's clips
        try:
            dataset.import_audio(
                cfg, layout, str(src), "ko", start_index=4001,
                transcribe_cmd=(f'"{sys.executable}" -c '
                                '"import sys; sys.exit(3)"'))
            raise AssertionError("failing transcribe accepted")
        except SoriError:
            pass
        assert not list(layout.raw_wav.glob("clip_4*.wav"))
        # diarize/subtitle guards
        for fn in (lambda: dataset.diarize_clips([], []),
                   lambda: dataset.subtitle_segments([{"start": 0}]),
                   lambda: dataset.subtitle_segments(
                       [{"start": 0, "end": 5, "text": "hi"}],
                       duration=float("nan"))):
            try:
                fn()
                raise AssertionError("bad diarize/subtitle accepted")
            except SoriError:
                pass
        clips = sorted(layout.raw_wav.glob("*.wav"))
        try:
            dataset.diarize_clips(clips, [4.0] * len(clips),
                                  n_speakers=len(clips) + 1)
            raise AssertionError("speakers>clips accepted")
        except SoriError:
            pass


def test_audit_035_resident_concurrency():
    import socket
    import threading
    import time
    from sori.errors import SoriError
    from sori.resident import (ResidentEngine, _handle, ensure_server,
                               request, serve, stop_server)
    # numeric validation: nan/inf timeouts are clean errors
    for fn in (lambda: request({"ping": True}, port=18765,
                               timeout=float("nan")),
               lambda: request({"ping": True}, port=18765,
                               timeout=float("inf")),
               lambda: ensure_server(port=18765,
                                     wait_s=float("nan"))):
        try:
            fn()
            raise AssertionError("nan/inf accepted")
        except SoriError:
            pass
    # request field validation before touching character/engine
    for req in ({"character": "demo", "text": "x", "output": "y",
                 "force": "false"},
                {"character": "demo", "text": "x", "output": "y",
                 "language": ""},
                {"character": "demo", "text": "   ", "output": "y"}):
        try:
            _handle(None, req)
            raise AssertionError(f"bad resident req {req}")
        except SoriError:
            pass
    # ping answers while a generation runs; a partial-line client
    # cannot wedge the server; shutdown waits for in-flight work
    port = _free_port()
    started = threading.Event()

    def slow(req):
        started.set()
        time.sleep(1.5)
        return {"ok": True, "echo": req["text"]}

    t = threading.Thread(target=serve,
                         kwargs={"port": port, "idle_timeout_s": 0,
                                 "handler": slow}, daemon=True)
    t.start()
    for _ in range(50):
        try:
            if request({"ping": True}, port=port, timeout=1).get("pong"):
                break
        except OSError:
            time.sleep(0.1)
    result = {}
    client = threading.Thread(
        target=lambda: result.update(
            request({"text": "hi"}, port=port, timeout=10)))
    client.start()
    assert started.wait(3)
    t0 = time.time()
    assert request({"ping": True}, port=port, timeout=2)["pong"]
    assert time.time() - t0 < 1.0  # not queued behind generation
    partial = socket.create_connection(("127.0.0.1", port))
    partial.sendall(b'{"ping": tru')  # no newline, held open
    assert request({"ping": True}, port=port, timeout=2)["pong"]
    partial.close()
    assert stop_server(port=port) is True
    client.join(timeout=10)
    assert result.get("echo") == "hi"  # generation finished first
    t.join(timeout=5)
    assert not t.is_alive()
    # non-serializable handler reply does not kill the server
    port = _free_port()
    t = threading.Thread(
        target=serve,
        kwargs={"port": port, "idle_timeout_s": 0,
                "handler": lambda req: {"ok": True, "x": object()}},
        daemon=True)
    t.start()
    for _ in range(50):
        try:
            if request({"ping": True}, port=port, timeout=1).get("pong"):
                break
        except OSError:
            time.sleep(0.1)
    resp = request({"text": "x"}, port=port, timeout=2)
    assert resp["ok"] is False
    assert request({"ping": True}, port=port, timeout=2)["pong"]
    assert stop_server(port=port) is True
    t.join(timeout=5)
    # engine: failed load/render leaves the old model usable;
    # bad text/device rejected before any load
    with tempfile.TemporaryDirectory() as td:
        cfg, layout = _demo_cfg_layout(td)
        loads = {"n": 0}

        def loader(c, l, d):
            loads["n"] += 1
            if loads["n"] == 2:
                raise RuntimeError("load boom")
            return object()

        renders = {"n": 0}

        def renderer(c, l, tts, text, lang):
            renders["n"] += 1
            if renders["n"] == 2:
                raise RuntimeError("render boom")
            return 32000, np.zeros(3200, np.int16)

        engine = ResidentEngine(loader=loader, renderer=renderer)
        for kwargs in ({"text": "  "}, {"text": "hi", "device": "gpu"}):
            try:
                engine.generate(cfg, layout, language="ko", **kwargs)
                raise AssertionError(f"bad engine gen {kwargs}")
            except SoriError:
                pass
        assert loads["n"] == 0
        engine.generate(cfg, layout, "hi", "ko")
        try:
            engine.generate(cfg, layout, "hi", "ko")  # render boom
            raise AssertionError("render boom swallowed")
        except RuntimeError:
            pass
        _, _, stats = engine.generate(cfg, layout, "hi", "ko")
        assert stats["resident"] is True and loads["n"] == 1
        import copy
        cfg2 = copy.deepcopy(cfg)
        cfg2["generation"]["s1_weights"] = "weights/other.ckpt"
        try:
            engine.generate(cfg2, layout, "hi", "ko")  # load boom
            raise AssertionError("load boom swallowed")
        except RuntimeError:
            pass
        _, _, stats = engine.generate(cfg, layout, "hi", "ko")
        assert stats["resident"] is True  # old model still serving


def test_audit_035_state_registry_metrics():
    from sori import cli
    from sori.cli import _metrics_summary
    from sori.errors import SoriError
    with tempfile.TemporaryDirectory() as td:
        layout = Layout(Path(td) / "demo").ensure()
        # interleaved records from two instances keep both stages
        s1, s2 = State(layout), State(layout)
        s1.record("dataset")
        s2.record("preprocessed")
        assert set(State(layout).data["stages"]) == {
            "dataset", "preprocessed"}
        # corrupt registry is an error, never a silent reset that
        # the next save would make permanent
        reg = Path(td) / "registry.json"
        reg.write_text("{not json", encoding="utf-8")
        orig = cli.REGISTRY
        cli.REGISTRY = reg
        try:
            cli._registry()
            raise AssertionError("corrupt registry accepted")
        except SoriError:
            pass
        finally:
            cli.REGISTRY = orig
        # status metrics summary tolerates hand-edited report values
        layout.reports.mkdir(parents=True, exist_ok=True)
        (layout.reports / "A-metrics.json").write_text(json.dumps(
            {"ko": {"cosine_vs_original": "0.9"}}), encoding="utf-8")
        (layout.reports / "sweep.json").write_text(json.dumps(
            {"rows": [{"cosine": True, "config": "x"},
                      {"cosine": float("nan"), "config": "y"}]}),
            encoding="utf-8")
        assert _metrics_summary(layout) is None



def test_perf_cuda_cudnn_disabled():
    # Regression: Accel import force-enables cuDNN, and every new
    # sentence length then paid 40-62 s autotune on CUDA. load_tts
    # (cuda) must pre-import Accel and disable cuDNN, _gen must
    # re-disable before each run, cpu must not touch the flag.
    import types
    from sori.tts import _cuda_accel_warmup, _gen, load_tts

    cudnn = types.SimpleNamespace(enabled=True, benchmark=True)
    fake_torch = types.ModuleType("torch")
    fake_torch.backends = types.SimpleNamespace(cudnn=cudnn)

    class FakeTTS:
        def __init__(self, cfg=None):
            self.prompt_cache = {"ref_audio_path": None}
            self.sv_model = None
            self.seen = []

        def run(self, req):
            self.seen.append(cudnn.enabled)
            cudnn.enabled = True  # Accel lazy import re-enables it
            self.prompt_cache = {"ref_audio_path": req["ref_audio_path"]}
            yield 32000, np.zeros(320, dtype=np.int16)

    class FakeConfig:
        def __init__(self, cfg):
            self.cfg = cfg

    names = ["torch", "GPT_SoVITS", "GPT_SoVITS.Accel",
             "GPT_SoVITS.Accel.PyTorch", "GPT_SoVITS.TTS_infer_pack",
             "GPT_SoVITS.TTS_infer_pack.TTS"]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        sys.modules["torch"] = fake_torch
        for n in names[1:]:
            sys.modules[n] = types.ModuleType(n)
        tts_mod = sys.modules["GPT_SoVITS.TTS_infer_pack.TTS"]
        tts_mod.TTS, tts_mod.TTS_Config = FakeTTS, FakeConfig

        # warmup: Accel importable -> cuDNN off afterwards
        cudnn.enabled = True
        _cuda_accel_warmup()
        assert cudnn.enabled is False
        # warmup: Accel import fails -> still off, never raises
        sys.modules["GPT_SoVITS.Accel.PyTorch"] = None
        cudnn.enabled = True
        _cuda_accel_warmup()
        assert cudnn.enabled is False
        sys.modules["GPT_SoVITS.Accel.PyTorch"] = types.ModuleType(
            "GPT_SoVITS.Accel.PyTorch")

        with tempfile.TemporaryDirectory() as td:
            cudnn.enabled = True
            tts = load_tts(td, "s1.ckpt", "s2.pth", device="cuda")
            assert cudnn.enabled is False
            assert tts._sori_device == "cuda"
            # every generation starts with cuDNN off, even though
            # run() flips it back on (lazy Accel import)
            _gen(tts, "hello", "zh", "ref.wav", "ref", "zh")
            _gen(tts, "a different length sentence", "zh",
                 "ref.wav", "ref", "zh")
            assert tts.seen == [False, False]

            cudnn.enabled = True
            cpu_tts = load_tts(td, "s1.ckpt", "s2.pth", device="cpu")
            assert cudnn.enabled is True  # cpu path leaves it alone
            _gen(cpu_tts, "hello", "zh", "ref.wav", "ref", "zh")
            assert cpu_tts.seen == [True]
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


def test_perf_prompt_cache_multi_entry():
    # Regression: upstream prompt_cache holds one reference, so
    # ko<->zh switches recomputed HuBERT/spec/prompt-BERT (~2.5 s)
    # every time. Multi-entry cache: switch back is a restore.
    from sori.tts import _gen, generate

    class FakeTTS:
        # mirrors upstream: recompute when ref path or prompt text
        # differs from the single live prompt_cache entry
        def __init__(self):
            self.prompt_cache = {"ref_audio_path": None,
                                 "prompt_text": None, "phones": None}
            self.sv_model = None
            self.recomputes = 0
            self.fail = False

        def run(self, req):
            if self.fail:
                self.prompt_cache = {"ref_audio_path": "half-mutated"}
                raise RuntimeError("boom")
            if self.prompt_cache.get("ref_audio_path") \
                    != req["ref_audio_path"] \
                    or self.prompt_cache.get("prompt_text") \
                    != req["prompt_text"]:
                self.recomputes += 1
                self.prompt_cache = {
                    "ref_audio_path": req["ref_audio_path"],
                    "prompt_text": req["prompt_text"],
                    "phones": [req["ref_audio_path"],
                               req["prompt_text"]]}
            yield 32000, np.zeros(320, dtype=np.int16)

    with tempfile.TemporaryDirectory() as td:
        ko = Path(td) / "ko.wav"
        zh = Path(td) / "zh.wav"
        ko.write_bytes(b"ko-ref")
        zh.write_bytes(b"zh-ref-longer")
        tts = FakeTTS()
        for ref, text, lang in [(ko, "ko text", "ko"),
                                (zh, "zh text", "zh"),
                                (ko, "ko text", "ko"),
                                (zh, "zh text", "zh"),
                                (ko, "ko text", "ko")]:
            _gen(tts, "hello", lang, str(ref), text, lang)
        assert tts.recomputes == 2  # one per reference, not per switch

        # deepcopy isolation: mutating the live entry must not
        # pollute the stored one
        tts.prompt_cache["phones"].append("mutated")
        _gen(tts, "hello", "zh", str(zh), "zh text", "zh")
        _gen(tts, "hello", "ko", str(ko), "ko text", "ko")
        assert tts.prompt_cache["phones"] == [str(ko), "ko text"]
        assert tts.recomputes == 2

        # same ref, different prompt text: recompute once, then the
        # original text is still cached
        _gen(tts, "hello", "ko", str(ko), "other text", "ko")
        assert tts.recomputes == 3
        _gen(tts, "hello", "ko", str(ko), "ko text", "ko")
        assert tts.recomputes == 3

        # reference replaced in place: file signature invalidates,
        # upstream path/text check alone would serve the stale entry
        ko.write_bytes(b"ko-ref-replaced-with-different-size")
        _gen(tts, "hello", "ko", str(ko), "ko text", "ko")
        assert tts.recomputes == 4

        # clause assembly reuses the entry across clauses
        sr, y = generate(tts, "One. Two.", "ko", str(ko), "ko text",
                         "ko", mode="clause")
        assert sr == 32000 and tts.recomputes == 4

        # failed run restores the clean cached entry, not the
        # half-mutated live one
        tts.fail = True
        try:
            _gen(tts, "hello", "ko", str(ko), "ko text", "ko")
            raise AssertionError("failing gen did not raise")
        except RuntimeError:
            pass
        tts.fail = False
        assert tts.prompt_cache["ref_audio_path"] == str(ko)
        _gen(tts, "hello", "ko", str(ko), "ko text", "ko")
        assert tts.recomputes == 4


def test_perf_sv_emb_cache():
    # Regression: sv_emb was recomputed on every run() call
    # (0.94-2.94 s per clause batch). Content-keyed cache: same
    # reference audio computes once, different audio never collides
    # (same shape + same sum included).
    from sori.tts import _gen, _sv_key

    assert _sv_key(object()) is None
    assert _sv_key(np.array([1.0, 3.0])) \
        == _sv_key(np.array([1.0, 3.0]))
    assert _sv_key(np.array([1.0, 3.0])) \
        != _sv_key(np.array([2.0, 2.0]))  # same shape, same sum

    class FakeSV:
        def __init__(self):
            self.calls = 0

        def compute_embedding3(self, audio):
            self.calls += 1
            return np.array([float(np.asarray(audio).sum()), 1.0])

    class FakeTTS:
        def __init__(self):
            self.prompt_cache = {"ref_audio_path": None}
            self.sv_model = FakeSV()
            self.embs = []

        def run(self, req):
            audio = np.array([1.0, 2.0]) if req["text"] == "a" \
                else np.array([5.0, 2.0])
            emb = self.sv_model.compute_embedding3(audio)
            self.embs.append(emb.copy())
            emb[0] = 999.0  # caller mutation must not pollute cache
            self.prompt_cache = {"ref_audio_path": req["ref_audio_path"]}
            yield 32000, np.zeros(320, dtype=np.int16)

    tts = FakeTTS()
    _gen(tts, "a", "ko", "ref.wav", "ref", "ko")
    wrapper = tts.sv_model.compute_embedding3
    assert getattr(wrapper, "_sori_cached", False)
    _gen(tts, "a", "ko", "ref.wav", "ref", "ko")
    assert tts.sv_model.calls == 1  # second clause batch: cache hit
    assert tts.embs[1][0] == 3.0  # pristine, not the mutated 999
    _gen(tts, "b", "ko", "ref.wav", "ref", "ko")
    assert tts.sv_model.calls == 2  # different reference audio
    _gen(tts, "a", "ko", "ref.wav", "ref", "ko")
    assert tts.sv_model.calls == 2
    # wrapper installed once, never stacked across generations
    assert tts.sv_model.compute_embedding3 is wrapper


def test_metrics_speaker_cosine_standalone():
    # Regression: speaker_cosine always returned None standalone
    # (cwd-derived eres2net path, checkpoint path passed as the
    # model's `block` arg, waveform fed as fbank features). Mock
    # torch/ERes2NetV2/kaldi; assert construction + fbank contract
    # and a real cosine from any cwd.
    import contextlib
    import types

    import sori.metrics as metrics

    assert metrics.speaker_cosine("a.wav", "b.wav") is None
    assert metrics.speaker_cosine("a.wav", "b.wav",
                                  sv_ckpt="/no/such.ckpt") is None

    seen = {"models": 0, "kwargs": None, "state": None, "fbank": []}

    class FakeTensor:
        def __init__(self, arr):
            self.arr = arr

        def unsqueeze(self, dim):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda path, map_location=None, **kw: {"w": 1}
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.from_numpy = FakeTensor
    fake_torch.stack = lambda xs: xs

    class FakeModel:
        def __init__(self, **kw):
            seen["models"] += 1
            seen["kwargs"] = kw

        def load_state_dict(self, state):
            seen["state"] = state

        def eval(self):
            return self

        def forward3(self, feat):
            return np.array([feat[0][0], feat[0][1], 1.0])

    eres_mod = types.ModuleType("ERes2NetV2")
    eres_mod.ERes2NetV2 = FakeModel
    kaldi_mod = types.ModuleType("kaldi")

    def fbank(tensor, num_mel_bins=None, sample_frequency=None,
              dither=None):
        seen["fbank"].append((num_mel_bins, sample_frequency, dither))
        return np.array([float(np.abs(tensor.arr).mean()),
                         float(tensor.arr.std())])

    kaldi_mod.fbank = fbank

    names = ["torch", "ERes2NetV2", "kaldi"]
    saved = {n: sys.modules.get(n) for n in names}
    old_embedder, old_key = metrics._EMBEDDER, metrics._EMBEDDER_KEY
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "GPT-SoVITS"
            sv_dir = root / "GPT_SoVITS" / "pretrained_models" / "sv"
            eres_dir = root / "GPT_SoVITS" / "eres2net"
            sv_dir.mkdir(parents=True)
            eres_dir.mkdir(parents=True)
            (eres_dir / "ERes2NetV2.py").write_text("# fake\n")
            (eres_dir / "kaldi.py").write_text("# fake\n")
            ckpt = sv_dir / "pretrained_eres2netv2w24s4ep4.ckpt"
            ckpt.write_bytes(b"fake-ckpt")
            assert metrics._eres2net_dir(ckpt) == eres_dir.resolve()
            orphan = Path(td) / "elsewhere" / "model.ckpt"
            orphan.parent.mkdir()
            orphan.write_bytes(b"x")
            assert metrics._eres2net_dir(orphan) is None

            sr = 32000
            tone = (np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
                    * 16000).astype(np.int16)
            quiet = np.zeros(sr, dtype=np.int16)
            a, b = Path(td) / "a.wav", Path(td) / "b.wav"
            wavfile.write(str(a), sr, tone)
            wavfile.write(str(b), sr, quiet)

            sys.modules.update({"torch": fake_torch,
                                "ERes2NetV2": eres_mod,
                                "kaldi": kaldi_mod})
            metrics._EMBEDDER, metrics._EMBEDDER_KEY = None, None
            same = metrics.speaker_cosine(str(a), str(a),
                                          sv_ckpt=str(ckpt))
            assert same is not None and abs(same - 1.0) < 1e-9
            diff = metrics.speaker_cosine(str(a), str(b),
                                          sv_ckpt=str(ckpt))
            assert diff is not None and diff < 0.99
            # model built once for the checkpoint, with upstream
            # construction args and fbank contract
            assert seen["models"] == 1
            assert seen["kwargs"] == {"baseWidth": 24, "scale": 4,
                                      "expansion": 4}
            assert seen["state"] == {"w": 1}
            assert seen["fbank"] and all(
                f == (80, 16000, 0) for f in seen["fbank"])
            if str(eres_dir.resolve()) in sys.path:
                sys.path.remove(str(eres_dir.resolve()))
    finally:
        metrics._EMBEDDER, metrics._EMBEDDER_KEY = old_embedder, old_key
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
