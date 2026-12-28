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
    assert validate({**DEFAULTS, "name": "demo"}) == []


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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
