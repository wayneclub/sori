"""Unit tests: error parsing (filename-402 bug), metrics on synthetic
audio, clause splitting, backup verify. Run: python -m pytest tests/
or plain: python tests/test_sori.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))


def test_http_stop_filename_not_misparsed():
    # import without running main: module name starts with digit
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "capture", ROOT / "pipeline" / "01_capture_fish.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # success output containing clip_402.wav must NOT stop
    assert mod.parse_http_stop(
        0, "wrote data/wav/clip_402.wav ok", ["data/wav/clip_402.wav"]
    ) is None
    # failure mentioning only the filename must NOT stop either
    assert mod.parse_http_stop(
        1, "error writing clip_403.wav", ["clip_403.wav"]) is None
    # real HTTP status stops
    assert mod.parse_http_stop(1, "HTTP 402 insufficient credit",
                               []) == 402
    assert mod.parse_http_stop(1, "status_code: 429 rate limited",
                               []) == 429


def test_metrics_synthetic():
    from common import articulation_cps, silence_ratio
    sr = 32000
    tone = (np.sin(2 * np.pi * 200 * np.arange(sr) / sr) * 16000
            ).astype(np.int16)
    silence = np.zeros(sr, dtype=np.int16)
    y = np.concatenate([tone, silence])  # 1s voiced + 1s silence
    assert abs(silence_ratio(y) - 0.5) < 0.05
    # 8 chars over ~1 voiced second
    assert abs(articulation_cps(y, "abcdefgh") - 8.0) < 0.5


def test_clause_split():
    from tts import split_clauses
    assert split_clauses("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert split_clauses("single clause") == ["single clause"]


def test_backup_roundtrip():
    import backup
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        (src / "wav").mkdir(parents=True)
        wavfile.write(str(src / "wav" / "a.wav"), 32000,
                      np.zeros(3200, dtype=np.int16))
        (src / "train.list").write_text("x|y|ko|text\n", encoding="utf-8")
        dst = Path(td) / "backup"
        assert backup.create(src, dst) == 0
        assert backup.verify(dst) == 0
        (dst / "train.list").write_text("tampered\n", encoding="utf-8")
        assert backup.verify(dst) == 1


if __name__ == "__main__":
    test_http_stop_filename_not_misparsed()
    test_metrics_synthetic()
    test_clause_split()
    test_backup_roundtrip()
    print("all tests passed")
