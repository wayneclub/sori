#!/usr/bin/env python3
"""Stage 03: silence-trim derived dataset. Originals untouched.

Head silence -> 0.05 s, tail -> 0.10 s, internal pauses capped at
0.35 s, voiced RMS normalized to -20 dBFS (peak <= -1 dBFS).
Why: untrimmed clips teach "rush the words, then pause long" --
generated speech compresses articulation and inflates pauses even
when total duration matches the original.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
from common import (FRAME, SR, character_dir, frame_silence, load_config,
                    read_train_list, silence_ratio, write_train_list)

HEAD, TAIL, CAP = 0.05, 0.10, 0.35
TARGET_RMS_DB = -20.0


def trim(y):
    sil = frame_silence(y)
    speech = np.where(~sil)[0]
    if len(speech) == 0:
        return y, False
    start_f, end_f = speech[0], speech[-1] + 1
    keep, i = [], start_f
    while i < end_f:
        j = i
        while j < end_f and sil[j] == sil[i]:
            j += 1
        if sil[i] and j - i > int(CAP * 100):
            mid = i + (j - i) // 2
            cap_f = int(CAP * 100)
            keep.append((mid - cap_f // 2, mid - cap_f // 2 + cap_f))
        else:
            keep.append((i, j))
        i = j
    body = np.concatenate([y[a * FRAME:b * FRAME] for a, b in keep])
    out = np.concatenate([np.zeros(int(HEAD * SR), np.int16), body,
                          np.zeros(int(TAIL * SR), np.int16)])
    bsil = frame_silence(body)
    n = len(body) // FRAME
    frames = body[:n * FRAME].reshape(n, FRAME).astype(np.float64) / 32768.0
    voiced = frames[~bsil[:n]]
    if len(voiced):
        rms = np.sqrt((voiced ** 2).mean() + 1e-12)
        gain = 10 ** ((TARGET_RMS_DB - 20 * np.log10(rms)) / 20)
        peak = np.abs(out.astype(np.float64)).max() / 32768.0
        gain = min(gain, 10 ** (-1 / 20) / (peak + 1e-9))
        out = np.clip(out.astype(np.float64) * gain, -32768, 32767) \
            .astype(np.int16)
    return out, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--list", help="train list (default data/train.list)")
    args = ap.parse_args()
    load_config(args.character)
    base = character_dir(args.character)
    rows = read_train_list(args.list or base / "data" / "train.list")
    out_dir = base / "data-trim" / "wav"
    out_dir.mkdir(parents=True, exist_ok=True)

    before, after, dur_b, dur_a, by_lang, out_rows = [], [], 0, 0, {}, []
    for path, spk, lang, text in rows:
        sr, y = wavfile.read(path)
        assert sr == SR and y.ndim == 1, (path, sr, y.shape)
        out, ok = trim(y)
        assert ok, f"all-silent clip: {path}"
        name = Path(path).name
        wavfile.write(str(out_dir / name), SR, out)
        before.append(silence_ratio(y))
        after.append(silence_ratio(out))
        dur_b += len(y) / SR
        dur_a += len(out) / SR
        d = by_lang.setdefault(lang, {"n": 0, "before_s": 0, "after_s": 0})
        d["n"] += 1
        d["before_s"] += len(y) / SR
        d["after_s"] += len(out) / SR
        out_rows.append([str(out_dir / name), spk, lang, text])

    write_train_list(base / "data-trim" / "train-trim.list", out_rows)
    summary = {
        "clips": len(rows),
        "silence_ratio_median_before": round(statistics.median(before), 4),
        "silence_ratio_median_after": round(statistics.median(after), 4),
        "duration_before_s": round(dur_b, 2),
        "duration_after_s": round(dur_a, 2),
        "by_lang": {k: {"n": v["n"], "before_s": round(v["before_s"], 1),
                        "after_s": round(v["after_s"], 1)}
                    for k, v in by_lang.items()},
        "params": {"head_s": HEAD, "tail_s": TAIL, "internal_cap_s": CAP,
                   "target_voiced_rms_db": TARGET_RMS_DB},
    }
    (base / "data-trim" / "trim_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
