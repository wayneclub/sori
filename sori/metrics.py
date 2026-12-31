"""Objective voice metrics. Cosine is NOT a percent-likeness: the same
voice speaking different sentences scores median ~0.82 against a fixed
original with ERes2NetV2 embeddings. Calibrate targets accordingly
(see docs/METRICS.md). The user's ear is the final judge."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import (articulation_cps, char_count, f0_stats, silence_ratio,
                    speech_rate_cps, to_int16, voiced_seconds)


def score_clip(path, text, original=None):
    """Duration/silence/rate/F0 for one clip (+ cosine vs original).

    Rates come as a pair: articulation_cps (chars per voiced second,
    pauses excluded) and speech_rate_cps (chars per total second,
    pauses included). Either alone can hide a pacing defect: rushing
    words behind long pauses keeps speech rate normal, and inflated
    pauses keep articulation normal. Compare both against the
    original. Sample rate and dtype come from the file itself."""
    sr, y = wavfile.read(path)
    y = to_int16(y)
    dur = len(y) / sr if sr else 0.0
    voiced = voiced_seconds(y, sr=sr)
    out = {"duration_s": round(dur, 2),
           "voiced_s": round(voiced, 2),
           "pause_s": round(max(dur - voiced, 0.0), 2),
           "chars": char_count(text),
           "silence_ratio": round(silence_ratio(y, sr=sr), 3),
           "articulation_cps": round(
               articulation_cps(y, text, sr=sr), 2),
           "speech_rate_cps": round(
               speech_rate_cps(y, text, sr=sr), 2),
           "f0": f0_stats(path)}
    if original:
        out["cosine_vs_original"] = speaker_cosine(path, original)
    return out


_EMBEDDER = None
_EMBEDDER_CKPT = None


def speaker_cosine(path_a, path_b, sv_ckpt=None):
    """ERes2NetV2 speaker-embedding cosine; None if model unavailable.
    Set sv_ckpt to GPT-SoVITS pretrained sv checkpoint path."""
    global _EMBEDDER, _EMBEDDER_CKPT
    if sv_ckpt is None:
        return None
    try:
        import torch
        import torchaudio
    except ImportError:
        return None
    try:
        if _EMBEDDER is None or _EMBEDDER_CKPT != str(sv_ckpt):
            # cache is keyed by checkpoint: a second sv_ckpt must not
            # silently reuse the first model
            sys.path.insert(0, str(Path(sv_ckpt).parents[3]))
            from GPT_SoVITS.sv import ERes2NetV2  # noqa: F401
            _EMBEDDER = ERes2NetV2(sv_ckpt)
            _EMBEDDER_CKPT = str(sv_ckpt)
        emb = []
        for p in (path_a, path_b):
            wav, sr = torchaudio.load(str(p))
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            emb.append(_EMBEDDER(wav))
        a, b = emb
        return float(torch.nn.functional.cosine_similarity(a, b, dim=-1))
    except Exception:
        return None  # model/clip unavailable: metric unknown, not fatal


def naturalness(path):
    """Proxies vs robotic speech: F0 width (semitones p10-p90),
    contour smoothness, pause pattern. Compare against the original;
    flat F0 / uniform pauses / abrupt endings are red flags."""
    f0 = f0_stats(path)
    if not f0:
        return None
    width = 12 * np.log2(f0["p90"] / f0["p10"]) if f0["p10"] > 0 else 0
    return {"f0_median": round(f0["median"], 1),
            "f0_width_semitones": round(float(width), 2)}


def pareto(rows, x="articulation_error_pct", y="cosine"):
    """Non-dominated rows: lower x better, higher y better."""
    rows = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    front = []
    for r in rows:
        dominated = any(o is not r and o[x] <= r[x] and o[y] >= r[y]
                        and (o[x] < r[x] or o[y] > r[y]) for o in rows)
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: r[x])


def rate_error_pct(value, original_value):
    """Signed % error of a rate vs the original; None when undefined."""
    if not value or not original_value:
        return None
    return round(100 * (value / original_value - 1), 1)
