"""Objective voice metrics. Cosine is NOT a percent-likeness: the same
voice speaking different sentences scores median ~0.82 against a fixed
original with ERes2NetV2 embeddings. Calibrate targets accordingly
(see docs/METRICS.md). The user's ear is the final judge."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import articulation_cps, f0_stats, silence_ratio


def score_clip(path, text, original=None):
    sr, y = wavfile.read(path)
    if y.ndim > 1:
        y = y[:, 0]
    if y.dtype.kind == "f":  # float wav -1..1: astype(int16) would zero it
        y = (y.clip(-1, 1) * 32767).astype(np.int16)
    out = {"duration_s": round(len(y) / sr, 2),
           "silence_ratio": round(silence_ratio(y.astype(np.int16)), 3),
           "articulation_cps": round(
               articulation_cps(y.astype(np.int16), text), 2),
           "f0": f0_stats(path)}
    if original:
        out["cosine_vs_original"] = speaker_cosine(path, original)
    return out


_EMBEDDER = None


def speaker_cosine(path_a, path_b, sv_ckpt=None):
    """ERes2NetV2 speaker-embedding cosine; None if model unavailable.
    Set sv_ckpt to GPT-SoVITS pretrained sv checkpoint path."""
    global _EMBEDDER
    try:
        import torch
        import torchaudio
    except ImportError:
        return None
    if sv_ckpt is None:
        return None
    if _EMBEDDER is None:
        sys.path.insert(0, str(Path(sv_ckpt).parents[3]))
        from GPT_SoVITS.sv import ERes2NetV2  # noqa: F401  (repo layout)
        _EMBEDDER = ERes2NetV2(sv_ckpt)
    emb = []
    for p in (path_a, path_b):
        wav, sr = torchaudio.load(str(p))
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        emb.append(_EMBEDDER(wav))
    a, b = emb
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1))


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
