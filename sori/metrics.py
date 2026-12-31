"""Objective voice metrics. Cosine is NOT a percent-likeness: the same
voice speaking different sentences scores median ~0.82 against a fixed
original with ERes2NetV2 embeddings. Calibrate targets accordingly
(see docs/METRICS.md). The user's ear is the final judge."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import char_count, f0_stats, silence_stats, to_int16
from .errors import SoriError


def score_clip(path, text, original=None):
    """Duration/silence/rate/F0 for one clip (+ cosine vs original).

    Rates come as a pair: articulation_cps (chars per voiced second,
    pauses excluded) and speech_rate_cps (chars per total second,
    pauses included). Either alone can hide a pacing defect: rushing
    words behind long pauses keeps speech rate normal, and inflated
    pauses keep articulation normal. Compare both against the
    original. Sample rate and dtype come from the file itself."""
    if text is not None and not isinstance(text, str):
        raise SoriError(f"score text must be a string, got {text!r}")
    try:
        sr, y = wavfile.read(path)
    except Exception as e:
        raise SoriError(f"could not read clip {path}: {e}")
    if not sr or sr <= 0:
        raise SoriError(f"clip {path} has invalid sample rate {sr!r}")
    y = to_int16(y)
    dur = len(y) / sr
    # one frame pass for ratio + voiced (was three: ratio, voiced,
    # and articulation each re-ran frame_silence)
    ratio, voiced = silence_stats(y, sr=sr)
    chars = char_count(text)
    out = {"duration_s": round(dur, 2),
           "voiced_s": round(voiced, 2),
           "pause_s": round(max(dur - voiced, 0.0), 2),
           "chars": chars,
           "silence_ratio": round(ratio, 3),
           "articulation_cps": round(chars / voiced, 2) if voiced else 0.0,
           "speech_rate_cps": round(chars / dur, 2) if dur else 0.0,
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
            root = str(Path(sv_ckpt).parents[3])
            if root not in sys.path:
                sys.path.insert(0, root)
            from GPT_SoVITS.sv import ERes2NetV2  # noqa: F401
            _EMBEDDER = ERes2NetV2(sv_ckpt)
            _EMBEDDER_CKPT = str(sv_ckpt)
        emb = []
        for p in (path_a, path_b):
            wav, sr = torchaudio.load(str(p))
            if wav.ndim > 1 and wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)  # embedder is mono
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            emb.append(_EMBEDDER(wav))
        a, b = emb
        return float(torch.nn.functional.cosine_similarity(a, b, dim=-1))
    except Exception:
        return None  # model/clip unavailable: metric unknown, not fatal


_UNSET = object()


def naturalness(path, f0=_UNSET):
    """F0-width proxy vs robotic speech: median + width (semitones
    p10-p90). Compare against the original; flat F0 is a red flag.
    Pass f0=score_clip(...)["f0"] to reuse it -- YIN is the expensive
    part of scoring and sweep/audition/score used to run it twice
    per clip (once in score_clip, once here)."""
    if f0 is _UNSET:
        f0 = f0_stats(path)
    if not f0:
        return None
    width = 12 * np.log2(f0["p90"] / f0["p10"]) if f0["p10"] > 0 else 0
    return {"f0_median": round(f0["median"], 1),
            "f0_width_semitones": round(float(width), 2)}


def pareto(rows, x="articulation_error_pct", y="cosine"):
    """Non-dominated rows: lower x better, higher y better."""
    import math
    rows = [r for r in rows
            if isinstance(r.get(x), (int, float))
            and isinstance(r.get(y), (int, float))
            and math.isfinite(r[x]) and math.isfinite(r[y])]
    front = []
    for r in rows:
        dominated = any(o is not r and o[x] <= r[x] and o[y] >= r[y]
                        and (o[x] < r[x] or o[y] > r[y]) for o in rows)
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: r[x])


def rate_error_pct(value, original_value):
    """Signed % error of a rate vs the original; None when undefined."""
    import math
    if not value or not original_value \
            or not math.isfinite(value) \
            or not math.isfinite(original_value):
        return None
    return round(100 * (value / original_value - 1), 1)
