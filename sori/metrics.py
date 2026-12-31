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
_EMBEDDER_KEY = None


def _eres2net_dir(sv_ckpt):
    """Locate GPT_SoVITS/eres2net from the checkpoint location.

    Canonical layout: <checkout>/GPT_SoVITS/pretrained_models/sv/
    <ckpt>.ckpt, with eres2net/ beside pretrained_models/. The old
    code inserted parents[3] (the checkout root) and imported
    GPT_SoVITS.sv, whose own sys.path entry is built from the
    *cwd* -- so standalone use from any other directory always
    failed and speaker_cosine silently returned None."""
    ckpt = Path(sv_ckpt).expanduser().resolve()
    for parent in ckpt.parents:
        for cand in (parent / "eres2net",
                     parent / "GPT_SoVITS" / "eres2net"):
            if (cand / "ERes2NetV2.py").is_file() \
                    and (cand / "kaldi.py").is_file():
                return cand
    return None


def _load_embedder(sv_ckpt):
    """Build the ERes2NetV2 embedder for a GPT-SoVITS sv checkpoint.

    Returns embed(wav16k float32 mono) -> embedding ndarray. This
    mirrors upstream sv.SV / the audition analysis: the model is
    constructed with baseWidth=24, scale=4, expansion=4, loaded
    from the checkpoint state dict, and fed Kaldi fbank features
    via forward3 -- the old code passed the checkpoint path as the
    model's `block` argument and the raw waveform as fbank input,
    so it could never have worked."""
    import torch
    eres = _eres2net_dir(sv_ckpt)
    if eres is None:
        raise FileNotFoundError(
            f"no GPT_SoVITS/eres2net beside sv checkpoint {sv_ckpt}")
    if str(eres) not in sys.path:
        sys.path.insert(0, str(eres))
    from ERes2NetV2 import ERes2NetV2
    import kaldi as Kaldi
    model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    try:
        state = torch.load(str(sv_ckpt), map_location="cpu",
                           weights_only=True)
    except TypeError:  # torch too old for weights_only
        state = torch.load(str(sv_ckpt), map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    def embed(wav):
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        with torch.no_grad():
            feat = torch.stack([Kaldi.fbank(
                torch.from_numpy(wav).unsqueeze(0), num_mel_bins=80,
                sample_frequency=16000, dither=0)])
            emb = model.forward3(feat)
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        return np.asarray(emb, dtype=np.float64).squeeze()

    return embed


def _load_wav16k(path):
    """Mono float32 waveform at 16 kHz (the embedder's rate), read
    with scipy so standalone scoring needs no torchaudio/FFmpeg."""
    sr, y = wavfile.read(path)
    if not sr or sr <= 0 or len(y) == 0:
        raise ValueError(f"clip {path} has no audio")
    y = to_int16(y).astype(np.float32) / 32768.0
    if sr != 16000:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    return y


def speaker_cosine(path_a, path_b, sv_ckpt=None):
    """ERes2NetV2 speaker-embedding cosine; None if model unavailable.
    Set sv_ckpt to the GPT-SoVITS pretrained sv checkpoint path
    (…/GPT_SoVITS/pretrained_models/sv/*.ckpt inside a checkout);
    works standalone from any cwd."""
    global _EMBEDDER, _EMBEDDER_KEY
    if sv_ckpt is None:
        return None
    try:
        ckpt = Path(sv_ckpt).expanduser()
        if not ckpt.is_file():
            return None
        st = ckpt.stat()
        # cache is keyed by checkpoint identity: a second sv_ckpt
        # (or the same path replaced in place) must not silently
        # reuse the first model
        key = (str(ckpt.resolve()), st.st_size, st.st_mtime_ns)
        if _EMBEDDER is None or _EMBEDDER_KEY != key:
            embedder = _load_embedder(ckpt)
            _EMBEDDER, _EMBEDDER_KEY = embedder, key
        a = _EMBEDDER(_load_wav16k(path_a))
        b = _EMBEDDER(_load_wav16k(path_b))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if not denom or not np.isfinite(denom):
            return None
        return float(np.dot(a, b) / denom)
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
