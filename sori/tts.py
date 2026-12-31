"""GPT-SoVITS inference wrapper + clause assembly.

Generation rules learned by measurement:
- cut5 (punctuation splitting), never cut1: cut1 compresses pauses.
- Korean: clause-by-clause generation + fixed 0.30 s pause assembly
  sounds natural; Chinese clause assembly does not (comma clauses get
  sentence-final intonation, seams sound fake) -> Chinese whole-sentence.
- Chinese generation uses a Chinese reference clip; Korean uses Korean.
- No speed_factor masking: pacing defects get diagnosed, not slowed.
"""
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile

CLAUSE_PAUSE_S = 0.30  # default; config generation.clause_pause_s


def _patch_torchaudio_load():
    """torchaudio>=2.9 delegates load() to TorchCodec, which needs
    FFmpeg shared libraries; without them GPT-SoVITS reference-audio
    loading dies even though the wav is plain PCM. Fall back to
    soundfile (already a librosa dependency) with the same
    (tensor[channels, frames], sample_rate) contract."""
    try:
        import torchaudio
    except ImportError:
        return
    if getattr(torchaudio.load, "_sori_patched", False):
        return  # load_tts is called per reload; wrappers must not stack
    orig = torchaudio.load

    def load(uri, *args, **kw):
        try:
            return orig(uri, *args, **kw)
        except Exception:
            import soundfile as sf
            import torch
            data, sr = sf.read(str(uri), dtype="float32",
                               always_2d=True)
            return torch.from_numpy(data.T.copy()), sr

    load._sori_patched = True
    torchaudio.load = load


def load_tts(gptsovits_dir, s1_weights, s2_weights, device="cpu"):
    _patch_torchaudio_load()
    import os
    import sys
    # Resolve against the caller's cwd BEFORE chdir: a relative
    # checkout/weights path would otherwise re-resolve inside the
    # checkout (bert path, _gen's later chdir) and point nowhere.
    gptsovits_dir = Path(gptsovits_dir).expanduser().resolve()
    s1_weights = Path(s1_weights).expanduser()
    s2_weights = Path(s2_weights).expanduser()
    if not s1_weights.is_absolute():
        s1_weights = (Path.cwd() / s1_weights).resolve()
    if not s2_weights.is_absolute():
        s2_weights = (Path.cwd() / s2_weights).resolve()
    for p in (str(gptsovits_dir), str(gptsovits_dir / "GPT_SoVITS")):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Upstream sv.py builds sys.path from os.getcwd() at import time
    # (GPT_SoVITS/eres2net) and resolves pretrained paths relative to
    # cwd, so import AND construction must run inside the checkout.
    # chdir only around construction (the old code) fails with
    # ModuleNotFoundError: ERes2NetV2 from any other cwd.
    cwd = os.getcwd()
    os.chdir(gptsovits_dir)
    try:
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
        tts = _build_tts(TTS, TTS_Config, gptsovits_dir,
                         s1_weights, s2_weights, device)
    finally:
        os.chdir(cwd)
    # Generation also resolves paths relative to cwd (Chinese G2PW:
    # GPT_SoVITS/text/G2PWModel, lazily loaded on first zh request), so
    # _gen chdirs back into the checkout. Without this, resident zh
    # generation dies with FileNotFoundError G2PWModel_1.1.zip.
    tts._sori_gptsovits_dir = str(gptsovits_dir)
    return tts


def _build_tts(TTS, TTS_Config, gptsovits_dir, s1_weights, s2_weights,
               device):
    cfg = TTS_Config({"custom": {
        "device": device, "is_half": device == "cuda",
        "version": "v2ProPlus",
        "t2s_weights_path": str(s1_weights),
        "vits_weights_path": str(s2_weights),
        "bert_base_path": str(Path(gptsovits_dir) / "GPT_SoVITS"
                              / "pretrained_models"
                              / "chinese-roberta-wwm-ext-large"),
        "cnhuhbert_base_path": str(Path(gptsovits_dir) / "GPT_SoVITS"
                                   / "pretrained_models"
                                   / "chinese-hubert-base"),
    }})
    return TTS(cfg)


def _gen(tts, text, lang, ref_wav, ref_text, ref_lang,
         temperature=0.8, top_k=15, top_p=1.0, seed=123,
         repetition_penalty=1.35):
    import os
    cwd = os.getcwd()
    gdir = getattr(tts, "_sori_gptsovits_dir", None)
    if gdir:
        os.chdir(gdir)
    try:
        return _gen_in_cwd(tts, text, lang, ref_wav, ref_text, ref_lang,
                           temperature, top_k, top_p, seed,
                           repetition_penalty)
    finally:
        os.chdir(cwd)


def _gen_in_cwd(tts, text, lang, ref_wav, ref_text, ref_lang,
                temperature, top_k, top_p, seed, repetition_penalty):
    chunks, sr = [], None
    for sr, audio in tts.run({
            "text": text, "text_lang": lang,
            "ref_audio_path": str(ref_wav), "prompt_text": ref_text,
            "prompt_lang": ref_lang, "top_k": top_k, "top_p": top_p,
            "temperature": temperature, "batch_size": 1,
            "text_split_method": "cut5", "speed_factor": 1.0,
            "seed": seed, "repetition_penalty": repetition_penalty}):
        chunks.append(np.asarray(audio))
    if not chunks:
        raise RuntimeError("TTS produced no audio chunks")
    return sr, np.concatenate(chunks)


def _trim_edges(y, thresh=0.01):
    y = np.asarray(y)
    if len(y) == 0:
        return y
    # float32 abs: int16 abs(-32768) overflows back to negative
    mag = np.abs(y.astype(np.float32))
    idx = np.where(mag > thresh * mag.max())[0]
    return y[idx[0]:idx[-1] + 1] if len(idx) else y


def split_clauses(text):
    parts = re.split(r"(?<=[.!?。！？])\s+", text.strip())
    return [p for p in parts if p]


def generate(tts, text, lang, ref_wav, ref_text, ref_lang, mode=None,
             clause_pause_s=CLAUSE_PAUSE_S, **kw):
    """Return (sr, samples). mode 'clause' (default for ko) assembles
    clause by clause; 'whole' (default for zh) is whole-sentence cut5.
    Config generation.modes overrides per language."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("generate text must be a non-empty string")
    if mode not in (None, "clause", "whole"):
        raise ValueError(f"mode must be 'clause' or 'whole', got {mode!r}")
    import math
    if not isinstance(clause_pause_s, (int, float)) \
            or isinstance(clause_pause_s, bool) \
            or not math.isfinite(clause_pause_s) or clause_pause_s < 0:
        raise ValueError(f"clause_pause_s must be a non-negative "
                         f"number, got {clause_pause_s!r}")
    if mode is None:
        mode = "clause" if lang == "ko" else "whole"
    clauses = split_clauses(text)
    if mode == "clause" and len(clauses) > 1:
        sr, parts = None, []
        for c in clauses:
            sr, y = _gen(tts, c, lang, ref_wav, ref_text, ref_lang, **kw)
            parts.append(_trim_edges(y))
        gap = np.zeros(int(sr * clause_pause_s), dtype=parts[0].dtype)
        lead = np.zeros(int(sr * 0.10), dtype=parts[0].dtype)
        tail = np.zeros(int(sr * 0.15), dtype=parts[0].dtype)
        seq = [lead]
        for i, part in enumerate(parts):
            if i:
                seq.append(gap)
            seq.append(part)
        seq.append(tail)
        return sr, np.concatenate(seq)
    return _gen(tts, text, lang, ref_wav, ref_text, ref_lang, **kw)


def save_wav(path, sr, y):
    if not sr or sr <= 0:
        raise ValueError(f"cannot save wav with sample rate {sr!r}")
    if y is None or len(y) == 0:
        raise ValueError("cannot save empty audio")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, y)
