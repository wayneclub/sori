"""GPT-SoVITS inference wrapper + clause assembly.

Generation rules learned by measurement:
- cut5 (punctuation splitting), never cut1: cut1 compresses pauses.
- Korean: clause-by-clause generation + fixed 0.30 s pause assembly
  sounds natural; Chinese clause assembly does not (comma clauses get
  sentence-final intonation, seams sound fake) -> Chinese whole-sentence.
- Chinese generation uses a Chinese reference clip; Korean uses Korean.
- No speed_factor masking: pacing defects get diagnosed, not slowed.

Performance rules learned by measurement (2026-12-30 profiling):
- CUDA: upstream Accel import force-enables cuDNN + benchmark, and
  every NEW sentence length then pays 40-62 s of cuDNN conv
  plan/autotune in VITS (exact repeats look fast, ~1 s, which hid
  it). Pre-import Accel at load, then cudnn.enabled=False, and
  re-disable before each generation: varied sentences run ~1-2.2 s
  with no measured quality loss (speaker cosine unchanged).
- Upstream prompt_cache holds ONE reference: switching ko<->zh refs
  recomputes HuBERT/spec/prompt-BERT (~2.5 s on CPU) every switch,
  and sv_emb is recomputed on every run() call (0.94-2.94 s per
  clause batch). sori keeps a small multi-entry prompt cache plus an
  sv_emb cache keyed by reference content; both are bit-identical
  to recomputation. Caches are optimizations only: any cache failure
  falls back to the upstream single-entry behaviour.
"""
import copy
import hashlib
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

CLAUSE_PAUSE_S = 0.30  # default; config generation.clause_pause_s

# Bounded: each prompt entry holds spec/BERT/semantic tensors for one
# reference (a few MB); 4 covers ko/zh refs for two characters.
_PROMPT_CACHE_MAX = 4
_SV_CACHE_MAX = 8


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


def _is_cuda(device):
    return str(device).startswith("cuda")


def _disable_cudnn():
    """cuDNN conv autotune is the 40-62 s new-sentence tax on CUDA
    (see module docstring); the native conv path runs ~1 s. Returns
    True when the flag was actually cleared."""
    try:
        import torch
        torch.backends.cudnn.enabled = False
        return True
    except Exception:
        return False  # no torch / no cudnn backend: nothing to disable


def _cuda_accel_warmup():
    """Pre-import upstream Accel (its import force-enables cuDNN +
    benchmark) BEFORE the first generation, then disable cuDNN, so
    the enable cannot land mid-generation. Caller runs this inside
    the checkout cwd, like construction. A failed Accel import must
    not break loading: upstream falls back to the plain AR model,
    and _gen re-disables cuDNN before every run either way."""
    try:
        import GPT_SoVITS.Accel.PyTorch  # noqa: F401
    except Exception:
        pass
    _disable_cudnn()


def _tts_is_cuda(tts):
    device = getattr(tts, "_sori_device", None)
    if device is None:
        device = getattr(getattr(tts, "configs", None), "device", None)
    return _is_cuda(device) if device is not None else False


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
        if _is_cuda(device):
            _cuda_accel_warmup()
    finally:
        os.chdir(cwd)
    # Generation also resolves paths relative to cwd (Chinese G2PW:
    # GPT_SoVITS/text/G2PWModel, lazily loaded on first zh request), so
    # _gen chdirs back into the checkout. Without this, resident zh
    # generation dies with FileNotFoundError G2PWModel_1.1.zip.
    tts._sori_gptsovits_dir = str(gptsovits_dir)
    tts._sori_device = device
    _install_sv_cache(tts)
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


# --- prompt / sv_emb caches (bit-identical, see module docstring) ---

def _prompt_key(ref_wav, ref_text, ref_lang):
    # File signature included: a reference replaced in place (same
    # path, new audio) must not serve the old prompt tensors.
    try:
        st = Path(str(ref_wav)).stat()
        sig = (st.st_size, st.st_mtime_ns)
    except OSError:
        sig = None  # upstream raises the real not-found error
    return (str(ref_wav), ref_text, ref_lang, sig)


def _prompt_caches(tts):
    caches = getattr(tts, "_sori_prompt_caches", None)
    if caches is None:
        caches = OrderedDict()
        tts._sori_prompt_caches = caches
    return caches


def _restore_prompt(tts, caches, key, ref_wav):
    """Make tts.prompt_cache the cached entry for key. Returns True
    when the live cache already is that entry (steady-state clause
    loop: no deepcopy needed)."""
    caches.move_to_end(key)
    current = getattr(tts, "prompt_cache", None)
    if getattr(tts, "_sori_prompt_key", None) == key \
            and isinstance(current, dict) \
            and current.get("ref_audio_path") == str(ref_wav):
        return True
    # deepcopy both ways: upstream mutates prompt_cache in place, so
    # the stored entry must never alias the live one (or vice versa)
    tts.prompt_cache = copy.deepcopy(caches[key])
    tts._sori_prompt_key = key
    return False


def _save_prompt(tts, caches, key, ref_wav):
    current = getattr(tts, "prompt_cache", None)
    if not isinstance(current, dict) \
            or current.get("ref_audio_path") != str(ref_wav):
        return  # upstream did not populate it; do not cache a stub
    if key not in caches:
        caches[key] = copy.deepcopy(current)
        while len(caches) > _PROMPT_CACHE_MAX:
            caches.popitem(last=False)
    else:
        caches.move_to_end(key)
    tts._sori_prompt_key = key


def _sv_key(audio):
    """Content key for one reference-audio tensor. Hashing ~160k
    samples costs ~1 ms against the 0.94-2.94 s recomputation it
    replaces; a shape+sum key could collide across references and
    silently serve the wrong speaker embedding."""
    try:
        if isinstance(audio, np.ndarray):
            arr = audio
        else:
            arr = audio.detach().cpu().numpy()
        arr = np.ascontiguousarray(arr)
        return (tuple(arr.shape), str(arr.dtype),
                hashlib.sha256(arr.tobytes()).hexdigest())
    except Exception:
        return None  # unkeyable input: compute, do not cache


def _clone_emb(emb):
    try:
        return emb.clone()
    except Exception:
        pass
    try:
        return copy.deepcopy(emb)
    except Exception:
        return emb


def _install_sv_cache(tts):
    """Wrap sv_model.compute_embedding3 with a content-keyed cache.
    Idempotent (reloads / lazy install in _gen must not stack
    wrappers); a missing sv_model (non-Pro weights) is left alone
    and retried on the next generation."""
    try:
        sv = getattr(tts, "sv_model", None)
        orig = getattr(sv, "compute_embedding3", None)
        if sv is None or orig is None \
                or getattr(orig, "_sori_cached", False):
            return
        cache = OrderedDict()

        def cached(audio, _orig=orig, _cache=cache):
            key = _sv_key(audio)
            if key is None:
                return _orig(audio)
            if key in _cache:
                _cache.move_to_end(key)
                return _clone_emb(_cache[key])
            emb = _orig(audio)
            # store a clone: the caller owns the returned embedding
            # and may mutate it; the cache must stay pristine
            _cache[key] = _clone_emb(emb)
            while len(_cache) > _SV_CACHE_MAX:
                _cache.popitem(last=False)
            return emb

        cached._sori_cached = True
        cached._sori_cache = cache
        sv.compute_embedding3 = cached
        tts._sori_sv_cache = cache
    except Exception:
        pass  # optimization only; upstream recomputation still works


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
    if _tts_is_cuda(tts):
        # Accel import force-enables cuDNN; if it somehow lands
        # after load (lazy import), this keeps every generation on
        # the ~1 s native-conv path instead of 40-62 s autotune
        _disable_cudnn()
    _install_sv_cache(tts)
    key = _prompt_key(ref_wav, ref_text, ref_lang)
    caches = None
    try:
        caches = _prompt_caches(tts)
        if key in caches:
            _restore_prompt(tts, caches, key, ref_wav)
        else:
            prev = getattr(tts, "_sori_prompt_key", None)
            current = getattr(tts, "prompt_cache", None)
            if prev is not None and prev[0] == str(ref_wav) \
                    and prev[3] != key[3] \
                    and isinstance(current, dict) \
                    and current.get("ref_audio_path") == str(ref_wav):
                # reference file replaced in place: upstream only
                # compares path/text, so without this reset it
                # would serve the stale prompt tensors forever
                tts.prompt_cache = {
                    "ref_audio_path": None, "prompt_semantic": None,
                    "refer_spec": [], "prompt_text": None,
                    "prompt_lang": None, "phones": None,
                    "bert_features": None, "norm_text": None,
                    "aux_ref_audio_paths": []}
    except Exception:
        caches = None  # cache trouble must never break generation
    chunks, sr = [], None
    try:
        for sr, audio in tts.run({
                "text": text, "text_lang": lang,
                "ref_audio_path": str(ref_wav), "prompt_text": ref_text,
                "prompt_lang": ref_lang, "top_k": top_k, "top_p": top_p,
                "temperature": temperature, "batch_size": 1,
                "text_split_method": "cut5", "speed_factor": 1.0,
                "seed": seed, "repetition_penalty": repetition_penalty}):
            chunks.append(np.asarray(audio))
    except BaseException:
        # A failed run can leave prompt_cache half-mutated (upstream
        # sets semantic/spec before the path); restore the clean
        # cached entry when we have one so the next request does
        # not inherit the partial state
        if caches is not None and key in caches:
            try:
                tts.prompt_cache = copy.deepcopy(caches[key])
                tts._sori_prompt_key = key
            except Exception:
                pass
        elif caches is not None:
            try:
                tts._sori_prompt_key = None
            except Exception:
                pass
        raise
    if not chunks:
        raise RuntimeError("TTS produced no audio chunks")
    if caches is not None:
        try:
            _save_prompt(tts, caches, key, ref_wav)
        except Exception:
            pass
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
