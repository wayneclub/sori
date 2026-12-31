"""Evaluation + generation: sweep, audition, score, generate, benchmark.

Discipline: same fixed sentences, one variable at a time, Pareto front
not one winner, held-out validation before deciding, user's ear is
the final judge -- no voice switch before explicit approval.
"""
import itertools
import json
import subprocess
from pathlib import Path

from .errors import SoriError
from .audio import find_tool
from .metrics import naturalness, pareto, rate_error_pct, score_clip


def _check_device(device):
    if device not in ("cpu", "cuda"):
        raise SoriError(f"device must be 'cpu' or 'cuda', got {device!r}")
    return device


def _gen_kwargs(cfg, temperature=None, top_k=None, seed=None):
    """Validate overrides here, before any model load: a bad
    --temperature used to surface only inside GPT-SoVITS after a
    ~20 s load, as an upstream traceback."""
    import math
    g = cfg["generation"]
    out = {"temperature": temperature if temperature is not None
           else g["temperature"],
           "top_k": top_k if top_k is not None else g["top_k"],
           "top_p": g["top_p"],
           "seed": seed if seed is not None else g["seed"],
           "repetition_penalty": g["repetition_penalty"]}
    if not isinstance(out["temperature"], (int, float)) \
            or isinstance(out["temperature"], bool) \
            or not math.isfinite(out["temperature"]) \
            or not (0 < out["temperature"] <= 2):
        raise SoriError(f"temperature must be a number in (0, 2], "
                        f"got {out['temperature']!r}")
    if not isinstance(out["top_k"], int) \
            or isinstance(out["top_k"], bool) or out["top_k"] <= 0:
        raise SoriError(f"top_k must be a positive integer, "
                        f"got {out['top_k']!r}")
    if not isinstance(out["seed"], int) \
            or isinstance(out["seed"], bool) or out["seed"] < 0:
        raise SoriError(f"seed must be a non-negative integer, "
                        f"got {out['seed']!r}")
    return out


def _check_reference(cfg, layout, lang):
    ref_wav, _, ref_lang = _reference(cfg, layout, lang)
    if not Path(ref_wav).is_file():
        raise SoriError(f"reference clip for {ref_lang} not found: "
                        f"{ref_wav} (put a clean 5-10 s clip there)")
    return ref_wav


def _reference(cfg, layout, lang):
    if lang in cfg["references"]:
        ref, ref_lang = cfg["references"][lang], lang
    else:  # fall back to first configured reference, with ITS language
        ref_lang = next(iter(cfg["references"]))
        ref = cfg["references"][ref_lang]
    return layout.resolve(ref["path"]), ref["text"], ref_lang


def _load(cfg, layout, s1, s2, device):
    from .tts import load_tts
    return load_tts(cfg["paths"]["gptsovits_dir"], layout.resolve(s1),
                    layout.resolve(s2), device=device)


def _render(cfg, layout, tts, text, lang, **kw):
    from .tts import generate
    ref_wav, ref_text, ref_lang = _reference(cfg, layout, lang)
    if not Path(ref_wav).is_file():
        raise SoriError(f"reference clip for {ref_lang} not found: "
                        f"{ref_wav} (put a clean 5-10 s clip there)")
    return generate(tts, text, lang, ref_wav, ref_text, ref_lang,
                    mode=cfg["generation"]["modes"].get(lang),
                    clause_pause_s=cfg["generation"]["clause_pause_s"],
                    **_gen_kwargs(cfg, **kw))


def sweep(cfg, layout, s1_list, s2_list, device="cuda",
          temperatures=(0.6, 0.8, 1.0), top_ks=(5, 15), seeds=(42, 123)):
    from .tts import save_wav
    if not s1_list or not s2_list:
        raise SoriError("sweep needs at least one --s1 and one --s2")
    if not temperatures or not top_ks or not seeds:
        raise SoriError("sweep grid is empty: temperatures/top_ks/"
                        "seeds must each have at least one value")
    _check_device(device)
    for temp in temperatures:
        _gen_kwargs(cfg, temperature=temp)
    for k in top_ks:
        _gen_kwargs(cfg, top_k=k)
    for seed in seeds:
        _gen_kwargs(cfg, seed=seed)
    names = [f"{Path(s1).stem}-{Path(s2).stem}-t{t}-k{k}-s{s}.wav"
             for s1, s2 in itertools.product(s1_list, s2_list)
             for t, k, s in itertools.product(temperatures, top_ks,
                                              seeds)]
    if len(set(names)) != len(names):
        raise SoriError("sweep grid produces duplicate output names "
                        "(same checkpoint stems / repeated grid "
                        "values); renders would overwrite each other")
    lang = cfg["languages"][0]
    _check_reference(cfg, layout, lang)
    text = cfg["audition"]["sentences"][lang]
    original = layout.resolve(cfg["audition"]["originals"][lang])
    if not text or not original.is_file():
        raise SoriError(f"audition sentence/original for {lang} missing "
                        f"in config or at {original}")
    orig = score_clip(original, text)
    out_dir = layout.audition / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s1, s2 in itertools.product(s1_list, s2_list):
        tts = _load(cfg, layout, s1, s2, device)
        for temp, k, seed in itertools.product(temperatures, top_ks, seeds):
            name = f"{Path(s1).stem}-{Path(s2).stem}-t{temp}-k{k}-s{seed}.wav"
            path = out_dir / name
            sr, y = _render(cfg, layout, tts, text, lang,
                            temperature=temp, top_k=k, seed=seed)
            save_wav(path, sr, y)
            m = score_clip(path, text, original=original)
            rows.append({
                "config": name, "s1": s1, "s2": s2, "temperature": temp,
                "top_k": k, "seed": seed,
                "cosine": m.get("cosine_vs_original"),
                "duration_s": m["duration_s"],
                "silence_ratio": m["silence_ratio"],
                "articulation_cps": m["articulation_cps"],
                "speech_rate_cps": m["speech_rate_cps"],
                "articulation_error_pct": rate_error_pct(
                    m["articulation_cps"], orig["articulation_cps"]),
                "speech_rate_error_pct": rate_error_pct(
                    m["speech_rate_cps"], orig["speech_rate_cps"]),
                "f0_error_pct": round(
                    100 * (m["f0"]["median"] / orig["f0"]["median"] - 1), 1)
                if m["f0"] and orig["f0"] else None,
                "naturalness": naturalness(path, f0=m["f0"])})
            print(rows[-1])
    scored = [r for r in rows if r["cosine"] is not None]
    front = pareto(scored) if scored else []
    layout.reports.mkdir(parents=True, exist_ok=True)
    report = layout.reports / "sweep.json"
    report.write_text(json.dumps({"original": orig, "rows": rows,
                                  "pareto": front}, indent=2),
                      encoding="utf-8")
    print("Pareto front:")
    for r in front:
        artic = r["articulation_error_pct"]
        f0e = r["f0_error_pct"]
        rate = r.get("speech_rate_error_pct")
        print(f"  {r['config']} cos={r['cosine']:.4f} "
              f"artic={artic:+.1f}% " if artic is not None else
              f"  {r['config']} cos={r['cosine']:.4f} artic=n/a ",
              end="")
        print((f"rate={rate:+.1f}% " if rate is not None
               else "rate=n/a ")
              + (f"f0={f0e:+.1f}%" if f0e is not None else "f0=n/a"))
    return [report]


def _to_mp3(wav, mp3):
    try:
        subprocess.run([find_tool("ffmpeg"), "-y", "-v", "error",
                        "-i", str(wav), "-codec:a", "libmp3lame",
                        "-q:a", "2", str(mp3)],
                       check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise SoriError(f"ffmpeg mp3 conversion failed: "
                        f"{(e.stderr or '')[-300:]}")
    except OSError as e:
        raise SoriError(f"could not run ffmpeg: {e} "
                        f"(install ffmpeg and put it on PATH)")


def audition(cfg, layout, label, s1, s2, device="cpu", **kw):
    from .tts import save_wav
    import re
    if not isinstance(label, str) \
            or not re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", label):
        raise SoriError(f"audition label must be a plain name "
                        f"(letters, digits, '-', '_'), got {label!r}")
    _check_device(device)
    _gen_kwargs(cfg, **kw)
    langs = [lang for lang in cfg["languages"]
             if cfg["audition"]["sentences"].get(lang)]
    if not langs:
        raise SoriError("no audition sentences in config "
                        "(audition.sentences); nothing to render")
    for lang in langs:  # fail before the expensive model load
        _check_reference(cfg, layout, lang)
    layout.audition.mkdir(parents=True, exist_ok=True)
    layout.reports.mkdir(parents=True, exist_ok=True)
    tts = _load(cfg, layout, s1, s2, device)
    table = {}
    for lang in langs:
        text = cfg["audition"]["sentences"][lang]
        sr, y = _render(cfg, layout, tts, text, lang, **kw)
        wav = layout.audition / f"{label}-{lang}.wav"
        save_wav(wav, sr, y)
        mp3 = wav.with_suffix(".mp3")
        _to_mp3(wav, mp3)
        original_rel = cfg["audition"]["originals"].get(lang)
        original = layout.resolve(original_rel) if original_rel else None
        if original is not None and not original.is_file():
            print(f"note: original for {lang} missing at {original}; "
                  f"scoring without cosine comparison")
            original = None
        m = score_clip(wav, text, original=original)
        m["naturalness"] = naturalness(wav, f0=m["f0"])
        m["mp3"] = str(mp3)
        table[lang] = m
        print(lang, json.dumps(m, indent=2))
    report = layout.reports / f"{label}-metrics.json"
    report.write_text(json.dumps(table, indent=2), encoding="utf-8")
    return [report]


def score_dir(directory, manifest_path=None, sv_ckpt=None,
              out="scores.json"):
    """Score WAVs where they are; ship JSON back, not WAVs."""
    directory = Path(directory)
    if not directory.is_dir():
        raise SoriError(f"score directory not found: {directory}")
    manifest = {}
    if manifest_path:
        if not Path(manifest_path).is_file():
            raise SoriError(f"manifest not found: {manifest_path}")
        try:
            manifest = json.loads(
                Path(manifest_path).read_text(encoding="utf-8"))
        except ValueError as e:
            raise SoriError(f"manifest {manifest_path} is not valid "
                            f"JSON: {e}")
        if not isinstance(manifest, dict):
            raise SoriError(f"manifest {manifest_path} must be a JSON "
                            f"object with originals/texts/files")
    if sv_ckpt and not Path(sv_ckpt).is_file():
        raise SoriError(f"sv checkpoint not found: {sv_ckpt} "
                        f"(cosine would silently score as null)")
    originals, texts = manifest.get("originals", {}), manifest.get("texts", {})
    if not isinstance(originals, dict) or not isinstance(texts, dict) \
            or not all(isinstance(v, str) for v in originals.values()) \
            or not all(isinstance(v, str) for v in texts.values()):
        raise SoriError("manifest originals/texts must be objects "
                        "mapping language -> string")
    files = manifest.get("files")
    if files is None:
        files = [{"path": p.name,
                  "lang": "zh" if "-zh" in p.name else "ko"}
                 for p in sorted(directory.glob("*.wav"))]
    if not isinstance(files, list) or not files:
        raise SoriError(f"no .wav files to score in {directory}")

    def inside(rel):
        # manifest paths stay inside the score directory
        if not isinstance(rel, str) or not rel:
            raise SoriError(f"manifest path must be a string, got {rel!r}")
        p = (directory / rel).resolve()
        if not p.is_relative_to(directory.resolve()):
            raise SoriError(f"manifest path escapes score directory: "
                            f"{rel!r}")
        return p
    rows = []
    for item in files:
        if not isinstance(item, dict) or not item.get("path"):
            raise SoriError(f"manifest files entries need a 'path': "
                            f"{item!r}")
        path = inside(item["path"])
        if not path.is_file():
            raise SoriError(f"manifest file not found: {path}")
        lang = item.get("lang", "ko")
        if not isinstance(lang, str):
            raise SoriError(f"manifest lang must be a string: {item!r}")
        text = item.get("text", texts.get(lang, ""))
        if not isinstance(text, str):
            raise SoriError(f"manifest text must be a string: {item!r}")
        original = originals.get(lang)
        if original and not inside(original).is_file():
            raise SoriError(f"manifest original not found: "
                            f"{directory / original}")
        row = {"file": item["path"], "lang": lang}
        row.update(score_clip(path, text,
                              directory / original if original else None))
        row["naturalness"] = naturalness(path, f0=row["f0"])
        if sv_ckpt and original:
            from .metrics import speaker_cosine
            row["cosine_vs_original"] = speaker_cosine(
                path, directory / original, sv_ckpt=sv_ckpt)
        rows.append(row)
        print(item["path"], json.dumps(row, ensure_ascii=False))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows)")
    return [Path(out)]


def _save_output(output, sr, y):
    from .tts import save_wav
    if str(output).lower().endswith(".mp3"):
        # via a temp WAV: writing WAV bytes into the .mp3 path first
        # left a mislabelled file behind when ffmpeg failed, and an
        # uppercase .MP3 was never converted at all
        tmp_wav = str(output) + ".tmp.wav"
        tmp_mp3 = str(output) + ".tmp.mp3"
        save_wav(tmp_wav, sr, y)
        try:
            _to_mp3(tmp_wav, tmp_mp3)
            Path(tmp_mp3).replace(output)
        finally:
            Path(tmp_wav).unlink(missing_ok=True)
            Path(tmp_mp3).unlink(missing_ok=True)
    else:
        save_wav(output, sr, y)


def generate(cfg, layout, text, language, output, device=None):
    if not isinstance(text, str) or not text.strip():
        raise SoriError("generate text must be non-empty")
    if not isinstance(language, str) or not language:
        raise SoriError(f"language is required, got {language!r}")
    g = cfg["generation"]
    device = _check_device(device or g["device"])
    _check_reference(cfg, layout, language)
    tts = _load(cfg, layout, g["s1_weights"], g["s2_weights"], device)
    sr, y = _render(cfg, layout, tts, text, language)
    _save_output(output, sr, y)
    print(f"wrote {output} {len(y) / sr:.2f}s")
    return [Path(output)]


def _peak_rss_gb():
    """Peak RSS in GB, or None where unavailable (Windows has no
    resource module; ru_maxrss units also differ by platform)."""
    try:
        import resource
        import sys
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1e9 if sys.platform == "darwin" else kb / 1e6  # bytes vs KB
    except Exception:
        return None


def benchmark(cfg, layout, threads=4, out_dir="benchmark-out",
              resident=False, device=None):
    """Generation benchmark: load time, RTF, peak RSS (where known).

    With resident=True, renders each sentence twice through one
    ResidentEngine to show the reload cost saved on the second call.
    device defaults to the character config (cpu unless set cuda)."""
    import time

    if not isinstance(threads, int) or isinstance(threads, bool) \
            or threads <= 0:
        raise SoriError(f"threads must be a positive integer, "
                        f"got {threads!r}")
    device = _check_device(device or cfg["generation"]["device"])
    if not any(cfg["audition"]["sentences"].get(lang)
               for lang in cfg["languages"]):
        raise SoriError("no audition sentences in config; "
                        "benchmark has nothing to render")
    try:
        import torch
    except ImportError:
        raise SoriError("torch missing; benchmark needs the "
                        "GPT-SoVITS environment (docs/INSTALL.md)")
    from .tts import save_wav
    if device == "cpu":
        torch.set_num_threads(threads)
    rss = _peak_rss_gb
    rss_s = lambda: (f" peak_rss {rss():.1f}GB" if rss() is not None
                     else "")
    if resident:
        from .resident import ResidentEngine
        engine = ResidentEngine()
        for lang in cfg["languages"]:
            text = cfg["audition"]["sentences"].get(lang, "")
            if not text:
                continue
            for i in (1, 2):
                sr, y, stats = engine.generate(cfg, layout, text, lang,
                                               device=device)
                out = Path(out_dir) / f"benchmark-{lang}-resident{i}.wav"
                save_wav(out, sr, y)
                print(f"{lang} call{i}: load {stats['load_s']:.1f}s "
                      f"gen {stats['gen_s']:.1f}s "
                      f"audio {len(y)/sr if sr else 0:.2f}s"
                      f"{rss_s()} -> {out}")
        return []
    g = cfg["generation"]
    t0 = time.time()
    tts = _load(cfg, layout, g["s1_weights"], g["s2_weights"], device)
    print(f"load {time.time() - t0:.1f}s{rss_s()}")
    for lang in cfg["languages"]:
        text = cfg["audition"]["sentences"].get(lang, "")
        if not text:
            continue
        t0 = time.time()
        sr, y = _render(cfg, layout, tts, text, lang)
        dt, dur = time.time() - t0, (len(y) / sr if sr else 0)
        out = Path(out_dir) / f"benchmark-{lang}.wav"
        save_wav(out, sr, y)
        print(f"{lang}: gen {dt:.1f}s audio {dur:.2f}s "
              f"RTF {dt/dur if dur else 0:.1f}{rss_s()} -> {out}")
    return []
