#!/usr/bin/env python3
"""PC-side audition generation (called by pcrunner.py audition stage).

Reads a job JSON: checkpoint combos (s1 epoch, s2 epoch), fixed sentences
per language, reference clips + texts, held-out sentences. Korean gets
whole + clause-assembly variants; Chinese whole-sentence with a Chinese
reference (clause assembly sounds fake in Chinese). Output WAVs land in
out_dir; score them with `sori score` (on the PC, return JSON --
WAV transfer over slow links is the bottleneck).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "GPT_SoVITS"))
# sori package synced beside this file (remote train syncs the package)
for _cand in (Path(__file__).resolve().parent.parent,
              Path(__file__).resolve().parent):
    if (_cand / "sori" / "tts.py").exists():
        sys.path.insert(0, str(_cand))
        break
from sori.tts import generate, load_tts  # noqa: E402


def find_s2(exp, epoch):
    # newest by mtime: lexical sort picks _s999 over _s1000
    hits = sorted(Path.cwd().glob(
        f"SoVITS_weights_v2ProPlus/{exp}_e{epoch}_*.pth"),
        key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(
            f"s2 e{epoch} weights not found for {exp} in "
            f"SoVITS_weights_v2ProPlus/ (train s2 first, or fix the "
            f"audition combo epochs)")
    return str(hits[-1].relative_to(Path.cwd())).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    try:
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        ap.error(f"cannot read audition job {args.job}: {e}")
    if not isinstance(job, dict):
        ap.error("audition job must be a JSON object")
    for key in ("exp", "audition", "out_dir", "data_dir", "combos"):
        if key not in job:
            ap.error(f"audition job missing key {key!r}")
    exp, aud = job["exp"], job["audition"]
    if not isinstance(aud, dict) or not isinstance(
            aud.get("sentences"), dict) or not aud["sentences"]:
        ap.error("audition job needs audition.sentences per language")
    if not isinstance(job["combos"], dict) or not job["combos"]:
        ap.error("audition job combos must be a non-empty object")
    for name, combo in job["combos"].items():
        if not isinstance(combo, (list, tuple)) or len(combo) != 2 \
                or not all(isinstance(v, int) and v > 0
                           for v in combo):
            ap.error(f"combo {name!r} must be [s1_epoch, s2_epoch], "
                     f"got {combo!r}")
    for lang, spec in aud["sentences"].items():
        if not isinstance(spec, dict) or not all(
                spec.get(k) for k in ("text", "ref_wav", "ref_text")):
            ap.error(f"audition sentence {lang!r} needs text, "
                     f"ref_wav and ref_text")
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    data = Path(job["data_dir"])
    params = aud.get("params", {"temperature": 0.8, "top_k": 15,
                                "seed": 123})

    def save(name, sr, y):
        if not sr:
            raise ValueError(f"generation returned no sample rate "
                             f"for {name}")
        wavfile.write(str(out / name), sr, y)
        print("wrote", name, round(len(y) / sr, 2), "s", flush=True)

    tts, loaded = None, None
    for name, (s1e, s2e) in job["combos"].items():
        if loaded != (s1e, s2e):  # combos can share checkpoint pairs
            tts = load_tts(Path.cwd(),
                           f"GPT_weights_v2ProPlus/{exp}-e{s1e}.ckpt",
                           find_s2(exp, s2e), device="cuda")
            loaded = (s1e, s2e)
        for lang, spec in aud["sentences"].items():
            ref = data / spec["ref_wav"]
            # explicit mode: generate() defaults ko to clause assembly,
            # so "-whole.wav" used to be clause-assembled too and the
            # whole/clause A/B compared a render against itself
            sr, y = generate(tts, spec["text"], lang, ref,
                             spec["ref_text"], spec.get("ref_lang", lang),
                             mode="whole", **params)
            save(f"{name}-{lang}-whole.wav", sr, y)
            if lang == "ko" and spec.get("clauses"):
                text = " ".join(spec["clauses"])
                sr, y = generate(tts, text, lang, ref, spec["ref_text"],
                                 spec.get("ref_lang", lang),
                                 mode="clause", **params)
                save(f"{name}-{lang}-clause.wav", sr, y)
        if name == aud.get("heldout_combo", "A") \
                and aud.get("heldout_ko"):
            spec = aud["sentences"].get("ko")
            if spec is None:
                ap.error("heldout_ko needs a ko audition sentence")
            for i, text in enumerate(aud["heldout_ko"], 1):
                sr, y = generate(tts, text, "ko", data / spec["ref_wav"],
                                 spec["ref_text"], "ko", **params)
                save(f"{name}-heldout{i}-ko.wav", sr, y)
    del tts
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
