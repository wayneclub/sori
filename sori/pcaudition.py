#!/usr/bin/env python3
"""PC-side audition generation (called by pc_runner.py audition stage).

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
    hits = sorted(Path.cwd().glob(
        f"SoVITS_weights_v2ProPlus/{exp}_e{epoch}_*.pth"))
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
    exp, aud = job["exp"], job["audition"]
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    data = Path(job["data_dir"])
    params = aud.get("params", {"temperature": 0.8, "top_k": 15,
                                "seed": 123})

    def save(name, sr, y):
        wavfile.write(str(out / name), sr, y)
        print("wrote", name, round(len(y) / sr, 2), "s", flush=True)

    for name, (s1e, s2e) in job["combos"].items():
        tts = load_tts(Path.cwd(),
                       f"GPT_weights_v2ProPlus/{exp}-e{s1e}.ckpt",
                       find_s2(exp, s2e), device="cuda")
        for lang, spec in aud["sentences"].items():
            ref = data / spec["ref_wav"]
            sr, y = generate(tts, spec["text"], lang, ref,
                             spec["ref_text"], spec.get("ref_lang", lang),
                             **params)
            save(f"{name}-{lang}-whole.wav", sr, y)
            if lang == "ko" and spec.get("clauses"):
                # tts.generate already clause-assembles multi-sentence ko;
                # explicit clause list forces the same path per clause set
                text = " ".join(spec["clauses"])
                sr, y = generate(tts, text, lang, ref, spec["ref_text"],
                                 spec.get("ref_lang", lang), **params)
                save(f"{name}-{lang}-clause.wav", sr, y)
        for i, text in enumerate(aud.get("heldout_ko", []), 1):
            if name != aud.get("heldout_combo", "A"):
                break
            spec = aud["sentences"]["ko"]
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
