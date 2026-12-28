#!/usr/bin/env python3
"""Stage 06: fixed-sentence audition, MP3s + metrics table.

Same sentences every time, beside the original. Korean clause
assembly + whole-sentence; Chinese whole-sentence with Chinese
reference. Change one variable at a time between variants. The user
listens and judges; no voice switch before explicit approval.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import character_dir, load_config
from metrics import naturalness, score_clip
from tts import generate, load_tts, save_wav


def to_mp3(wav):
    mp3 = wav.with_suffix(".mp3")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav),
                    "-codec:a", "libmp3lame", "-q:a", "2", str(mp3)],
                   check=True)
    return mp3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--label", required=True, help="variant label")
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    cfg = load_config(args.character)
    base = character_dir(args.character)
    aud = cfg.get("audition", {})
    out_dir = base / "audition"
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = load_tts(cfg["gptsovits_dir"], base / args.s1, base / args.s2,
                   device=args.device)
    kw = dict(temperature=args.temperature, top_k=args.top_k, seed=args.seed)

    table = {}
    for lang in ("ko", "zh"):
        text = aud[f"{lang}_text"]
        ref = aud.get(f"ref_{lang}") or aud["ref_ko"]
        ref_text = aud.get(f"ref_{lang}_text") or aud["ref_ko_text"]
        sr, y = generate(tts, text, lang, base / ref, ref_text, lang, **kw)
        wav = out_dir / f"{args.label}-{lang}.wav"
        save_wav(wav, sr, y)
        mp3 = to_mp3(wav)
        m = score_clip(wav, text, original=base / aud[f"{lang}_original"])
        m["naturalness"] = naturalness(wav)
        m["mp3"] = str(mp3)
        table[lang] = m
        print(lang, json.dumps(m, indent=2))
    (out_dir / f"{args.label}-metrics.json").write_text(
        json.dumps(table, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
