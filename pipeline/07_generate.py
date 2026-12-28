#!/usr/bin/env python3
"""Stage 07: daily local generation with character registry.

Characters live in characters/<name>/ with config.yaml pointing at
weights + reference clips. Switching character = --character flag;
each character's data/weights stay separate. Generation runs locally
(CPU by default); measured warm short line ~20 s on a small VM.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, character_dir, load_config
from tts import generate, load_tts, save_wav


def list_characters():
    return sorted(p.name for p in (ROOT / "characters").iterdir()
                  if p.is_dir() and not p.name.startswith("_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--language", default="ko")
    ap.add_argument("--text")
    ap.add_argument("--output", default="out.wav")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.list:
        print("\n".join(list_characters()) or "(none yet)")
        return 0
    if not args.character or not args.text:
        raise SystemExit("--character and --text required (or --list)")

    cfg = load_config(args.character)
    base = character_dir(args.character)
    gen = cfg.get("generate", {})
    ref = gen.get(f"ref_{args.language}") or gen.get("ref_ko")
    ref_text = gen.get(f"ref_{args.language}_text") or gen.get("ref_ko_text")
    if not ref or not ref_text:
        raise SystemExit("config generate.ref_<lang>/_text missing")
    tts = load_tts(cfg["gptsovits_dir"], base / gen["s1_weights"],
                   base / gen["s2_weights"], device=args.device)
    sr, y = generate(tts, args.text, args.language, base / ref, ref_text,
                     args.language,
                     temperature=gen.get("temperature", 0.8),
                     top_k=gen.get("top_k", 15),
                     seed=gen.get("seed", 123))
    save_wav(args.output, sr, y)
    if str(args.output).endswith(".mp3"):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.output,
                        "-codec:a", "libmp3lame", "-q:a", "2",
                        args.output + ".tmp.mp3"], check=True)
        Path(args.output + ".tmp.mp3").replace(args.output)
    print(f"wrote {args.output} {len(y) / sr:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
