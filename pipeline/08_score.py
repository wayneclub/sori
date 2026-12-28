#!/usr/bin/env python3
"""Stage 08: score audition/sweep WAVs against originals, emit JSON.

Run this where the WAVs are (usually the training PC) and ship only the
JSON back -- WAV transfer over slow links dominates everything else.

  python pipeline/08_score.py --dir audition-exp \
      --manifest manifest.json --sv-ckpt /path/to/sv.ckpt \
      --out scores.json

manifest.json: {"originals": {"ko": "ko-original.wav", ...},
  "texts": {"ko": "fixed sentence", ...},
  "files": [{"path": "A-ko-whole.wav", "lang": "ko"}, ...]}
Files not listed are auto-discovered as *.wav with lang from filename
(-ko- / -zh-). Metrics: duration, silence ratio, articulation cps,
F0 median/p10/p90, naturalness proxies, speaker cosine vs original
(when --sv-ckpt given). Cosine calibration: docs/METRICS.md.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metrics import naturalness, score_clip  # noqa: E402


def discover(directory):
    files = []
    for p in sorted(Path(directory).glob("*.wav")):
        lang = "zh" if "-zh" in p.name else "ko"
        files.append({"path": p.name, "lang": lang})
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--sv-ckpt")
    ap.add_argument("--out", default="scores.json")
    args = ap.parse_args()
    directory = Path(args.dir)
    manifest = (json.loads(Path(args.manifest).read_text(encoding="utf-8"))
                if args.manifest else {})
    originals = manifest.get("originals", {})
    texts = manifest.get("texts", {})
    files = manifest.get("files") or discover(directory)

    rows = []
    for item in files:
        path = directory / item["path"]
        lang = item["lang"]
        text = item.get("text", texts.get(lang, ""))
        original = originals.get(lang)
        row = {"file": item["path"], "lang": lang}
        row.update(score_clip(path, text,
                              directory / original if original else None))
        row["naturalness"] = naturalness(path)
        if args.sv_ckpt and original:
            from metrics import speaker_cosine
            row["cosine_vs_original"] = speaker_cosine(
                path, directory / original, sv_ckpt=args.sv_ckpt)
        rows.append(row)
        print(item["path"], json.dumps(row, ensure_ascii=False))
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False,
                                         indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
