#!/usr/bin/env python3
"""Stage 05: parameter sweep against objective metrics.

Grid over s1/s2 checkpoints x temperature x top_k x seed on the fixed
audition sentence; score cosine / F0 / articulation / silence /
naturalness; report Pareto front (cosine vs articulation error), not
just one winner. Single-sentence optima overfit: validate top configs
on held-out sentences (stage 06) before deciding.

Objective that worked: primary articulation error, constraint
cosine >= 0.89, F0 median error <= 5%. Parameter tuning has a ceiling
(s1 token under-generation, see docs/LESSONS.md); if the sweep cannot
reach targets, diagnose instead of widening the grid blindly.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import character_dir, load_config
from metrics import naturalness, pareto, score_clip
from tts import generate, load_tts, save_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--s1", nargs="+", required=True,
                    help="s1 checkpoint paths relative to character dir")
    ap.add_argument("--s2", nargs="+", required=True)
    ap.add_argument("--temperatures", nargs="+", type=float,
                    default=[0.6, 0.8, 1.0])
    ap.add_argument("--top-k", nargs="+", type=int, default=[5, 15])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    args = ap.parse_args()

    cfg = load_config(args.character)
    base = character_dir(args.character)
    aud = cfg.get("audition", {})
    text, lang = aud["ko_text"], "ko"
    original = base / aud["ko_original"]
    orig = score_clip(original, text)
    out_dir = base / "audition" / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s1, s2 in itertools.product(args.s1, args.s2):
        tts = load_tts(cfg["gptsovits_dir"], base / s1, base / s2,
                       device=args.device)
        for temp, k, seed in itertools.product(
                args.temperatures, args.top_k, args.seeds):
            name = (f"{Path(s1).stem}-{Path(s2).stem}"
                    f"-t{temp}-k{k}-s{seed}.wav")
            path = out_dir / name
            sr, y = generate(tts, text, lang, base / aud["ref_ko"],
                             aud["ref_ko_text"], "ko",
                             temperature=temp, top_k=k, seed=seed)
            save_wav(path, sr, y)
            m = score_clip(path, text, original=original)
            rows.append({
                "config": name, "s1": s1, "s2": s2, "temperature": temp,
                "top_k": k, "seed": seed,
                "cosine": m.get("cosine_vs_original"),
                "duration_s": m["duration_s"],
                "silence_ratio": m["silence_ratio"],
                "articulation_error_pct": round(
                    100 * (m["articulation_cps"]
                           / orig["articulation_cps"] - 1), 1),
                "f0_error_pct": round(
                    100 * (m["f0"]["median"] / orig["f0"]["median"] - 1), 1)
                if m["f0"] and orig["f0"] else None,
                "naturalness": naturalness(path),
            })
            print(rows[-1])

    scored = [r for r in rows if r["cosine"] is not None]
    front = pareto(scored) if scored else []
    report = {"original": orig, "rows": rows, "pareto": front}
    (base / "audition" / "sweep.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("Pareto front:")
    for r in front:
        print(f"  {r['config']} cos={r['cosine']:.4f} "
              f"artic={r['articulation_error_pct']:+.1f}% "
              f"f0={r['f0_error_pct']:+.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
