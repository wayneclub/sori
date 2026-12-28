#!/usr/bin/env python3
"""CPU generation benchmark for the daily-generation machine.

Measures model load time, per-language generation time / RTF, and peak
RSS, so you know whether local generation is viable before switching
voices. Reference (small shared-CPU VM, 4 threads): load 17-19 s, warm
short line ~20 s, peak ~5 GB RAM. A resident model saves the reload;
half precision does not help on CPU.

  python tools/benchmark_cpu.py --character mycharacter --threads 4
"""
import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import character_dir, load_config  # noqa: E402
from tts import generate, load_tts, save_wav  # noqa: E402

SENTENCES = {
    "ko": "안녕, 오늘 하루도 수고 많았어. 내가 옆에서 응원하고 있을게.",
    "zh": "辛苦了，今天也做得很好，我會一直陪在你身邊。",
}


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--character", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default="benchmark-out")
    args = ap.parse_args()
    cfg = load_config(args.character)
    gen = cfg.get("generate", {})
    base = character_dir(args.character)

    import torch
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tts = load_tts(cfg["gptsovits_dir"],
                   base / gen["s1_weights"], base / gen["s2_weights"],
                   device="cpu")
    print(f"load {time.time() - t0:.1f}s peak_rss {peak_rss_gb():.1f}GB")
    for lang, text in SENTENCES.items():
        ref = base / gen[f"ref_{lang}"]
        t0 = time.time()
        sr, y = generate(tts, text, lang, ref, gen[f"ref_{lang}_text"],
                         lang, temperature=gen.get("temperature", 0.8),
                         top_k=gen.get("top_k", 15),
                         seed=gen.get("seed", 123))
        dt = time.time() - t0
        dur = len(y) / sr
        out = Path(args.out_dir) / f"benchmark-{lang}.wav"
        save_wav(out, sr, y)
        print(f"{lang}: gen {dt:.1f}s audio {dur:.2f}s RTF {dt/dur:.1f} "
              f"peak_rss {peak_rss_gb():.1f}GB -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
