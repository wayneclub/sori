#!/usr/bin/env python3
"""Set up the training PC (Windows + NVIDIA GPU) end to end.

Known-working recipe, in order:
  1. clone GPT-SoVITS (official) into <base>/GPT-SoVITS
  2. create venv (Python 3.11)
  3. install CUDA torch FIRST from the cu126 index, then GPT-SoVITS
     requirements -- installing requirements first can pull CPU torch
     and silently replace the CUDA build (observed failure)
  4. pin transformers, add missing small deps (matplotlib, resampy,
     eunjeon on Windows for Korean G2P, fast_langdetect)
  5. download official pretrained models (setup/download_pretrained.py)
  6. verify torch.cuda + GPU name; fail loudly otherwise

Dry-run by default: prints every command. --execute runs them.
Run on the PC itself, or ship this file there and run over SSH.
Detached SSH processes die with the session unless launched via WMI
Win32_Process.Create (see docs/PC-TRAINING.md).
"""
import argparse
import subprocess
import sys
from pathlib import Path

TORCH = "torch==2.7.1+cu126"
TORCHAUDIO = "torchaudio==2.7.1+cu126"
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
TRANSFORMERS = "transformers==4.57.6"
EXTRA_DEPS = ["matplotlib", "resampy", "eunjeon", "fast_langdetect",
               "huggingface_hub"]


def steps(base: Path):
    repo = base / "GPT-SoVITS"
    py = base / "venv" / "Scripts" / "python.exe"
    return [
        ("clone GPT-SoVITS (official)",
         ["git", "clone", "https://github.com/RVC-Boss/GPT-SoVITS.git",
          str(repo)]),
        ("create venv", [sys.executable, "-m", "venv", str(base / "venv")]),
        ("upgrade pip", [str(py), "-m", "pip", "install", "-U", "pip"]),
        ("install CUDA torch FIRST",
         [str(py), "-m", "pip", "install", TORCH, TORCHAUDIO,
          "--index-url", CUDA_INDEX]),
        ("install GPT-SoVITS requirements",
         [str(py), "-m", "pip", "install", "-r",
          str(repo / "requirements.txt")]),
        ("re-assert CUDA torch (requirements may have replaced it)",
         [str(py), "-m", "pip", "install", "--force-reinstall",
          TORCH, TORCHAUDIO, "--index-url", CUDA_INDEX]),
        ("pin transformers + extra deps",
         [str(py), "-m", "pip", "install", TRANSFORMERS, *EXTRA_DEPS]),
        ("download official pretrained models",
         [str(py), str(Path(__file__).parent / "download_pretrained.py"),
          "--repo", str(repo)]),
        ("verify CUDA",
         [str(py), "-c",
          "import torch; assert torch.cuda.is_available(), "
          "'CUDA missing -- CPU fallback would take hours'; "
          "print(torch.__version__, torch.cuda.get_device_name(0), "
          "torch.cuda.get_device_properties(0).total_memory // 2**20, "
          "'MiB')"]),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True,
                    help="work dir on the PC, e.g. C:/Users/YOU/voice-train")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    base = Path(args.base)
    for name, cmd in steps(base):
        print(f"\n# {name}\n  {' '.join(cmd)}")
        if args.execute:
            if name.startswith("clone") and (base / "GPT-SoVITS").exists():
                print("  (already cloned, skipping)")
                continue
            subprocess.run(cmd, check=True)
    if not args.execute:
        print("\ndry-run only; pass --execute to run. Also install ffmpeg "
              "and put it on PATH (or <base>/tools/ffmpeg/bin).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
