"""Training-PC environment setup + official pretrained download.

Known-working order: clone GPT-SoVITS, venv, CUDA torch FIRST, then
requirements, then re-assert CUDA torch (requirements can silently
replace it with a CPU build), pin transformers, extra deps, download
official pretrained models only (never community voice models),
verify CUDA loudly. Dry-run by default.
Detached SSH processes die with the session unless launched via WMI
Win32_Process.Create (docs/PC-TRAINING.md).
"""
import subprocess
import sys

from .errors import SoriError
import urllib.request
import zipfile
from pathlib import Path

TRANSFORMERS = "transformers==4.57.6"


def torch_spec(version=None):
    """CUDA torch pin matching the venv Python.

    3.11/3.12: proven training combo torch 2.7.1+cu126.
    3.14+: 2.7.1 has no wheels; torch 2.11.0+cu128 verified to
    install and see CUDA on 3.14 (2026-12-29, RTX 4060 Ti).
    GPT-SoVITS requirements on 3.14 verified 2026-12-30 in small
    segmented batches (one bulk install wedged the PC twice):
    everything installs except gradio<5 (pillow pin has no 3.14
    wheel; UI only) and pydantic<=2.10.6 (pydantic-core source
    build fails; newer pydantic works). funasr pulls numpy>=2 and
    umap-learn 0.6; re-pin numpy<2 + umap-learn==0.5.12 after.
    """
    v = version or sys.version_info
    if (v[0], v[1]) >= (3, 14):
        return ("torch==2.11.0+cu128", "torchaudio==2.11.0+cu128",
                "https://download.pytorch.org/whl/cu128")
    return ("torch==2.7.1+cu126", "torchaudio==2.7.1+cu126",
            "https://download.pytorch.org/whl/cu126")


TORCH, TORCHAUDIO, CUDA_INDEX = torch_spec()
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
         [str(py), "-m", "sori.setup_env", "--repo", str(repo)]),
        ("verify CUDA",
         [str(py), "-c",
          "import torch; assert torch.cuda.is_available(), "
          "'CUDA missing -- CPU fallback would take hours'; "
          "print(torch.__version__, torch.cuda.get_device_name(0), "
          "torch.cuda.get_device_properties(0).total_memory // 2**20, "
          "'MiB')"]),
    ]


def setup_pc(base, execute=False):
    base = Path(base)
    for name, cmd in steps(base):
        print(f"\n# {name}\n  {' '.join(cmd)}")
        if execute:
            if name.startswith("clone") and (base / "GPT-SoVITS").exists():
                print("  (already cloned, skipping)")
                continue
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                raise SoriError(f"setup step failed ({e.returncode}): "
                                f"{name} (see output above; fix and "
                                f"rerun -- completed steps are kept)")
            except OSError as e:
                raise SoriError(f"setup step could not start: {name}: "
                                f"{e}")
    if not execute:
        print("\ndry-run only; pass --execute to run. Also install ffmpeg "
              "and put it on PATH (or <base>/tools/ffmpeg/bin).")
    return 0



def download_pretrained(repo=".", with_v5=False):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SoriError("huggingface_hub missing; install it in the "
                        "training venv first (sori setup-pc does)")

    repo = Path(repo).resolve()
    pm = repo / "GPT_SoVITS" / "pretrained_models"
    pm.mkdir(parents=True, exist_ok=True)
    patterns = [
        "v2Pro/s2Gv2ProPlus.pth", "v2Pro/s2Dv2ProPlus.pth",
        "sv/pretrained_eres2netv2w24s4ep4.ckpt", "s1v3.ckpt",
        "chinese-hubert-base/*", "chinese-roberta-wwm-ext-large/*",
    ]
    if with_v5:
        patterns.append("gsv-v5-pretrained/s2Gv5dev.pth")
    snapshot_download("lj1995/GPT-SoVITS", local_dir=str(pm),
                      allow_patterns=patterns)
    # Fallbacks if hubert/roberta are absent from that repo snapshot.
    if not (pm / "chinese-hubert-base" / "pytorch_model.bin").exists():
        snapshot_download("TencentGameMate/chinese-hubert-base",
                          local_dir=str(pm / "chinese-hubert-base"))
    if not (pm / "chinese-roberta-wwm-ext-large"
            / "pytorch_model.bin").exists():
        snapshot_download("hfl/chinese-roberta-wwm-ext-large",
                          local_dir=str(pm
                                        / "chinese-roberta-wwm-ext-large"))
    g2pw = repo / "GPT_SoVITS" / "text" / "G2PWModel"
    if not g2pw.exists():
        zpath = pm / "G2PWModel.zip"
        try:
            with urllib.request.urlopen(
                    "https://huggingface.co/XXXXRT/"
                    "GPT-SoVITS-Pretrained/resolve/main/"
                    "G2PWModel.zip", timeout=120) as resp, \
                    open(zpath, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
        except OSError as e:
            raise SoriError(f"G2PWModel download failed: {e} "
                            f"(rerun to resume)")
        dest = (repo / "GPT_SoVITS" / "text").resolve()
        with zipfile.ZipFile(zpath) as z:
            for m in z.infolist():  # zip-slip guard (network download)
                if not (dest / m.filename).resolve().is_relative_to(dest):
                    raise SoriError(f"unsafe zip entry {m.filename}")
            z.extractall(dest)
    required = ["v2Pro/s2Gv2ProPlus.pth", "v2Pro/s2Dv2ProPlus.pth",
                "sv/pretrained_eres2netv2w24s4ep4.ckpt", "s1v3.ckpt",
                "chinese-hubert-base/pytorch_model.bin",
                "chinese-roberta-wwm-ext-large/pytorch_model.bin"]
    missing = []
    for rel in required:
        p = pm / rel
        print(rel, p.exists(), p.stat().st_size if p.exists() else "-")
        if not p.exists():
            missing.append(rel)
    if missing:
        raise SoriError(f"pretrained download incomplete, missing: "
                        f"{missing} (rerun to resume)")
    print("G2PWModel exists:", g2pw.exists())
    return 0



def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="download pretrained models")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--with-v5", action="store_true")
    args = ap.parse_args(argv)
    try:
        return download_pretrained(args.repo, args.with_v5)
    except SoriError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
