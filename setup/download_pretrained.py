#!/usr/bin/env python3
"""Download official GPT-SoVITS pretrained models (v2ProPlus + SV +
HuBERT + RoBERTa + G2PW). Official base models only -- never community
voice models. Run inside the GPT-SoVITS checkout with its venv active.

  python download_pretrained.py [--repo /path/to/GPT-SoVITS] [--with-v5]
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="GPT-SoVITS checkout dir")
    ap.add_argument("--with-v5", action="store_true",
                    help="also fetch v5dev zero-shot weights (audition)")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    repo = Path(args.repo).resolve()
    pm = repo / "GPT_SoVITS" / "pretrained_models"
    pm.mkdir(parents=True, exist_ok=True)
    patterns = [
        "v2Pro/s2Gv2ProPlus.pth", "v2Pro/s2Dv2ProPlus.pth",
        "sv/pretrained_eres2netv2w24s4ep4.ckpt", "s1v3.ckpt",
        "chinese-hubert-base/*", "chinese-roberta-wwm-ext-large/*",
    ]
    if args.with_v5:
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
        urllib.request.urlretrieve(
            "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained"
            "/resolve/main/G2PWModel.zip", zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(repo / "GPT_SoVITS" / "text")
    required = ["v2Pro/s2Gv2ProPlus.pth", "v2Pro/s2Dv2ProPlus.pth",
                "sv/pretrained_eres2netv2w24s4ep4.ckpt", "s1v3.ckpt",
                "chinese-hubert-base/pytorch_model.bin",
                "chinese-roberta-wwm-ext-large/pytorch_model.bin"]
    for rel in required:
        p = pm / rel
        print(rel, p.exists(), p.stat().st_size if p.exists() else "-")
        assert p.exists(), f"missing {rel}"
    print("G2PWModel exists:", g2pw.exists())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
