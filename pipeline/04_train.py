#!/usr/bin/env python3
"""Stage 04: GPT-SoVITS v2ProPlus fine-tune (s2 then s1).

Runs on a GPU machine: local, or over SSH to a configured host
(config.yaml `train_host`, e.g. a Tailscale hostname placeholder --
put your real host in your character config, which stays local).
Default is --dry-run printing the plan; --execute runs it.

Known-good recipe: v2ProPlus base, s2 6 epochs batch 2 (checkpoints
e4/e6), s1 15 epochs batch 2 (checkpoints e10/e15). Keep checkpoints:
audition variants must not need a retrain. Verify the framework sees
the GPU before training; a silent CPU fallback turns minutes to hours.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import character_dir, load_config


def plan(cfg):
    t = cfg.get("train", {})
    return {
        "base_model": t.get("base_model", "v2ProPlus"),
        "s2_epochs": t.get("s2_epochs", 6),
        "s1_epochs": t.get("s1_epochs", 15),
        "batch_size": t.get("batch_size", 2),
        "s2_checkpoints": [4, 6],
        "s1_checkpoints": [10, 15],
        "host": cfg.get("train_host", "local"),
        "remote_dir": cfg.get("train_remote_dir", "~/voice-clone-train"),
        "dataset": "data-trim/train-trim.list",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.character)
    base = character_dir(args.character)
    p = plan(cfg)
    print(json.dumps(p, indent=2))
    if not args.execute:
        print("dry-run only; pass --execute to train")
        return 0

    train_list = base / p["dataset"]
    if not train_list.is_file():
        raise SystemExit(f"missing {train_list}; run 03_preprocess first")

    root = Path(__file__).resolve().parent.parent
    if p["host"] == "local":
        # Local GPU: run the PC runner directly with a generated config.
        pc_cfg = {"base_dir": str(base), "exp_name": args.character,
                  "data_dir": "data-trim", "data_zip": "",
                  "train_list": "train-trim.list",
                  "s2_epochs": p["s2_epochs"], "s1_epochs": p["s1_epochs"],
                  "batch_size": p["batch_size"]}
        cfg_path = base / "pc_config.json"
        cfg_path.write_text(json.dumps(pc_cfg, indent=2), encoding="utf-8")
        cmd = [sys.executable, str(root / "train" / "pc_runner.py"),
               "--config", str(cfg_path)]
    else:
        # Remote GPU PC: sync code+data, train, pull weights back.
        cmd = [sys.executable, str(root / "tools" / "remote_train.py"),
               "--character", args.character, "--execute"]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"training failed ({r.returncode})")
    print("training done; back up weights with tools/backup.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
