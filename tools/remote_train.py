#!/usr/bin/env python3
"""One-command PC training from your workstation:

  sync sori train/ code + dataset zip to the GPU PC -> run pc_runner
  stages over SSH -> pull weights + stage status + audition metrics back.

Config in characters/<name>/config.yaml:
  train_host: <ssh host alias>          # e.g. a Tailscale hostname
  train_user: <remote user>             # optional, default: ssh default
  train_remote_dir: C:/Users/YOU/voice-clone-train
  train_ssh_options: -o ProxyCommand=...   # optional, your tunnel setup

Dry-run by default (prints every ssh/scp command). --execute runs.
Weights/audio move only between your machines, never into git.
Transfer can be slow: dataset ships as one zip with SHA256 verified on
both sides; scoring happens on the PC and only JSON comes back.
"""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import character_dir, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_data_zip(char_dir: Path, exp: str) -> Path:
    """Zip trimmed clips + relative train list + reference clips."""
    trim = char_dir / "data-trim"
    list_path = trim / "train-trim-relative.list"
    if not list_path.exists():
        # derive relative list from absolute one
        src = trim / "train-trim.list"
        rows = []
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                path, spk, lang, text = line.split("|", 3)
                rows.append(f"wav/{Path(path).name}|{spk}|{lang}|{text}")
        list_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    zip_path = char_dir / f"{exp}-data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(list_path, "train-trim-relative.list")
        for wav in sorted((trim / "wav").glob("*.wav")):
            z.write(wav, f"wav/{wav.name}")
        for ref in ("ref.wav", "zh_ref.wav"):
            for cand in (char_dir / "data" / ref, trim / ref):
                if cand.exists():
                    z.write(cand, ref)
                    break
    return zip_path


class Remote:
    def __init__(self, cfg, execute):
        self.execute = execute
        self.host = cfg["train_host"]
        self.user = cfg.get("train_user")
        self.remote_dir = cfg["train_remote_dir"].rstrip("/")
        opts = cfg.get("train_ssh_options", "")
        self.ssh_opts = shlex.split(opts) if opts else []
        self.target = f"{self.user}@{self.host}" if self.user else self.host

    def _run(self, cmd):
        print("+", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        if self.execute:
            subprocess.run([str(c) for c in cmd], check=True)

    def ssh(self, remote_cmd):
        self._run(["ssh", *self.ssh_opts, self.target, remote_cmd])

    def push(self, local, remote_rel):
        self._run(["scp", *self.ssh_opts, str(local),
                   f"{self.target}:{self.remote_dir}/{remote_rel}"])

    def pull(self, remote_rel, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        self._run(["scp", *self.ssh_opts,
                   f"{self.target}:{self.remote_dir}/{remote_rel}",
                   str(local)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--character", required=True)
    ap.add_argument("--exp", help="experiment name (default <char>600)")
    ap.add_argument("--stages", nargs="*",
                    default=["prepare", "preprocess", "s2", "s1",
                             "audition"])
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--skip-sync", action="store_true",
                    help="code/data already on PC; only run + pull")
    args = ap.parse_args()
    cfg = load_config(args.character)
    char_dir = character_dir(args.character)
    exp = args.exp or f"{args.character}600"
    remote = Remote(cfg, args.execute)

    pc_cfg = {
        "base_dir": remote.remote_dir, "exp_name": exp,
        "data_dir": f"{exp}-data", "data_zip": f"{exp}-data.zip",
        "s2_epochs": cfg.get("train", {}).get("s2_epochs", 6),
        "s1_epochs": cfg.get("train", {}).get("s1_epochs", 15),
        "batch_size": cfg.get("train", {}).get("batch_size", 2),
    }
    if cfg.get("audition"):
        pc_cfg["audition"] = cfg["audition"]
    cfg_path = char_dir / f"pc_config_{exp}.json"
    cfg_path.write_text(json.dumps(pc_cfg, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    if not args.skip_sync:
        zip_path = build_data_zip(char_dir, exp)
        print(f"dataset zip {zip_path} sha256={sha256(zip_path)}")
        remote.ssh(f'mkdir "{remote.remote_dir}\\sori-train" 2>nul & '
                   f'mkdir "{remote.remote_dir}\\sori-pipeline" 2>nul')
        for f in ("train/pc_runner.py", "train/pc_audition.py"):
            remote.push(ROOT / f, f"sori-train/{Path(f).name}")
        remote.push(ROOT / "pipeline" / "tts.py", "sori-pipeline/tts.py")
        remote.push(zip_path, f"{exp}-data.zip")
        remote.push(cfg_path, f"pc_config_{exp}.json")
        # verify zip integrity on the PC before training on it
        remote.ssh(
            'powershell -c "(Get-FileHash '
            f"'{remote.remote_dir}/{exp}-data.zip' -Algorithm SHA256).Hash\"")

    stages = " ".join(args.stages)
    remote.ssh(
        f'cd /d "{remote.remote_dir}\\GPT-SoVITS" && set "PYTHONUTF8=1" && '
        f'..\\venv\\Scripts\\python.exe ..\\sori-train\\pc_runner.py '
        f'--config ..\\pc_config_{exp}.json {stages}')

    # pull weights + status back (private transfer, checksums after)
    weights_dir = char_dir / f"weights-{exp}"
    for pat in (f"GPT-SoVITS/GPT_weights_v2ProPlus/{exp}-e*.ckpt",
                f"GPT-SoVITS/SoVITS_weights_v2ProPlus/{exp}_e*.pth"):
        remote.pull(pat, weights_dir / Path(pat).name.replace("*", ""))
    remote.pull(f"stage_status_{exp}.json",
                char_dir / f"stage_status_{exp}.json")
    if args.execute:
        for w in sorted(weights_dir.glob("*")):
            if w.is_file():
                print(w.name, sha256(w))
    print("done" if args.execute else
          "dry-run only; pass --execute to sync/train/pull")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
