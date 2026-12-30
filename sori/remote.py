"""Train dispatch: local GPU runner or one-command SSH PC training.

Remote flow: zip trimmed dataset (SHA256 both sides) -> sync sori
package + pc config -> run pcrunner stages over SSH -> pull weights +
stage status back. Dry-run prints every ssh/scp command. Weights and
audio move only between your machines, never into git. Scoring stays
on the PC; only JSON comes back (slow links punish loose WAVs).
"""
import json
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

from .audio import sha256
from .errors import SoriError

ROOT = Path(__file__).resolve().parent.parent
STAGES = ["prepare", "preprocess", "s2", "s1", "audition"]


def train_plan(cfg):
    t, host = cfg["training"], cfg["hosts"]["train"]
    return {"base_model": t["base_model"], "s2_epochs": t["s2_epochs"],
            "s1_epochs": t["s1_epochs"], "batch_size": t["batch_size"],
            "s2_checkpoints": t["s2_checkpoints"],
            "s1_checkpoints": t["s1_checkpoints"],
            "host_kind": host["kind"], "host": host.get("host") or "local",
            "remote_dir": host.get("remote_dir"),
            "dataset": "data/trim/train.list"}


def exp_name(cfg):
    return cfg["training"].get("exp_name") or f"{cfg['name']}600"


def build_data_zip(cfg, layout, exp):
    if not layout.trim_list.is_file():
        raise SoriError(f"missing {layout.trim_list}; run preprocess first")
    rows = []
    for line in layout.trim_list.read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, spk, lang, text = line.split("|", 3)
            rows.append(f"wav/{Path(path).name}|{spk}|{lang}|{text}")
    rel_list = layout.root / "data" / "trim" / "train-relative.list"
    rel_list.write_text("\n".join(rows) + "\n", encoding="utf-8")
    zip_path = layout.root / f"{exp}-data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(rel_list, "train-trim-relative.list")
        for wav in sorted(layout.trim_wav.glob("*.wav")):
            z.write(wav, f"wav/{wav.name}")
        for lang in cfg["languages"]:
            ref = layout.resolve(cfg["references"][lang]["path"])
            if ref.is_file():
                z.write(ref, f"ref-{lang}.wav")
    return zip_path


def pc_config(cfg, layout, exp):
    host = cfg["hosts"]["train"]
    aud = cfg["audition"]
    sentences = {}
    for lang in cfg["languages"]:
        sentences[lang] = {
            "text": aud["sentences"].get(lang, ""),
            "ref_wav": f"ref-{lang}.wav",
            "ref_text": cfg["references"][lang]["text"],
            "ref_lang": lang}
    return {
        "base_dir": host["remote_dir"], "exp_name": exp,
        "data_dir": f"{exp}-data", "data_zip": f"{exp}-data.zip",
        "train_list": "train-trim-relative.list",
        "s2_epochs": cfg["training"]["s2_epochs"],
        "s1_epochs": cfg["training"]["s1_epochs"],
        "batch_size": cfg["training"]["batch_size"],
        "venv_python": host.get("venv_python", "venv/Scripts/python.exe"),
        "audition": {"combos": aud["combos"],
                     "params": {"temperature": cfg["generation"]["temperature"],
                                "top_k": cfg["generation"]["top_k"],
                                "seed": cfg["generation"]["seed"]},
                     "sentences": sentences,
                     "heldout_ko": aud.get("heldout", {}).get("ko", []),
                     "out_dir": f"audition-{exp}"},
    }


class Remote:
    def __init__(self, cfg, execute):
        host = cfg["hosts"]["train"]
        self.execute = execute
        self.remote_dir = host["remote_dir"].rstrip("/")
        self.ssh_opts = shlex.split(host.get("ssh_options") or "")
        self.target = (f"{host['user']}@{host['host']}"
                       if host.get("user") else host["host"])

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
        local = Path(local)
        (local if local.suffix == "" else local.parent).mkdir(
            parents=True, exist_ok=True)
        self._run(["scp", *self.ssh_opts,
                   f"{self.target}:{self.remote_dir}/{remote_rel}",
                   str(local)])


def train(cfg, layout, execute=False, stages=None, skip_sync=False):
    plan = train_plan(cfg)
    print(json.dumps(plan, indent=2))
    if not execute:
        print("dry-run only; pass --execute to train")
        return []
    if not layout.trim_list.is_file():
        raise SoriError(f"missing {layout.trim_list}; run preprocess first")
    exp = exp_name(cfg)
    stages = stages or STAGES
    if plan["host_kind"] == "local":
        pc_cfg = pc_config(cfg, layout, exp)
        build_data_zip(cfg, layout, exp)  # writes train-relative.list
        pc_cfg.update({"base_dir": str(layout.root), "data_dir": "data/trim",
                       "data_zip": "",
                       "train_list": "train-relative.list"})
        cfg_path = layout.root / "pc_config.json"
        cfg_path.write_text(json.dumps(pc_cfg, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        cmd = [sys.executable, "-m", "sori.pcrunner", "--config",
               str(cfg_path), *stages]
        print("+", " ".join(cmd))
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            raise SoriError(f"training failed ({r.returncode})")
        return [layout.weights]
    remote = Remote(cfg, execute)
    cfg_path = layout.root / f"pc_config_{exp}.json"
    cfg_path.write_text(json.dumps(pc_config(cfg, layout, exp),
                                   ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if not skip_sync:
        zip_path = build_data_zip(cfg, layout, exp)
        print(f"dataset zip {zip_path} sha256={sha256(zip_path)}")
        remote.ssh(f'mkdir "{remote.remote_dir}\\sori" 2>nul')
        for f in sorted((ROOT / "sori").glob("*.py")):
            remote.push(f, f"sori/{f.name}")
        remote.push(zip_path, f"{exp}-data.zip")
        remote.push(cfg_path, f"pc_config_{exp}.json")
        remote.ssh('powershell -c "(Get-FileHash '
                   f"'{remote.remote_dir}/{exp}-data.zip' "
                   '-Algorithm SHA256).Hash"')
    venv_py = cfg["hosts"]["train"].get("venv_python",
                                        "venv/Scripts/python.exe")
    remote.ssh(f'cd /d "{remote.remote_dir}\\GPT-SoVITS" && '
               f'set "PYTHONUTF8=1" && set "PYTHONPATH=.." && ..\\{venv_py} -m sori.pcrunner '
               f'--config ..\\pc_config_{exp}.json {" ".join(stages)}')
    weights_dir = layout.weights
    weights_dir.mkdir(parents=True, exist_ok=True)
    for pat in (f"GPT-SoVITS/GPT_weights_v2ProPlus/{exp}-e*.ckpt",
                f"GPT-SoVITS/SoVITS_weights_v2ProPlus/{exp}_e*.pth"):
        # scp glob -> directory; a file dest would collide checkpoints
        remote.pull(pat, weights_dir)
    remote.pull(f"stage_status_{exp}.json",
                layout.reports / f"stage_status_{exp}.json")
    for w in sorted(weights_dir.glob("*")):
        if w.is_file():
            print(w.name, sha256(w))
    print("training done; back up weights: sori backup create ...")
    return [weights_dir]
