"""Train dispatch: local GPU runner or one-command SSH PC training.

Remote flow: zip trimmed dataset (SHA256 both sides) -> sync sori
package + pc config -> run pcrunner stages over SSH -> pull weights +
stage status back. Dry-run prints every ssh/scp command. Weights and
audio move only between your machines, never into git. Scoring stays
on the PC; only JSON comes back (slow links punish loose WAVs).
"""
import json
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

from .audio import sha256
from .errors import SoriError

# package parent (checkout root or site-packages): only used to
# find the sori/*.py files to sync; character data lives under
# config.workspace_root(), never assumed to be here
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


_EXP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def exp_name(cfg):
    exp = cfg["training"].get("exp_name") or f"{cfg['name']}600"
    # exp lands in shell commands, zip names and remote paths on both
    # machines; anything outside a plain name is a quoting/injection
    # hazard, not a feature
    if not isinstance(exp, str) or not _EXP_RE.match(exp) \
            or ".." in exp:
        raise SoriError(f"training.exp_name {exp!r} must be a plain "
                        f"name (letters, digits, '.', '-', '_')")
    return exp


def _validate_stages(stages):
    stages = list(stages) if stages else list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SoriError(f"unknown train stage(s) {unknown}; choose "
                        f"from {STAGES}")
    if len(set(stages)) != len(stages):
        raise SoriError(f"duplicate train stages: {stages}")
    return stages


def build_data_zip(cfg, layout, exp):
    """Zip exactly the clips the trim list names (+ references).

    The old glob-every-wav approach shipped stray clips and silently
    omitted listed clips stored elsewhere, so the PC trained on a
    different dataset than the list described."""
    if not layout.trim_list.is_file():
        raise SoriError(f"missing {layout.trim_list}; run preprocess first")
    from .audio import read_train_list
    try:
        rows_in = read_train_list(layout.trim_list)
    except ValueError as e:
        raise SoriError(str(e))
    if not rows_in:
        raise SoriError(f"empty train list: {layout.trim_list}")
    rows, seen = [], set()
    for path, spk, lang, text in rows_in:
        name = Path(path).name
        if name in seen:
            raise SoriError(f"duplicate clip basename {name} in "
                            f"{layout.trim_list}")
        seen.add(name)
        if not Path(path).is_file():
            raise SoriError(f"clip in train list not found: {path}")
        rows.append((path, f"wav/{name}|{spk}|{lang}|{text}"))
    rel_list = layout.root / "data" / "trim" / "train-relative.list"
    rel_list.parent.mkdir(parents=True, exist_ok=True)
    rel_list.write_text("\n".join(r[1] for r in rows) + "\n",
                        encoding="utf-8")
    zip_path = layout.root / f"{exp}-data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(rel_list, "train-trim-relative.list")
        for path, _ in rows:
            z.write(path, f"wav/{Path(path).name}")
        for lang in cfg["languages"]:
            ref = layout.resolve(cfg["references"][lang]["path"])
            if ref.is_file():
                z.write(ref, f"ref-{lang}.wav")
            else:
                print(f"warning: reference for {lang} missing at "
                      f"{ref}; PC audition stage will fail without it")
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
        "s2_checkpoints": cfg["training"]["s2_checkpoints"],
        "s1_checkpoints": cfg["training"]["s1_checkpoints"],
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
        # these values are interpolated into a Windows shell command
        # over SSH; quotes/newlines would break out of it
        for key in ("host", "user", "remote_dir", "venv_python"):
            val = host.get(key) or ""
            if not isinstance(val, str) or any(
                    c in val for c in '"\'\n\r&|;`$') \
                    or (key != "remote_dir" and " " in val) \
                    or (key in ("host", "user")
                        and val.startswith("-")):
                # leading '-' would be parsed by ssh/scp as an option
                # (e.g. host=-oProxyCommand=... runs a local command)
                raise SoriError(f"hosts.train.{key} {val!r} contains "
                                f"characters unsafe for the SSH "
                                f"command line")
        if not host.get("host") or not host.get("remote_dir"):
            raise SoriError("hosts.train.host and hosts.train."
                            "remote_dir are required for ssh training")
        self.execute = execute
        self.remote_dir = host["remote_dir"].rstrip("/")
        try:
            self.ssh_opts = shlex.split(host.get("ssh_options") or "")
        except ValueError as e:
            raise SoriError(f"hosts.train.ssh_options is not valid "
                            f"shell quoting: {e}")
        self.target = (f"{host['user']}@{host['host']}"
                       if host.get("user") else host["host"])

    def _run(self, cmd):
        print("+", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        if self.execute:
            try:
                subprocess.run([str(c) for c in cmd], check=True)
            except subprocess.CalledProcessError as e:
                raise SoriError(
                    f"remote command failed ({e.returncode}): "
                    f"{cmd[0]} ... (see output above; training state "
                    f"on the PC is in stage_status_*.json)")
            except OSError as e:
                raise SoriError(f"could not run {cmd[0]}: {e} "
                                f"(install OpenSSH client / check PATH)")

    def ssh(self, remote_cmd):
        self._run(["ssh", *self.ssh_opts, self.target, remote_cmd])

    def ssh_capture(self, remote_cmd):
        """ssh with stdout captured (for the dataset-zip hash check:
        printing both hashes without comparing them verified nothing)."""
        cmd = ["ssh", *self.ssh_opts, self.target, remote_cmd]
        print("+", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        if not self.execute:
            return ""
        try:
            r = subprocess.run([str(c) for c in cmd], check=True,
                               capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise SoriError(f"remote command failed ({e.returncode}): "
                            f"ssh ... {(e.stderr or '')[-300:]}")
        except OSError as e:
            raise SoriError(f"could not run ssh: {e} "
                            f"(install OpenSSH client / check PATH)")
        return r.stdout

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
    # validate even in dry-run: a plan that prints cleanly but would
    # fail on --execute (bad stage/exp/host) is a false promise
    exp = exp_name(cfg)
    stages = _validate_stages(stages)
    if plan["host_kind"] == "ssh":
        Remote(cfg, execute=False)
    if not execute:
        print("dry-run only; pass --execute to train")
        return []
    if not layout.trim_list.is_file():
        raise SoriError(f"missing {layout.trim_list}; run preprocess first")
    if plan["host_kind"] == "local":
        pc_cfg = pc_config(cfg, layout, exp)
        build_data_zip(cfg, layout, exp)  # writes train-relative.list
        pc_cfg.update({"base_dir": str(layout.root), "data_dir": "data/trim",
                       "data_zip": "",
                       "train_list": "train-relative.list",
                       # local: the configured checkout + this Python,
                       # not the remote defaults (<base>/GPT-SoVITS and
                       # venv/Scripts/python.exe, which need not exist)
                       "gptsovits_dir": str(Path(
                           cfg["paths"]["gptsovits_dir"])
                           .expanduser().resolve()),
                       "venv_python": sys.executable})
        for lang, spec in pc_cfg["audition"]["sentences"].items():
            # refs live in refs/, not in data/trim as ref-<lang>.wav
            # (that name only exists inside the remote dataset zip)
            spec["ref_wav"] = str(layout.resolve(
                cfg["references"][lang]["path"]))
        cfg_path = layout.root / "pc_config.json"
        cfg_path.write_text(json.dumps(pc_cfg, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        cmd = [sys.executable, "-m", "sori.pcrunner", "--config",
               str(cfg_path), *stages]
        print("+", " ".join(cmd))
        from .config import workspace_root
        r = subprocess.run(cmd, cwd=workspace_root())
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
        local_hash = sha256(zip_path)
        print(f"dataset zip {zip_path} sha256={local_hash}")
        # idempotent: plain mkdir exits non-zero when the dir exists,
        # which failed every rerun after the first sync
        remote.ssh(f'if not exist "{remote.remote_dir}\\sori" '
                   f'mkdir "{remote.remote_dir}\\sori"')
        for f in sorted((ROOT / "sori").glob("*.py")):
            remote.push(f, f"sori/{f.name}")
        remote.push(zip_path, f"{exp}-data.zip")
        remote.push(cfg_path, f"pc_config_{exp}.json")
        remote_hash = remote.ssh_capture(
            'powershell -c "(Get-FileHash '
            f"'{remote.remote_dir}/{exp}-data.zip' "
            '-Algorithm SHA256).Hash"').strip().lower()
        if remote_hash != local_hash:
            raise SoriError(
                f"dataset zip hash mismatch after upload: local "
                f"{local_hash} vs remote {remote_hash or '(none)'}; "
                f"re-run train to re-sync before training on it")
        print("dataset zip sha256 verified on PC")
    else:
        # --skip-sync skips code+data, never the config: training with
        # a stale pc_config (old epochs/sentences) is a silent defect
        remote.push(cfg_path, f"pc_config_{exp}.json")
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
