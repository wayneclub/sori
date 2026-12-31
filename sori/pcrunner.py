#!/usr/bin/env python3
"""PC-side GPT-SoVITS v2ProPlus training runner (runs ON the GPU PC).

Generalized from a proven 600-clip run. Stages: prepare, preprocess
(1-get-text / 2-get-hubert-wav32k / 2-get-sv / 3-get-semantic), s2, s1,
audition. Config comes from a JSON file (see sori/pc_config.example.json)
so no character names, paths or reference texts live in code.

Usage on the PC:
  python -m sori.pcrunner --config pc_config.json            # all stages
  python -m sori.pcrunner --config pc_config.json s2 s1      # subset
  python -m sori.pcrunner --config pc_config.json --dry-run  # print plan

Checkpoint policy: save interval derives from the requested
checkpoints (default s2 e2/e4/e6, s1 e5/e10/e15). Keep every checkpoint: audition and
sweep variants must never need a retrain. Experiment name is unique per
run; old experiments/weights are never overwritten.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PRE = {
    "s2g": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
    "s2d": "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth",
    "s1": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "sv": "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
    "bert": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    "hubert": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    "s2_config": "GPT_SoVITS/configs/s2v2ProPlus.json",
    "s1_config": "GPT_SoVITS/configs/s1longer-v2.yaml",
}
VERSION = "v2ProPlus"
SOVITS_ROOT = "SoVITS_weights_v2ProPlus"
GPT_ROOT = "GPT_weights_v2ProPlus"


def _pos_int(cfg, key, default):
    v = cfg.get(key, default)
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        raise ValueError(f"pc config {key} must be a positive "
                         f"integer, got {v!r}")
    return v


def _save_interval(checkpoints, default):
    """GPT-SoVITS saves every N epochs (one interval, not a list).
    The gcd of the requested checkpoints is the largest interval
    that still writes every requested epoch (extra intermediate
    checkpoints are kept, per policy). Hard-coding 2/5 silently
    ignored training.s*_checkpoints from character.yaml."""
    import math
    if not checkpoints:
        return default
    vals = []
    for v in checkpoints:
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"pc config checkpoints must be positive "
                             f"epochs, got {checkpoints!r}")
        vals.append(v)
    interval = vals[0]
    for v in vals[1:]:
        interval = math.gcd(interval, v)
    return interval


class Runner:
    def __init__(self, cfg):
        if not isinstance(cfg, dict):
            raise ValueError("pc config must be a JSON object")
        for key in ("base_dir", "data_dir", "exp_name"):
            if not isinstance(cfg.get(key), str) or not cfg.get(key):
                raise ValueError(f"pc config {key} must be a non-empty "
                                 f"string, got {cfg.get(key)!r}")
        self.cfg = cfg
        self.base = Path(cfg["base_dir"])          # work dir on the PC
        self.repo = self.base / cfg.get("gptsovits_dir", "GPT-SoVITS")
        self.py = self.base / cfg.get("venv_python",
                                      "venv/Scripts/python.exe")
        self.data = self.base / cfg["data_dir"]    # unzipped dataset
        self.exp = cfg["exp_name"]
        self.exp_dir = self.repo / "logs" / self.exp
        self.status = self.base / f"stage_status_{self.exp}.json"
        self.s2_epochs = _pos_int(cfg, "s2_epochs", 6)
        self.s1_epochs = _pos_int(cfg, "s1_epochs", 15)
        self.batch = _pos_int(cfg, "batch_size", 2)
        self.s2_save_every = _save_interval(
            cfg.get("s2_checkpoints"), 2)
        self.s1_save_every = _save_interval(
            cfg.get("s1_checkpoints"), 5)

    # -- plumbing ------------------------------------------------------
    def env(self, extra=None):
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"          # avoid cp950 failures on Windows
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(self.repo) + os.pathsep + \
            str(self.repo / "GPT_SoVITS")
        ff = self.base / "tools" / "ffmpeg" / "bin"
        if ff.exists():
            env["PATH"] = str(ff) + os.pathsep + env.get("PATH", "")
        if extra:
            env.update(extra)
        return env

    def run(self, cmd, cwd=None, env=None):
        print("+", " ".join(str(c) for c in cmd), flush=True)
        subprocess.run([str(c) for c in cmd], cwd=cwd,
                       env=self.env(env), check=True)

    def mark(self, stage, state, **extra):
        data = {}
        if self.status.exists():
            try:
                data = json.loads(self.status.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[stage] = {"state": state,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        self.status.parent.mkdir(parents=True, exist_ok=True)
        self.status.write_text(json.dumps(data, ensure_ascii=False,
                                          indent=2), encoding="utf-8")

    def stage(self, fn):
        print(f"\n[{time.strftime('%H:%M:%S')}] === {fn.__name__} ===",
              flush=True)
        self.mark(fn.__name__, "running")
        t0 = time.time()
        try:
            fn()
        except Exception as e:
            self.mark(fn.__name__, "failed", error=repr(e),
                      seconds=round(time.time() - t0, 1))
            raise
        self.mark(fn.__name__, "done", seconds=round(time.time() - t0, 1))
        print(f"[{fn.__name__}] done in {time.time() - t0:.1f}s", flush=True)

    # -- stages --------------------------------------------------------
    def prepare(self):
        """Unzip dataset if needed, absolutize train list, verify GPU."""
        list_name = self.cfg.get("train_list", "train-trim-relative.list")
        if not (self.data / list_name).exists():
            if not self.cfg.get("data_zip"):
                raise FileNotFoundError(
                    f"train list not found: {self.data / list_name} "
                    f"and pc config has no data_zip to extract")
            zip_path = self.base / self.cfg["data_zip"]
            if not zip_path.is_file():
                raise FileNotFoundError(
                    f"dataset zip not found: {zip_path} "
                    f"(prepare ran before sync?)")
            self.data.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as z:
                base = self.data.resolve()
                for m in z.infolist():  # zip-slip guard
                    if not (base / m.filename).resolve().is_relative_to(base):
                        raise ValueError(f"unsafe zip entry {m.filename}")
                z.extractall(self.data)
        list_path = self.data / list_name
        if not list_path.exists():
            raise FileNotFoundError(
                f"train list not found: {list_path} (dataset zip "
                f"missing or prepare ran before sync?)")
        lines = [l for l in list_path
                 .read_text(encoding="utf-8").splitlines() if l]
        expected = self.cfg.get("expected_clips")
        if expected and len(lines) != int(expected):
            raise ValueError(f"expected {expected} clips, "
                             f"list has {len(lines)}")
        if not lines:
            raise ValueError(f"empty train list: {list_path}")
        out, langs = [], {}
        for n, line in enumerate(lines, 1):
            parts = line.split("|", 3)
            if len(parts) != 4:
                raise ValueError(f"{list_path}:{n}: expected "
                                 f"path|speaker|lang|text")
            path, spk, lang, text = parts
            wav = self.data / path
            if not wav.exists():
                raise FileNotFoundError(f"clip not found: {wav}")
            langs[lang] = langs.get(lang, 0) + 1
            out.append(f"{wav}|{spk}|{lang}|{text}")
        (self.data / "train.list").write_text("\n".join(out) + "\n",
                                              encoding="utf-8")
        print("data ready:", langs)
        # Silent CPU fallback turns minutes into hours: fail loudly.
        self.run([self.py, "-c",
                  "import torch; assert torch.cuda.is_available(), "
                  "'CUDA not available'; print('torch', torch.__version__,"
                  " torch.cuda.get_device_name(0))"])

    def preprocess(self):
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        base_env = {
            "inp_text": str(self.data / "train.list"),
            "inp_wav_dir": str(self.data / "wav"),
            "exp_name": self.exp, "opt_dir": str(self.exp_dir),
            "i_part": "0", "all_parts": "1",
            "_CUDA_VISIBLE_DEVICES": "0", "is_half": "True",
            "version": VERSION,
        }
        steps = [
            ("GPT_SoVITS/prepare_datasets/1-get-text.py",
             {"bert_pretrained_dir": str(self.repo / PRE["bert"])}),
            ("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py",
             {"cnhubert_base_dir": str(self.repo / PRE["hubert"])}),
            ("GPT_SoVITS/prepare_datasets/2-get-sv.py",
             {"sv_path": str(self.repo / PRE["sv"])}),
            ("GPT_SoVITS/prepare_datasets/3-get-semantic.py",
             {"pretrained_s2G": str(self.repo / PRE["s2g"]),
              "s2config_path": PRE["s2_config"]}),
        ]
        for script, extra in steps:
            self.run([self.py, "-s", script], cwd=self.repo,
                     env={**base_env, **extra})
            if "1-get-text" in script:
                self._merge_part("2-name2text-0.txt", "2-name2text.txt")
            if "3-get-semantic" in script:
                self._merge_part("6-name2semantic-0.tsv",
                                 "6-name2semantic.tsv",
                                 header="item_name\tsemantic_audio")
        print("hubert:", len(list((self.exp_dir / "4-cnhubert")
                                  .glob("*.pth"))),
              "wav32k:", len(list((self.exp_dir / "5-wav32k")
                                  .glob("*.wav"))),
              "sv:", len(list((self.exp_dir / "7-sv_cn").glob("*.pth"))))

    def _merge_part(self, part_name, out_name, header=None):
        part = self.exp_dir / part_name
        if not part.is_file():
            raise FileNotFoundError(
                f"preprocess part output missing: {part} "
                f"(the prepare_datasets step above failed silently?)")
        lines = [l for l in part.read_text(encoding="utf-8")
                 .splitlines() if l.strip()]
        if not lines:
            raise ValueError(f"preprocess part output empty: {part}")
        body = ([header] if header else []) + lines
        (self.exp_dir / out_name).write_text("\n".join(body) + "\n",
                                             encoding="utf-8")
        part.unlink()
        print(out_name, "lines:", len(lines))

    def s2(self):
        data = json.loads((self.repo / PRE["s2_config"])
                          .read_text(encoding="utf-8"))
        (self.exp_dir / f"logs_s2_{VERSION}").mkdir(parents=True,
                                                    exist_ok=True)
        (self.repo / SOVITS_ROOT).mkdir(exist_ok=True)
        data["train"].update({
            "batch_size": self.batch, "epochs": self.s2_epochs,
            "text_low_lr_rate": 0.4,
            "pretrained_s2G": PRE["s2g"], "pretrained_s2D": PRE["s2d"],
            "if_save_latest": False, "if_save_every_weights": True,
            "save_every_epoch": self.s2_save_every, "gpu_numbers": "0",
            "grad_ckpt": False, "lora_rank": 32,
        })
        data["model"]["version"] = VERSION
        data["data"]["exp_dir"] = data["s2_ckpt_dir"] = str(self.exp_dir)
        data["save_weight_dir"] = SOVITS_ROOT
        data["name"] = self.exp
        data["version"] = VERSION
        cfg = self.repo / f"tmp_s2_{self.exp}.json"
        cfg.write_text(json.dumps(data), encoding="utf-8")
        self.run([self.py, "-s", "GPT_SoVITS/s2_train.py",
                  "--config", cfg], cwd=self.repo)
        print("s2 weights:", sorted(
            p.name for p in (self.repo / SOVITS_ROOT)
            .glob(f"{self.exp}_e*.pth")))

    def s1(self):
        # YAML round-trip via the venv python (scientific-notation floats
        # in the stock config break naive parsers; yaml.load is safe).
        out = subprocess.run(
            [str(self.py), "-c",
             "import yaml,json,sys; print(json.dumps(yaml.load("
             "open(sys.argv[1],encoding='utf-8'),"
             "Loader=yaml.FullLoader)))",
             str(self.repo / PRE["s1_config"])],
            capture_output=True, text=True, env=self.env(), check=True)
        data = json.loads(out.stdout)
        (self.exp_dir / f"logs_s1_{VERSION}").mkdir(parents=True,
                                                    exist_ok=True)
        (self.repo / GPT_ROOT).mkdir(exist_ok=True)
        data["train"].update({
            "batch_size": self.batch, "epochs": self.s1_epochs,
            "save_every_n_epoch": self.s1_save_every, "if_save_every_weights": True,
            "if_save_latest": False, "if_dpo": False,
            "half_weights_save_dir": GPT_ROOT, "exp_name": self.exp,
        })
        data["pretrained_s1"] = PRE["s1"]
        data["train_semantic_path"] = str(self.exp_dir
                                          / "6-name2semantic.tsv")
        data["train_phoneme_path"] = str(self.exp_dir / "2-name2text.txt")
        data["output_dir"] = str(self.exp_dir / f"logs_s1_{VERSION}")
        cfg = self.repo / f"tmp_s1_{self.exp}.yaml"
        subprocess.run(
            [str(self.py), "-c",
             "import yaml,json,sys; yaml.dump(json.load(sys.stdin), "
             "open(sys.argv[1],'w',encoding='utf-8'))", str(cfg)],
            input=json.dumps(data), text=True, env=self.env(), check=True)
        self.run([self.py, "-s", "GPT_SoVITS/s1_train.py",
                  "--config_file", cfg], cwd=self.repo,
                 env={"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"})
        print("s1 weights:", sorted(
            p.name for p in (self.repo / GPT_ROOT)
            .glob(f"{self.exp}-e*.ckpt")))

    def audition(self):
        """Generate fixed-sentence auditions for A/B/C checkpoint combos.
        Sentences/refs come from config; Korean clause assembly, Chinese
        whole-sentence (see sori/tts.py rules)."""
        aud = self.cfg.get("audition")
        if not aud:
            print("no audition config; skipping")
            return
        out_dir = self.base / aud.get("out_dir", f"audition-{self.exp}")
        out_dir.mkdir(parents=True, exist_ok=True)
        combos = aud.get("combos", {
            "A": [self.s1_epochs, self.s2_epochs],
            "B": [self.s1_epochs, max(2, self.s2_epochs - 2)],
            "C": [max(5, self.s1_epochs - 5), max(2, self.s2_epochs - 2)],
        })
        job = {"exp": self.exp, "out_dir": str(out_dir), "combos": combos,
               "audition": aud, "data_dir": str(self.data)}
        job_path = self.base / f"audition_job_{self.exp}.json"
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        script = Path(__file__).parent / "pcaudition.py"
        self.run([self.py, script, "--job", job_path], cwd=self.repo)

    def plan(self):
        return {"exp_name": self.exp, "base_dir": str(self.base),
                "repo": str(self.repo), "data_dir": str(self.data),
                "s2_epochs": self.s2_epochs, "s1_epochs": self.s1_epochs,
                "s2_save_every": self.s2_save_every,
                "s1_save_every": self.s1_save_every,
                "batch_size": self.batch,
                "stages": ["prepare", "preprocess", "s2", "s1", "audition"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="pc_config.json path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("stages", nargs="*",
                    help="subset of prepare preprocess s2 s1 audition")
    args = ap.parse_args()
    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        ap.error(f"cannot read pc config {args.config}: {e}")
    try:
        runner = Runner(cfg)
    except ValueError as e:
        ap.error(str(e))
    print(json.dumps(runner.plan(), indent=2))
    if args.dry_run:
        print("dry-run only")
        return 0
    stages = args.stages or runner.plan()["stages"]
    unknown = [s for s in stages if s not in runner.plan()["stages"]]
    if unknown:
        ap.error(f"unknown stage(s) {unknown}; choose from "
                 f"{runner.plan()['stages']}")
    for name in stages:
        runner.stage(getattr(runner, name))
    print("ALL REQUESTED STAGES DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
