"""Single config schema: characters/<name>/character.yaml.

Validated on load with human-readable errors. Defaults encode the
proven recipe (v2ProPlus, s2 6ep / s1 15ep / batch 2, checkpoints
s2 e2/e4/e6 + s1 e5/e10/e15, cut5, Korean clause assembly, Chinese
whole-sentence with Chinese reference, silence trim 0.05/0.10/0.35).

No secrets in this file, ever: API keys and voice reference IDs come
from the environment / credential store at runtime. Host values are
placeholders in the template; real values stay in your local copy
(character folders are gitignored except _template).

Legacy `config.yaml` (pre-0.2 flat layout) is still read and mapped
onto this schema, so old character folders keep working.
"""
import copy
import re
from pathlib import Path

from .errors import ConfigError

ROOT = Path(__file__).resolve().parent.parent
CHARACTERS = ROOT / "characters"
REGISTRY = CHARACTERS / "registry.json"

DEFAULTS = {
    "name": None,
    "languages": ["ko", "zh"],
    "paths": {"gptsovits_dir": "/path/to/GPT-SoVITS", "fish_helper": ""},
    "hosts": {"train": {"kind": "local", "host": "", "user": "",
                        "remote_dir": "C:/Users/YOU/voice-clone-train",
                        "ssh_options": "", "venv_python": "venv/Scripts/python.exe"}},
    "references": {
        "ko": {"path": "refs/ref-ko.wav", "text": ""},
        "zh": {"path": "refs/ref-zh.wav", "text": ""},
    },
    "training": {"base_model": "v2ProPlus", "s2_epochs": 6, "s1_epochs": 15,
                 "batch_size": 2, "s2_checkpoints": [2, 4, 6],
                 "s1_checkpoints": [5, 10, 15], "exp_name": ""},
    "preprocess": {"head_s": 0.05, "tail_s": 0.10, "internal_cap_s": 0.35,
                   "target_voiced_rms_db": -20.0},
    "generation": {"s1_weights": "weights/character-e5.ckpt",
                   "s2_weights": "weights/character_e6.pth",
                   "temperature": 0.8, "top_k": 15, "top_p": 1.0,
                   "seed": 123, "repetition_penalty": 1.35,
                   "text_split_method": "cut5",
                   "modes": {"ko": "clause", "zh": "whole"},
                   "clause_pause_s": 0.30, "device": "cpu"},
    "audition": {"sentences": {"ko": "", "zh": ""},
                 "originals": {"ko": "audition/ko-original.wav",
                               "zh": "audition/zh-original.wav"},
                 "heldout": {"ko": []},
                 "combos": {"A": [15, 6], "B": [15, 4], "C": [10, 4]}},
    "metrics": {"cosine_min": 0.89, "heldout_cosine_avg_min": 0.90,
                "f0_error_pct_max": 5.0, "articulation_error_pct_max": 5.0,
                "silence_ratio_delta_max": 0.05},
    "capture": {"model": "s3-pro-free", "parallel": 3, "speed": 1.0},
}

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


# ---------------------------------------------------------------- layout
class Layout:
    """Deterministic per-character directory layout (see ARCHITECTURE)."""

    def __init__(self, root):
        self.root = Path(root)
        self.config = self.root / "character.yaml"
        self.legacy_config = self.root / "config.yaml"
        self.sentences = self.root / "sentences.txt"
        self.state = self.root / "state.json"
        self.raw_wav = self.root / "data" / "raw" / "wav"
        self.raw_list = self.root / "data" / "raw" / "train.list"
        self.import_list = self.root / "data" / "raw" / "train-import.list"
        self.import_work = self.root / "data" / "raw" / "import-work"
        self.transcripts_todo = self.root / "data" / "raw" / "transcripts.todo.txt"
        self.trim_wav = self.root / "data" / "trim" / "wav"
        self.trim_list = self.root / "data" / "trim" / "train.list"
        self.trim_stats = self.root / "reports" / "trim_stats.json"
        self.refs = self.root / "refs"
        self.weights = self.root / "weights"
        self.audition = self.root / "audition"
        self.reports = self.root / "reports"
        self.backup = self.root / "backup"

    def ensure(self):
        for d in (self.raw_wav, self.trim_wav, self.refs, self.weights,
                  self.audition, self.reports, self.backup):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def resolve(self, rel):
        p = Path(rel).expanduser()
        return p if p.is_absolute() else self.root / p


def character_dir(name):
    if not _NAME_RE.match(name or ""):
        raise ConfigError(
            f"invalid character name {name!r}: use letters, digits, - or _")
    return CHARACTERS / name


def list_characters():
    if not CHARACTERS.is_dir():
        return []
    return sorted(p.name for p in CHARACTERS.iterdir()
                  if p.is_dir() and not p.name.startswith("_"))


# ------------------------------------------------------------ YAML subset
def parse_yaml(text):
    """Small YAML subset: nested maps by indent, block/inline lists,
    scalars, quoted strings, comments. Enough for character.yaml and
    dependency-free (the training PC venv stays untouched)."""
    lines = []
    for raw in text.splitlines():
        stripped = _strip_comment(raw).rstrip()
        if stripped.strip():
            indent = len(stripped) - len(stripped.lstrip())
            lines.append((indent, stripped.strip()))
    pos = 0

    def parse_block(indent):
        nonlocal pos
        if pos < len(lines) and lines[pos][1].startswith("- "):
            out = []
            while pos < len(lines) and lines[pos][0] == indent \
                    and lines[pos][1].startswith("- "):
                out.append(_scalar(lines[pos][1][2:].strip()))
                pos += 1
            return out
        out = {}
        while pos < len(lines) and lines[pos][0] == indent:
            key, sep, val = lines[pos][1].partition(":")
            if not sep:
                raise ConfigError(f"config line not 'key: value': "
                                  f"{lines[pos][1]!r}")
            key, val = key.strip(), val.strip()
            pos += 1
            if val == "":
                if pos < len(lines) and lines[pos][0] > indent:
                    out[key] = parse_block(lines[pos][0])
                else:
                    out[key] = {}
            else:
                out[key] = _scalar(val)
        return out

    return parse_block(lines[0][0]) if lines else {}


def _strip_comment(line):
    quote = None
    for i, ch in enumerate(line):
        if ch in "\"'":
            quote = None if quote == ch else (quote or ch)
        elif ch == "#" and quote is None and (i == 0 or line[i - 1] == " "):
            return line[:i]
    return line


def _scalar(v):
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [_scalar(x.strip()) for x in inner.split(",")] if inner else []
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() in ("null", "~", "none"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def dump_yaml(data, indent=0):
    out = []
    for key, val in data.items():
        pad = "  " * indent
        if isinstance(val, dict):
            out.append(f"{pad}{key}:")
            out.extend(dump_yaml(val, indent + 1))
        elif isinstance(val, list):
            inner = ", ".join(_fmt_scalar(x) for x in val)
            out.append(f"{pad}{key}: [{inner}]")
        else:
            out.append(f"{pad}{key}: {_fmt_scalar(val)}")
    return out


def _fmt_scalar(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return ""
    if isinstance(v, str) and (v == "" or any(c in v for c in ":#[]{}'\"")):
        return '"' + v.replace('"', '\\"') + '"'
    return str(v)


# -------------------------------------------------------------- validation
def _merge(defaults, user, path=""):
    out = copy.deepcopy(defaults)
    for key, val in (user or {}).items():
        dotted = f"{path}.{key}" if path else key
        if key not in defaults:
            raise ConfigError(
                f"unknown config key {dotted!r}. Known keys here: "
                + ", ".join(sorted(defaults)))
        if isinstance(defaults[key], dict):
            if not isinstance(val, dict):
                raise ConfigError(f"{dotted} must be a mapping, got {val!r}")
            # open-ended maps (references/audition sentences by language)
            if defaults[key] and all(isinstance(v, dict)
                                     for v in defaults[key].values()):
                out[key] = {lang: _merge(defaults[key].get(
                    lang, next(iter(defaults[key].values()))), sub,
                    f"{dotted}.{lang}") for lang, sub in val.items()}
            elif set(defaults[key]) and all(
                    isinstance(v, (str, list)) for v in defaults[key].values()) \
                    and key in ("sentences", "originals", "heldout", "modes"):
                out[key] = {**defaults[key], **val}
            else:
                out[key] = _merge(defaults[key], val, dotted)
        else:
            out[key] = val
    return out


def validate(cfg):
    """Return list of human-readable problems (empty = valid)."""
    p = []
    if not cfg.get("name"):
        p.append("name is required (character folder name)")
    langs = cfg.get("languages")
    if not isinstance(langs, list) or not langs \
            or not all(isinstance(x, str) and x for x in langs):
        p.append("languages must be a non-empty list, e.g. [ko, zh]")
        langs = []
    for lang in langs:
        ref = cfg.get("references", {}).get(lang)
        if not ref or not ref.get("path"):
            p.append(f"references.{lang}.path is required "
                     f"(clean 5-10 s reference clip for {lang})")
    host = cfg["hosts"]["train"]
    if host.get("kind") not in ("local", "ssh"):
        p.append("hosts.train.kind must be 'local' or 'ssh'")
    if host.get("kind") == "ssh" and not host.get("host"):
        p.append("hosts.train.host is required when kind is 'ssh' "
                 "(SSH alias/hostname you control; stays local)")
    t = cfg["training"]
    for k in ("s2_epochs", "s1_epochs", "batch_size"):
        if not isinstance(t.get(k), int) or t[k] <= 0:
            p.append(f"training.{k} must be a positive integer, got {t.get(k)!r}")
    for k in ("s2_checkpoints", "s1_checkpoints"):
        v = t.get(k)
        if not isinstance(v, list) or not v \
                or not all(isinstance(x, int) and x > 0 for x in v):
            p.append(f"training.{k} must be a list of positive epochs, got {v!r}")
    g = cfg["generation"]
    if g.get("text_split_method") != "cut5":
        p.append("generation.text_split_method must be 'cut5' "
                 "(cut1 compresses pauses; see docs/LESSONS.md)")
    for lang, mode in g.get("modes", {}).items():
        if mode not in ("clause", "whole"):
            p.append(f"generation.modes.{lang} must be 'clause' or 'whole', "
                     f"got {mode!r}")
    if not (0 < float(g.get("temperature", 0)) <= 2):
        p.append("generation.temperature must be in (0, 2]")
    if not isinstance(g.get("top_k"), int) or g["top_k"] <= 0:
        p.append("generation.top_k must be a positive integer")
    pp = cfg["preprocess"]
    for k in ("head_s", "tail_s", "internal_cap_s"):
        if not isinstance(pp.get(k), (int, float)) or pp[k] < 0:
            p.append(f"preprocess.{k} must be a non-negative number")
    return p


def _legacy_to_schema(old, name):
    """Map pre-0.2 flat config.yaml onto the schema."""
    cfg = {"name": old.get("name", name), "paths": {}, "hosts": {"train": {}},
           "references": {}, "training": {}, "generation": {},
           "audition": {"sentences": {}, "originals": {}}}
    if old.get("gptsovits_dir"):
        cfg["paths"]["gptsovits_dir"] = old["gptsovits_dir"]
    if old.get("fish_helper"):
        cfg["paths"]["fish_helper"] = old["fish_helper"]
    host = cfg["hosts"]["train"]
    host["kind"] = "local" if old.get("train_host", "local") == "local" else "ssh"
    if host["kind"] == "ssh":
        host["host"] = old["train_host"]
    for old_k, new_k in (("train_user", "user"),
                         ("train_remote_dir", "remote_dir"),
                         ("train_ssh_options", "ssh_options")):
        if old.get(old_k):
            host[new_k] = old[old_k]
    cfg["training"] = old.get("train", {}) or {}
    gen = old.get("generate", {}) or {}
    for lang in ("ko", "zh"):
        if gen.get(f"ref_{lang}"):
            cfg["references"][lang] = {
                "path": gen[f"ref_{lang}"],
                "text": gen.get(f"ref_{lang}_text", "")}
    for k in ("s1_weights", "s2_weights", "temperature", "top_k", "seed"):
        if k in gen:
            cfg["generation"][k] = gen[k]
    aud = old.get("audition", {}) or {}
    for lang in ("ko", "zh"):
        if aud.get(f"{lang}_text"):
            cfg["audition"]["sentences"][lang] = aud[f"{lang}_text"]
        if aud.get(f"{lang}_original"):
            cfg["audition"]["originals"][lang] = aud[f"{lang}_original"]
    return cfg


def load_character(name, root=None):
    """Return (config dict with defaults applied, Layout)."""
    base = Path(root) if root else character_dir(name)
    layout = Layout(base)
    if layout.config.is_file():
        raw = parse_yaml(layout.config.read_text(encoding="utf-8"))
    elif layout.legacy_config.is_file():
        raw = _legacy_to_schema(
            parse_yaml(layout.legacy_config.read_text(encoding="utf-8")), name)
    else:
        raise ConfigError(
            f"no character.yaml in {base}. Run: sori init-character {name}")
    raw.setdefault("name", name)
    cfg = _merge(DEFAULTS, raw)
    problems = validate(cfg)
    if problems:
        raise ConfigError("invalid character.yaml:\n  - "
                          + "\n  - ".join(problems))
    if cfg["name"] != name and root is None:
        raise ConfigError(f"character.yaml name {cfg['name']!r} does not "
                          f"match folder {name!r}")
    return cfg, layout


def template_yaml(name):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["name"] = name
    cfg["references"]["ko"]["text"] = "exact sentence spoken in ref-ko.wav"
    cfg["references"]["zh"]["text"] = "exact sentence spoken in ref-zh.wav"
    cfg["audition"]["sentences"] = {
        "ko": "fixed Korean audition sentence",
        "zh": "fixed Chinese audition sentence"}
    header = ("# sori character config. No secrets here: API keys and voice\n"
              "# reference IDs come from the environment at runtime.\n"
              "# Real host/path values stay in this local folder (gitignored).\n")
    return header + "\n".join(dump_yaml(cfg)) + "\n"
