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
import os
import re
from pathlib import Path

from .errors import ConfigError


def _is_checkout(path):
    """A sori source checkout (editable install / running from repo):
    characters live beside the package, as they always have."""
    return (path / "pyproject.toml").is_file() \
        and (path / "characters" / "_template").is_dir()


def workspace_root(cwd=None, pkg_parent=None):
    """Where characters/ lives.

    Order: $SORI_HOME; the source checkout when running from one
    (editable install); the nearest ancestor of the cwd that is a
    checkout or already holds characters/registry.json; else the cwd
    itself. The old rule (package parent) put characters inside
    site-packages for a plain `pip install .` -- init-character
    "worked" but created the user's data in the venv, where an
    uninstall/upgrade would take the voice dataset with it."""
    env = os.environ.get("SORI_HOME")
    if env:
        return Path(env).expanduser().resolve()
    pkg_parent = Path(pkg_parent).resolve() if pkg_parent \
        else Path(__file__).resolve().parent.parent
    if _is_checkout(pkg_parent):
        return pkg_parent
    cwd = Path(cwd).resolve() if cwd else Path.cwd().resolve()
    for cand in (cwd, *cwd.parents):
        if _is_checkout(cand) \
                or (cand / "characters" / "registry.json").is_file():
            return cand
    return cwd


ROOT = workspace_root()
CHARACTERS = ROOT / "characters"
REGISTRY = CHARACTERS / "registry.json"

# Shipped in code (not only characters/_template/) so a wheel install
# still seeds a useful sentences.txt; a test keeps the two in sync.
SENTENCES_EXAMPLE = """\
# Format: lang|tag|sentence   (4-6 s sentences, internal clause pause,
# varied wording, no near-duplicates; tag moods separately)
ko|calm|오늘은 날씨가 좋아서 산책하기 딱 좋은 날이에요, 같이 걸을까요?
ko|question|혹시 내일 시간 괜찮으세요, 같이 밥 먹으러 가요?
zh|caring|今天辛苦了，先坐下來休息一下，我陪你聊聊天。
zh|goodnight|晚安，早點休息，明天我再陪你說話。
"""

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
                "speech_rate_error_pct_max": 5.0,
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
    text = text.lstrip("\ufeff")  # Windows editors/PowerShell write a BOM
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
            if not key:
                raise ConfigError(f"config line has an empty key: "
                                  f"{lines[pos][1]!r}")
            if val in ("|", ">", "|-", ">-", "|+", ">+"):
                raise ConfigError(
                    f"config key {key!r}: YAML block scalars ({val}) "
                    f"are not supported; use a quoted one-line string")
            if key in out:
                raise ConfigError(f"duplicate config key {key!r}")
            pos += 1
            if val == "":
                if pos < len(lines) and lines[pos][0] > indent:
                    out[key] = parse_block(lines[pos][0])
                elif pos < len(lines) and lines[pos][0] == indent \
                        and lines[pos][1].startswith("- "):
                    # YAML allows block lists at the key's own indent:
                    #   languages:
                    #   - ko
                    out[key] = parse_block(indent)
                else:
                    out[key] = {}
            else:
                out[key] = _scalar(val)
        return out

    if not lines:
        return {}
    out = parse_block(lines[0][0])
    if pos < len(lines):
        # inconsistent indentation used to silently drop the rest of
        # the file (a section indented 4 then 2 lost the 2-space keys)
        raise ConfigError(
            f"config indentation error near {lines[pos][1]!r}: "
            f"check the indent of this and the lines above it")
    return out


def _strip_comment(line):
    quote = None
    for i, ch in enumerate(line):
        if ch in "\"'":
            if quote == ch:
                quote = None
            elif quote is None:
                # a quote only opens a quoted scalar at a value
                # boundary; an apostrophe inside a word ("don't")
                # must not swallow a following " # comment"
                prev = line[:i].rstrip()
                if not prev or prev[-1] in ":[,":
                    quote = ch
        elif ch == "#" and quote is None and (i == 0 or line[i - 1] == " "):
            return line[:i]
    return line


def _split_inline(inner):
    parts, buf, quote = [], [], None
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote and (len(buf) < 2 or buf[-2] != "\\"):
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _scalar(v):
    if v.startswith("[") and not v.endswith("]"):
        raise ConfigError(f"unclosed inline list in config: {v!r}")
    if v[:1] in ("\"", "'") and not (len(v) >= 2 and v[-1] == v[0]):
        raise ConfigError(f"unclosed quoted string in config: {v!r}")
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [_scalar(x.strip()) for x in _split_inline(inner)] if inner else []
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        body = v[1:-1]
        if v[0] == '"':
            body = body.replace("\\\\", "\x00").replace('\\"', '"') \
                .replace("\\n", "\n").replace("\\t", "\t") \
                .replace("\\r", "\r")
            body = re.sub(r"\\u([0-9a-fA-F]{4})",
                          lambda m: chr(int(m.group(1), 16)), body)
            body = body.replace("\x00", "\\")
        else:
            body = body.replace("''", "'")  # YAML single-quote escape
        return body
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
    if isinstance(v, str):
        # Quote anything _scalar would read back as another type or
        # value ("123", "true", "~", leading/trailing space, "- x"):
        # dump->parse must round-trip, it silently changed types.
        needs = (v == "" or v != v.strip()
                 or v.lower() in ("true", "false", "null", "~", "none")
                 or v.startswith(("- ", "#", "[", "{", '"', "'"))
                 or any(c in v for c in ":#[]{}'\"\n\t")
                 or any(ord(c) < 0x20 for c in v))
        if not needs:
            try:
                float(v)
                needs = True
            except ValueError:
                pass
        if needs:
            esc = v.replace("\\", "\\\\").replace('"', '\\"') \
                .replace("\n", "\\n").replace("\t", "\\t") \
                .replace("\r", "\\r")
            esc = "".join(c if ord(c) >= 0x20 else f"\\u{ord(c):04x}"
                          for c in esc)
            return '"' + esc + '"'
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
            # open-ended map: references by language (audition is NOT
            # open-ended; its sub-maps are handled below)
            if key == "references" and defaults[key]:
                # merge over defaults like every other section: a
                # partial references block (only ko edited) must not
                # silently drop the zh default and then fail validation
                merged = copy.deepcopy(defaults[key])
                for lang, sub in val.items():
                    if not isinstance(sub, dict):
                        raise ConfigError(
                            f"{dotted}.{lang} must be a mapping, "
                            f"got {sub!r}")
                    merged[lang] = _merge(defaults[key].get(
                        lang, next(iter(defaults[key].values()))), sub,
                        f"{dotted}.{lang}")
                out[key] = merged
            elif set(defaults[key]) and all(
                    isinstance(v, (str, list)) for v in defaults[key].values()) \
                    and key in ("sentences", "originals", "heldout", "modes", "combos"):
                if not isinstance(val, dict):
                    raise ConfigError(f"{dotted} must be a mapping, got {val!r}")
                out[key] = {**defaults[key], **val}
            else:
                out[key] = _merge(defaults[key], val, dotted)
        else:
            out[key] = val
    return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    # NaN/inf must fail: range checks like `x < 0` are False for NaN,
    # so clause_pause_s/head_s/metrics targets used to accept them
    import math
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def validate(cfg):
    """Return list of human-readable problems (empty = valid).

    Never raises on bad types: every field is type-checked so a typo
    in character.yaml produces a readable message, not a traceback.
    """
    p = []
    if not isinstance(cfg, dict):
        return [f"config must be a mapping, got {cfg!r}"]

    def _sec(name):
        v = cfg.get(name)
        if v is not None and not isinstance(v, dict):
            p.append(f"{name} must be a mapping, got {v!r}")
            return {}
        return v or {}

    if not cfg.get("name") or not isinstance(cfg.get("name"), str) \
            or not _NAME_RE.match(cfg.get("name") or ""):
        p.append("name is required and must use letters, digits, "
                 "'-' or '_' (character folder name)")
    langs = cfg.get("languages")
    if not isinstance(langs, list) or not langs \
            or not all(isinstance(x, str)
                       and re.match(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]+)?$", x)
                       for x in langs):
        p.append("languages must be a non-empty list of language "
                 "codes, e.g. [ko, zh]")
        langs = [x for x in langs if isinstance(x, str)] \
            if isinstance(langs, list) else []
    if len(set(langs)) != len(langs):
        p.append(f"languages has duplicates: {langs}")
    refs = _sec("references")
    if isinstance(refs, dict):
        # every reference entry, not only configured languages: the
        # fallback in evaluate._reference can pick any of them, and a
        # non-string path/text crashes far downstream
        for lang, ref in refs.items():
            if not isinstance(ref, dict) \
                    or not isinstance(ref.get("path"), str) \
                    or not isinstance(ref.get("text"), str):
                p.append(f"references.{lang} must have string path "
                         f"and text, got {ref!r}")
    for lang in langs:
        ref = refs.get(lang) if isinstance(refs, dict) else None
        if not isinstance(ref, dict) or not ref.get("path"):
            p.append(f"references.{lang}.path is required "
                     f"(clean 5-10 s reference clip for {lang})")
        elif not ref.get("text"):
            p.append(f"references.{lang}.text is required "
                     f"(exact sentence spoken in the reference clip)")
    host = _sec("hosts").get("train") or {}
    if not isinstance(host, dict):
        p.append(f"hosts.train must be a mapping, got {host!r}")
        host = {}
    if host.get("kind") not in ("local", "ssh"):
        p.append("hosts.train.kind must be 'local' or 'ssh'")
    if host.get("kind") == "ssh" and not host.get("host"):
        p.append("hosts.train.host is required when kind is 'ssh' "
                 "(SSH alias/hostname you control; stays local)")
    t = _sec("training")
    if t.get("base_model") != "v2ProPlus":
        p.append(f"training.base_model must be 'v2ProPlus' (the only "
                 f"supported base; other values were silently ignored), "
                 f"got {t.get('base_model')!r}")
    for k in ("s2_epochs", "s1_epochs", "batch_size"):
        if not _is_int(t.get(k)) or t[k] <= 0:
            p.append(f"training.{k} must be a positive integer, got {t.get(k)!r}")
    for k, ep in (("s2_checkpoints", "s2_epochs"),
                  ("s1_checkpoints", "s1_epochs")):
        v = t.get(k)
        if not isinstance(v, list) or not v \
                or not all(_is_int(x) and x > 0 for x in v):
            p.append(f"training.{k} must be a list of positive epochs, got {v!r}")
        else:
            if v != sorted(set(v)):
                p.append(f"training.{k} must be sorted without duplicates, got {v}")
            if _is_int(t.get(ep)) and max(v) > t[ep]:
                p.append(f"training.{k} max {max(v)} exceeds training.{ep} "
                         f"{t[ep]} (checkpoint would never be written)")
    g = _sec("generation")
    if g.get("text_split_method") != "cut5":
        p.append("generation.text_split_method must be 'cut5' "
                 "(cut1 compresses pauses; see docs/LESSONS.md)")
    modes = g.get("modes") or {}
    if not isinstance(modes, dict):
        p.append(f"generation.modes must be a mapping, got {modes!r}")
    else:
        for lang, mode in modes.items():
            if mode not in ("clause", "whole"):
                p.append(f"generation.modes.{lang} must be 'clause' or "
                         f"'whole', got {mode!r}")
    if not _is_num(g.get("temperature")) or not (0 < g["temperature"] <= 2):
        p.append(f"generation.temperature must be a number in (0, 2], "
                 f"got {g.get('temperature')!r}")
    if not _is_num(g.get("top_p")) or not (0 < g["top_p"] <= 1):
        p.append(f"generation.top_p must be a number in (0, 1], "
                 f"got {g.get('top_p')!r}")
    if not _is_int(g.get("top_k")) or g["top_k"] <= 0:
        p.append(f"generation.top_k must be a positive integer, "
                 f"got {g.get('top_k')!r}")
    if not _is_int(g.get("seed")) or g["seed"] < 0:
        p.append(f"generation.seed must be a non-negative integer, "
                 f"got {g.get('seed')!r}")
    if not _is_num(g.get("repetition_penalty")) \
            or g["repetition_penalty"] <= 0:
        p.append("generation.repetition_penalty must be a positive number")
    if not _is_num(g.get("clause_pause_s")) or g["clause_pause_s"] < 0:
        p.append("generation.clause_pause_s must be a non-negative number")
    if g.get("device") not in ("cpu", "cuda"):
        p.append(f"generation.device must be 'cpu' or 'cuda', "
                 f"got {g.get('device')!r}")
    pp = _sec("preprocess")
    for k in ("head_s", "tail_s", "internal_cap_s"):
        if not _is_num(pp.get(k)) or pp[k] < 0:
            p.append(f"preprocess.{k} must be a non-negative number, "
                     f"got {pp.get(k)!r}")
    if not _is_num(pp.get("target_voiced_rms_db")) \
            or not (-60 <= pp["target_voiced_rms_db"] <= 0):
        p.append("preprocess.target_voiced_rms_db must be in [-60, 0]")
    cap = _sec("capture")
    if not _is_int(cap.get("parallel")) or not (1 <= cap["parallel"] <= 16):
        p.append(f"capture.parallel must be an integer in [1, 16], "
                 f"got {cap.get('parallel')!r}")
    if not _is_num(cap.get("speed")) or not (0.5 <= cap["speed"] <= 2.0):
        p.append(f"capture.speed must be a number in [0.5, 2.0], "
                 f"got {cap.get('speed')!r}")
    m = _sec("metrics")
    for k in ("cosine_min", "heldout_cosine_avg_min"):
        if not _is_num(m.get(k)) or not (-1 <= m[k] <= 1):
            p.append(f"metrics.{k} must be a number in [-1, 1], got {m.get(k)!r}")
    for k in ("f0_error_pct_max", "articulation_error_pct_max",
              "speech_rate_error_pct_max", "silence_ratio_delta_max"):
        if not _is_num(m.get(k)) or m[k] < 0:
            p.append(f"metrics.{k} must be a non-negative number, got {m.get(k)!r}")
    aud = _sec("audition")
    held = aud.get("heldout") or {}
    if not isinstance(held, dict):
        p.append(f"audition.heldout must be a mapping, got {held!r}")
    if isinstance(held, dict):
        for lang, v in held.items():
            if not isinstance(v, list) \
                    or not all(isinstance(x, str) for x in v):
                p.append(f"audition.heldout.{lang} must be a list of "
                         f"sentences, got {v!r}")
    combos = aud.get("combos") or {}
    if not isinstance(combos, dict):
        p.append(f"audition.combos must be a mapping, got {combos!r}")
    if isinstance(combos, dict):
        for name, v in combos.items():
            if not isinstance(v, list) or len(v) != 2 \
                    or not all(_is_int(x) and x > 0 for x in v):
                p.append(f"audition.combos.{name} must be "
                         f"[s1_epoch, s2_epoch], got {v!r}")
    # string-typed fields: a number/list here crashes far downstream
    # (path joins, SSH command lines) instead of at load time
    exp = t.get("exp_name")
    if exp and (not isinstance(exp, str)
                or not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", exp)
                or ".." in exp):
        p.append(f"training.exp_name must be a plain name (letters, "
                 f"digits, '.', '-', '_'), got {exp!r}")
    for section, keys in (
            ("paths", ("gptsovits_dir", "fish_helper")),
            ("generation", ("s1_weights", "s2_weights")),
            ("capture", ("model",))):
        sec = _sec(section)
        for k in keys:
            if not isinstance(sec.get(k), str) or not sec.get(k):
                if section == "paths" and k == "fish_helper" \
                        and sec.get(k) == "":
                    continue  # optional; env var can supply it
                p.append(f"{section}.{k} must be a "
                         f"{'string' if k == 'fish_helper' else 'non-empty string'}, "
                         f"got {sec.get(k)!r}")
    for k in ("host", "user", "remote_dir", "ssh_options",
              "venv_python"):
        if not isinstance(host.get(k), str):
            p.append(f"hosts.train.{k} must be a string, "
                     f"got {host.get(k)!r}")
    for sub in ("sentences", "originals"):
        vals = aud.get(sub) or {}
        if not isinstance(vals, dict) or not all(
                isinstance(v, str) for v in vals.values()):
            p.append(f"audition.{sub} must map language -> string, "
                     f"got {vals!r}")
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
    for key in ("train", "generate", "audition"):
        if old.get(key) is not None \
                and not isinstance(old.get(key), dict):
            raise ConfigError(
                f"legacy config.yaml {key} must be a mapping, "
                f"got {old.get(key)!r}")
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
    try:
        if layout.config.is_file():
            raw = parse_yaml(layout.config.read_text(encoding="utf-8"))
        elif layout.legacy_config.is_file():
            legacy = parse_yaml(
                layout.legacy_config.read_text(encoding="utf-8"))
            if not isinstance(legacy, dict):
                raise ConfigError(
                    f"{layout.legacy_config} must be a mapping of "
                    f"config keys, got {type(legacy).__name__}")
            raw = _legacy_to_schema(legacy, name)
        else:
            raise ConfigError(
                f"no character.yaml in {base}. "
                f"Run: sori init-character {name}")
    except UnicodeDecodeError as e:
        raise ConfigError(f"config in {base} is not UTF-8 text: {e}")
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{layout.config} must be a mapping of config keys, "
            f"got {type(raw).__name__}")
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
