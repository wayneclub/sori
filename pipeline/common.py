"""Shared helpers: config, paths, audio metrics. No secrets here."""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = 32000
FRAME = 320  # 10 ms at 32 kHz


def character_dir(name):
    d = ROOT / "characters" / name
    if not d.is_dir():
        raise SystemExit(f"character folder not found: {d} "
                         "(copy characters/_template first)")
    return d


def load_config(name):
    """Minimal YAML-subset parser: `key: value` lines, `#` comments,
    one level of nesting via two-space indent. Enough for config.yaml."""
    path = character_dir(name) / "config.yaml"
    cfg, section = {}, None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        val = val.strip().strip('"').strip("'")
        if indent == 0 and val == "":
            section = key
            cfg[section] = {}
        elif indent > 0 and section:
            cfg[section][key] = _coerce(val)
        else:
            section = None
            cfg[key] = _coerce(val)
    cfg["_dir"] = str(character_dir(name))
    cfg.setdefault("name", name)
    return cfg


def _coerce(v):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def probe(path):
    """(sample_rate, channels, duration, mean_volume_db) or None."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 1000:
        return None
    r = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                        "-show_streams", "-show_format", str(p)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        info = json.loads(r.stdout)
        s = info["streams"][0]
        sr, ch = int(s["sample_rate"]), int(s["channels"])
        dur = float(info["format"]["duration"])
    except (KeyError, IndexError, ValueError, json.JSONDecodeError):
        return None
    v = subprocess.run(["ffmpeg", "-i", str(p), "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", v.stderr)
    return sr, ch, dur, float(m.group(1)) if m else -999.0


def is_valid_clip(path, min_dur=0.5):
    p = probe(path)
    return bool(p) and p[0] == SR and p[1] == 1 and p[2] > min_dur \
        and p[3] > -50


def frame_silence(y, thresh_db=-40.0):
    import numpy as np
    n = len(y) // FRAME
    frames = y[:n * FRAME].reshape(n, FRAME).astype(np.float64) / 32768.0
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12) < thresh_db


def silence_ratio(y):
    sil = frame_silence(y)
    return float(sil.mean()) if len(sil) else 0.0


def articulation_cps(y, text):
    """Characters per voiced second (silence excluded). Perceived speed
    tracks this, not total duration."""
    chars = len(re.sub(r"[\s\W_]", "", text, flags=re.UNICODE))
    sil = frame_silence(y)
    voiced_s = float((~sil).sum()) * FRAME / SR
    return chars / voiced_s if voiced_s > 0 else 0.0


def f0_stats(path):
    """Median/p10/p90 F0 via librosa YIN with energy gate; None if absent."""
    try:
        import librosa
        import numpy as np
    except ImportError:
        return None
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    f0 = librosa.yin(y, fmin=80, fmax=500, sr=sr)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    voiced = f0[:n][rms[:n] > np.percentile(rms[:n], 40)]
    if len(voiced) < 5:
        return None
    return {"median": float(np.median(voiced)),
            "p10": float(np.percentile(voiced, 10)),
            "p90": float(np.percentile(voiced, 90))}


def read_train_list(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(line.split("|", 3))
    return rows


def write_train_list(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        "\n".join("|".join(r) for r in rows) + "\n", encoding="utf-8")
