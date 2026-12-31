"""Audio primitives: probe/verify, silence analysis, trim, train
lists, checksum backup. One home for what used to be scattered across
pipeline/common.py, 03_preprocess.py and tools/backup.py."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

def find_tool(name):
    """ffmpeg/ffprobe: PATH first, then training-PC layout
    <base>/tools/ffmpeg/bin beside the repo or cwd (doctor already
    knew this layout; runtime calls did not, so import died with
    WinError 2 on the PC while doctor passed)."""
    found = shutil.which(name)
    if found:
        return found
    roots = [Path.cwd(), Path.cwd().parent,
             Path(__file__).resolve().parent.parent,
             Path(__file__).resolve().parent.parent.parent]
    for root in roots:
        for cand in (root / "tools" / "ffmpeg" / "bin" / f"{name}.exe",
                     root / "tools" / "ffmpeg" / "bin" / name):
            if cand.is_file():
                return str(cand)
    return name  # let subprocess raise; callers wrap with a hint


SR = 32000
FRAME = 320  # 10 ms at 32 kHz


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    """(sample_rate, channels, duration, mean_volume_db) or None."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 1000:
        return None
    try:
        r = subprocess.run([find_tool("ffprobe"), "-v", "quiet",
                            "-print_format", "json", "-show_streams",
                            "-show_format", str(p)],
                           capture_output=True, text=True)
    except OSError:
        return None  # ffprobe missing: probe fails, callers hint
    if r.returncode != 0:
        return None
    try:
        info = json.loads(r.stdout)
        s = info["streams"][0]
        sr, ch = int(s["sample_rate"]), int(s["channels"])
        dur = float(info["format"]["duration"])
    except (KeyError, IndexError, ValueError, json.JSONDecodeError):
        return None
    try:
        v = subprocess.run([find_tool("ffmpeg"), "-i", str(p), "-af",
                            "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True)
    except OSError:
        return None
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", v.stderr)
    return sr, ch, dur, float(m.group(1)) if m else -999.0


def is_valid_clip(path, min_dur=0.5):
    p = probe(path)
    return bool(p) and p[0] == SR and p[1] == 1 and p[2] > min_dur \
        and p[3] > -50


def convert_wav32k(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run([find_tool("ffmpeg"), "-y", "-v", "error",
                            "-i", str(src), "-ar", str(SR), "-ac", "1",
                            "-sample_fmt", "s16", str(dst)],
                           capture_output=True, text=True)
    except OSError:
        return False  # ffmpeg missing; caller raises with a hint
    return r.returncode == 0 and dst.is_file()


def to_int16(y):
    """Normalize any WAV sample dtype to int16 mono.

    Float WAVs are -1..1 (astype(int16) would zero them), int32 WAVs
    overflow int16, uint8 WAVs are offset binary. Multi-channel input
    keeps the first channel. Everything downstream (silence analysis,
    trim, metrics) assumes int16."""
    import numpy as np
    y = np.asarray(y)
    if y.ndim > 1:
        y = y[:, 0]
    if y.dtype.kind == "f":
        return (y.clip(-1, 1) * 32767).astype(np.int16)
    if y.dtype == np.uint8:
        return ((y.astype(np.int32) - 128) * 256).astype(np.int16)
    if y.dtype.kind in "iu" and y.dtype.itemsize > 2:
        return (y.astype(np.float64) / (1 << (8 * y.dtype.itemsize - 17))
                ).clip(-32768, 32767).astype(np.int16)
    return y.astype(np.int16)


def frame_silence(y, thresh_db=-40.0, sr=SR):
    """Per-10ms-frame silence mask. Frame size follows the clip's own
    sample rate: assuming 32 kHz for a 16 kHz clip halves voiced time
    and doubles every rate metric."""
    import numpy as np
    frame = max(1, int(round(sr / 100)))  # 10 ms
    n = len(y) // frame
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = y[:n * frame].reshape(n, frame).astype(np.float64) / 32768.0
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12) < thresh_db


def silence_ratio(y, sr=SR):
    sil = frame_silence(y, sr=sr)
    return float(sil.mean()) if len(sil) else 0.0


def char_count(text):
    """Spoken characters: letters/digits only (no spaces/punctuation)."""
    return len(re.sub(r"[\s\W_]", "", text or "", flags=re.UNICODE))


def voiced_seconds(y, sr=SR):
    sil = frame_silence(y, sr=sr)
    return float((~sil).sum()) * 0.01


def articulation_cps(y, text, sr=SR):
    """Characters per voiced second (silence excluded). Perceived speed
    tracks this, not total duration."""
    voiced_s = voiced_seconds(y, sr=sr)
    return char_count(text) / voiced_s if voiced_s > 0 else 0.0


def speech_rate_cps(y, text, sr=SR):
    """Characters per total second (pauses included). Articulation
    alone can look right while pauses inflate; total duration alone
    can match while words rush. Report both (docs/METRICS.md)."""
    dur = len(y) / sr if sr else 0.0
    return char_count(text) / dur if dur > 0 else 0.0


def f0_stats(path):
    """Median/p10/p90 F0 via librosa YIN with energy gate; None if absent."""
    try:
        import librosa
        import numpy as np
    except ImportError:
        return None
    try:
        y, sr = librosa.load(str(path), sr=SR, mono=True)
        f0 = librosa.yin(y, fmin=80, fmax=500, sr=sr)
    except Exception:
        return None  # unreadable clip: F0 unknown, not a crash
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    voiced = f0[:n][rms[:n] > np.percentile(rms[:n], 40)]
    if len(voiced) < 5:
        return None
    return {"median": float(np.median(voiced)),
            "p10": float(np.percentile(voiced, 10)),
            "p90": float(np.percentile(voiced, 90))}


def trim_clip(y, head_s=0.05, tail_s=0.10, internal_cap_s=0.35,
              target_rms_db=-20.0):
    """Silence-trim one clip. Returns (samples, ok). Untrimmed clips
    teach 'rush the words, then pause long' (docs/LESSONS.md)."""
    import numpy as np
    y = to_int16(y)
    sil = frame_silence(y)
    speech = np.where(~sil)[0]
    if len(speech) == 0:
        return y, False
    start_f, end_f = speech[0], speech[-1] + 1
    keep, i = [], start_f
    cap_f = int(internal_cap_s * 100)
    while i < end_f:
        j = i
        while j < end_f and sil[j] == sil[i]:
            j += 1
        if sil[i] and j - i > cap_f:
            mid = i + (j - i) // 2
            keep.append((mid - cap_f // 2, mid - cap_f // 2 + cap_f))
        else:
            keep.append((i, j))
        i = j
    body = np.concatenate([y[a * FRAME:b * FRAME] for a, b in keep])
    out = np.concatenate([np.zeros(int(head_s * SR), np.int16), body,
                          np.zeros(int(tail_s * SR), np.int16)])
    bsil = frame_silence(body)
    n = len(body) // FRAME
    frames = body[:n * FRAME].reshape(n, FRAME).astype(np.float64) / 32768.0
    voiced = frames[~bsil[:n]]
    if len(voiced):
        rms = float(np.sqrt((voiced ** 2).mean() + 1e-12))
        gain = 10 ** ((target_rms_db - 20 * np.log10(rms)) / 20)
        peak = np.abs(out.astype(np.float64)).max() / 32768.0
        gain = min(gain, 10 ** (-1 / 20) / (peak + 1e-9))
        out = np.clip(out.astype(np.float64) * gain, -32768, 32767) \
            .astype(np.int16)
    return out, True


def read_train_list(path):
    rows = []
    for n, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            parts = line.split("|", 3)
            if len(parts) != 4:
                raise ValueError(
                    f"{path}:{n}: expected path|speaker|lang|text")
            rows.append(parts)
    return rows


def write_train_list(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join("|".join(r) for r in rows) + "\n",
                          encoding="utf-8")


def backup_create(src, dst):
    """Copy tree + SHA256SUMS.txt, then verify. Returns exit code."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise SystemExit(f"source not a directory: {src}")
    if dst.resolve() == src.resolve() \
            or dst.resolve().is_relative_to(src.resolve()):
        raise SystemExit(f"destination {dst} is inside source {src}; "
                         f"backing up into itself would recurse")
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"destination not empty: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            entries.append((sha256(target), str(rel)))
    (dst / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {rel}\n" for h, rel in entries), encoding="utf-8")
    print(f"backed up {len(entries)} files -> {dst}")
    return backup_verify(dst)


def backup_verify(directory):
    directory = Path(directory)
    sums = directory / "SHA256SUMS.txt"
    if not sums.exists():
        raise SystemExit(f"no SHA256SUMS.txt in {directory}")
    bad, total = [], 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        if "  " not in line:
            bad.append(line)
            continue
        expected, rel = line.split("  ", 1)
        p = directory / rel
        # a hand-edited SHA256SUMS must not point outside the backup
        if not p.resolve().is_relative_to(directory.resolve()) \
                or not p.is_file() or sha256(p) != expected:
            bad.append(rel)
    print(f"verify {directory}: {total - len(bad)}/{total} OK")
    for rel in bad:
        print("  MISMATCH", rel)
    return 1 if bad else 0
