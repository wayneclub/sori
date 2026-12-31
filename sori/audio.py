"""Audio primitives: probe/verify, silence analysis, trim, train
lists, checksum backup. One home for what used to be scattered across
pipeline/common.py, 03_preprocess.py and tools/backup.py."""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path

from .errors import SoriError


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
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None  # ffprobe missing/hung: probe fails, callers hint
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
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", v.stderr)
    return sr, ch, dur, float(m.group(1)) if m else -999.0


def _wav_pcm_stats(path):
    """(sr, channels, duration, mean_volume_db) for a PCM WAV read
    directly, or None when it is not plain PCM (caller falls back to
    ffprobe/ffmpeg). Mean volume is RMS dBFS, matching ffmpeg
    volumedetect's mean_volume. This is the hot path: capture resume
    and import validate every clip, and two subprocesses per clip
    cost ~160 ms against ~1 ms here -- minutes on a 600-clip set."""
    import numpy as np
    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), \
                w.getsampwidth()
            if sr <= 0 or ch <= 0 or width not in (1, 2, 3, 4):
                return None
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError):
        return None
    frame_bytes = ch * width
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return sr, ch, 0.0, -999.0
    raw = raw[:n_frames * frame_bytes]
    if width == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
             - 128.0) / 128.0
    elif width == 2:
        y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        y = v.astype(np.float64) / float(1 << 23)
    else:
        y = np.frombuffer(raw, dtype="<i4").astype(np.float64) \
            / float(1 << 31)
    rms = float(np.sqrt((y ** 2).mean())) if len(y) else 0.0
    mean_db = 20 * math.log10(rms) if rms > 0 else -999.0
    return sr, ch, n_frames / sr, mean_db


def is_valid_clip(path, min_dur=0.5):
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 1000:
        return False
    stats = _wav_pcm_stats(p)
    if stats is None:
        stats = probe(p)
    return bool(stats) and stats[0] == SR and stats[1] == 1 \
        and stats[2] > min_dur and stats[3] > -50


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
    overflow int16, unsigned WAVs are offset binary at every width
    (uint32 centre is 2**31, not 0), int8 needs scaling up.
    Multi-channel input keeps the first channel. Everything
    downstream (silence analysis, trim, metrics) assumes int16."""
    import numpy as np
    y = np.asarray(y)
    if y.ndim > 1:
        y = y[:, 0]
    if y.dtype.kind == "f":
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        return (y.clip(-1, 1) * 32767).astype(np.int16)
    if y.dtype.kind == "u":
        if y.dtype.itemsize == 1:
            return ((y.astype(np.int32) - 128) * 256).astype(np.int16)
        centre = 1 << (8 * y.dtype.itemsize - 1)
        scale = 1 << (8 * y.dtype.itemsize - 17)
        return ((y.astype(np.float64) - centre) / scale) \
            .clip(-32768, 32767).astype(np.int16)
    if y.dtype.kind == "i":
        if y.dtype.itemsize == 1:
            return (y.astype(np.int32) * 256).astype(np.int16)
        if y.dtype.itemsize > 2:
            return (y.astype(np.float64)
                    / (1 << (8 * y.dtype.itemsize - 17))
                    ).clip(-32768, 32767).astype(np.int16)
    return y.astype(np.int16)


def frame_silence(y, thresh_db=-40.0, sr=SR):
    """Per-10ms-frame silence mask. Frame size follows the clip's own
    sample rate: assuming 32 kHz for a 16 kHz clip halves voiced time
    and doubles every rate metric.

    Compares mean-square against the threshold squared (no sqrt/log
    per frame) in float32 via einsum: ~11x faster than the float64
    RMS+log form, identical masks on synthetic checks."""
    import numpy as np
    if not sr or sr <= 0 or not math.isfinite(thresh_db):
        raise ValueError(f"bad sr/thresh_db: sr={sr!r} "
                         f"thresh_db={thresh_db!r}")
    frame = max(1, int(round(sr / 100)))  # 10 ms
    n = len(y) // frame
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = np.asarray(y[:n * frame]).reshape(n, frame) \
        .astype(np.float32)
    mean_sq = np.einsum("ij,ij->i", frames, frames) / frame
    thresh = (32768.0 * 10 ** (thresh_db / 20.0)) ** 2
    return mean_sq < thresh


def silence_ratio(y, sr=SR):
    sil = frame_silence(y, sr=sr)
    return float(sil.mean()) if len(sil) else 0.0


def silence_stats(y, sr=SR):
    """(silence_ratio, voiced_seconds) from one frame pass.

    score_clip used to run frame_silence three times per clip
    (ratio + voiced + articulation); callers needing several of
    these should compute them together here."""
    sil = frame_silence(y, sr=sr)
    if not len(sil):
        return 0.0, 0.0
    return float(sil.mean()), float((~sil).sum()) * 0.01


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
        if len(y) == 0:
            return None
        f0 = librosa.yin(y, fmin=80, fmax=500, sr=sr)
        rms = librosa.feature.rms(y=y, frame_length=2048,
                                  hop_length=512)[0]
    except Exception:
        return None  # unreadable clip: F0 unknown, not a crash
    n = min(len(f0), len(rms))
    if n == 0:
        return None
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
    for name, v in (("head_s", head_s), ("tail_s", tail_s),
                    ("internal_cap_s", internal_cap_s),
                    ("target_rms_db", target_rms_db)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) \
                or not math.isfinite(v) or (name != "target_rms_db"
                                            and v < 0):
            raise ValueError(f"trim_clip {name} must be a finite "
                             f"{'number' if name == 'target_rms_db' else 'non-negative number'}, got {v!r}")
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
    # Voiced RMS from the original frame mask over kept ranges: the
    # body is exactly those frames, so re-running frame_silence on it
    # (and a float64 copy) was pure waste.
    kept = np.zeros(len(sil), dtype=bool)
    for a, b in keep:
        kept[a:b] = True
    voiced_mask = kept & ~sil
    if voiced_mask.any():
        n = len(sil)
        frames = y[:n * FRAME].reshape(n, FRAME).astype(np.float32)
        voiced = frames[voiced_mask]
        rms = float(np.sqrt((voiced.astype(np.float64) ** 2).mean()
                            + 1e-12)) / 32768.0
        gain = 10 ** ((target_rms_db - 20 * math.log10(rms)) / 20)
        peak = float(np.abs(out.astype(np.float32)).max()) / 32768.0
        gain = min(gain, 10 ** (-1 / 20) / (peak + 1e-9))
        out = np.clip(out.astype(np.float32) * gain, -32768, 32767) \
            .astype(np.int16)
    return out, True


def read_train_list(path):
    rows = []
    # utf-8-sig: a BOM (Windows editor) would otherwise glue itself
    # to the first clip path and the clip would "not exist"
    for n, line in enumerate(
            Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            parts = line.split("|", 3)
            if len(parts) != 4 or not parts[0].strip() \
                    or not parts[1].strip() or not parts[2].strip() \
                    or not parts[3].strip():
                raise ValueError(
                    f"{path}:{n}: expected path|speaker|lang|text "
                    f"with every field non-empty")
            rows.append(parts)
    return rows


def write_train_list(path, rows):
    """Atomic write: a crash mid-write must not leave a truncated
    list that preprocess/train would happily consume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join("|".join(r) + "\n" for r in rows),
                   encoding="utf-8")
    tmp.replace(path)


def backup_create(src, dst):
    """Copy tree + SHA256SUMS.txt, then verify. Returns exit code."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise SoriError(f"backup source not a directory: {src}")
    if dst.resolve() == src.resolve() \
            or dst.resolve().is_relative_to(src.resolve()):
        raise SoriError(f"destination {dst} is inside source {src}; "
                        f"backing up into itself would recurse")
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise SoriError(f"destination not empty: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if rel.as_posix() == "SHA256SUMS.txt":
            continue  # regenerated below; listing it self-invalidates
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        # hash while copying: one read pass, not copy + re-read
        h = hashlib.sha256()
        with open(p, "rb") as fin, open(target, "wb") as fout:
            for chunk in iter(lambda: fin.read(1 << 20), b""):
                h.update(chunk)
                fout.write(chunk)
        shutil.copystat(p, target)
        entries.append((h.hexdigest(), rel.as_posix()))
    (dst / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {rel}\n" for h, rel in entries), encoding="utf-8")
    print(f"backed up {len(entries)} files -> {dst}")
    return backup_verify(dst)


def backup_verify(directory):
    directory = Path(directory)
    sums = directory / "SHA256SUMS.txt"
    if not sums.is_file():
        raise SoriError(f"no SHA256SUMS.txt in {directory}")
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
