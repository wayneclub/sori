"""Dataset stages: capture (Fish TTS), import (supplied recordings),
preprocess (silence-trim derived set). Each returns outputs for the
state machine; CLI records the transition."""
import concurrent.futures
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
from pathlib import Path

from .audio import (SR, convert_wav32k, find_tool, is_valid_clip,
                    read_train_list,
                    silence_ratio, trim_clip, write_train_list)
from .errors import SoriError

# Error parsing rule (learned the hard way): only a non-zero exit code
# plus an explicit HTTP status pattern counts as an API stop. Never
# substring-match bare digits -- a clip filename like clip_402.wav once
# caused a false "402 insufficient credit" stop.
HTTP_STOP = re.compile(r"(?:HTTP|status(?:_code)?)[\s:=]*?(401|402|403|429)\b",
                       re.IGNORECASE)


class ApiStop(Exception):
    pass


def parse_http_stop(returncode, output, scrub_paths):
    if returncode == 0:
        return None
    scrubbed = output
    for p in scrub_paths:
        scrubbed = scrubbed.replace(str(p), "")
    scrubbed = re.sub(r"clip_\d+", "clip_N", scrubbed)
    m = HTTP_STOP.search(scrubbed)
    return int(m.group(1)) if m else None


def _synthesize(helper, ref_id, lang, text, model, final_path, stop,
                speed=1.0):
    raw = str(final_path) + ".raw.wav"
    fish_lang = "ko" if lang == "ko" else "zh-TW"
    for _ in range(3):
        if stop.is_set():
            raise ApiStop("stopped")
        cmd = [sys.executable, helper, "tts", "--reference-id", ref_id,
               "--language", fish_lang, "--model", model, "--format", "wav",
               "--speed", str(speed), "--output", raw, "--text", text]
        if lang == "zh":
            cmd.append("--chinese-phonemes")
        # Helper stdout may contain the reference id: capture, discard.
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=300)
        except subprocess.TimeoutExpired:
            # one hung helper call must not traceback the whole batch
            # (it runs in a worker thread); fail this clip, resume later
            if os.path.isfile(raw):
                os.remove(raw)
            return False
        except OSError as e:
            raise ApiStop(f"helper failed to start: {e}")
        status = parse_http_stop(r.returncode,
                                 (r.stdout or "") + (r.stderr or ""),
                                 [raw, final_path])
        if status:
            stop.set()
            raise ApiStop(f"HTTP {status}")
        if r.returncode == 0 and os.path.isfile(raw) \
                and convert_wav32k(raw, final_path) \
                and is_valid_clip(final_path):
            os.remove(raw)
            return True
    if os.path.isfile(raw):
        os.remove(raw)  # do not leave .raw.wav litter in the dataset
    return False


def capture(cfg, layout, sentences_path, model=None, start_index=1,
            parallel=None, only=None):
    """Sentence file: lang|tag|sentence per line. Resume-friendly."""
    ref_id = os.environ.get("FISH_REFERENCE_ID", "")
    if not ref_id:
        raise SoriError("set FISH_REFERENCE_ID in the environment "
                        "(runtime only, never committed)")
    helper = os.environ.get("FISH_HELPER") or cfg["paths"].get("fish_helper")
    if not helper or not Path(helper).is_file():
        raise SoriError("set FISH_HELPER (or paths.fish_helper) to your "
                        "Fish Audio helper script")
    model = model or cfg["capture"]["model"]
    if not isinstance(model, str) or not model.strip():
        raise SoriError(f"capture model must be a non-empty string, "
                        f"got {model!r}")
    parallel = parallel if parallel is not None \
        else cfg["capture"]["parallel"]
    if not isinstance(parallel, int) or isinstance(parallel, bool) \
            or not (1 <= parallel <= 16):
        raise SoriError(f"parallel must be an integer in [1, 16], "
                        f"got {parallel!r}")
    for name, v in (("start_index", start_index), ("only", only)):
        if v is not None and (not isinstance(v, int)
                              or isinstance(v, bool) or v < 1):
            raise SoriError(f"{name} must be an integer >= 1, got {v!r}")
    if not Path(sentences_path).is_file():
        raise SoriError(f"sentence file not found: {sentences_path}")
    rows = []
    try:
        # utf-8-sig: a BOM (Windows editor) glued itself to the
        # first language code and capture rejected the whole file
        sentence_lines = Path(sentences_path).read_text(
            encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as e:
        raise SoriError(f"{sentences_path} is not UTF-8 text: {e}")
    for n, line in enumerate(sentence_lines, 1):
        if line.strip() and not line.startswith("#"):
            parts = line.split("|", 2)
            if len(parts) != 3 or not parts[2].strip():
                raise SoriError(
                    f"{sentences_path}:{n}: expected lang|tag|sentence, "
                    f"got {line!r}")
            lang = parts[0].strip()
            if lang not in cfg["languages"]:
                raise SoriError(
                    f"{sentences_path}:{n}: language {lang!r} not in "
                    f"config languages {cfg['languages']}")
            rows.append(tuple(p.strip() for p in parts))
    if not rows:
        raise SoriError(f"no sentences in {sentences_path} "
                        f"(expected lang|tag|sentence lines)")
    if only is not None and not (start_index <= only
                                 < start_index + len(rows)):
        raise SoriError(f"--only {only} is outside the sentence range "
                        f"{start_index}..{start_index + len(rows) - 1}")
    layout.raw_wav.mkdir(parents=True, exist_ok=True)
    jobs, valid = [], set()
    for i, (lang, tag, text) in enumerate(rows):
        idx = start_index + i
        if only and idx != only:
            continue
        path = layout.raw_wav / f"clip_{idx:03d}.wav"
        if is_valid_clip(path):
            print(f"skip {idx} (valid)")
            valid.add(idx)
            continue
        jobs.append((idx, lang, text, path))
    stop = threading.Event()
    done = failed = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(parallel) as ex:
            futs = {ex.submit(_synthesize, helper, ref_id, lang, text,
                              model, path, stop,
                              cfg["capture"].get("speed", 1.0)): idx
                    for idx, lang, text, path in jobs}
            for fut in concurrent.futures.as_completed(futs):
                if fut.result():
                    done += 1
                    valid.add(futs[fut])  # _synthesize already verified
                else:
                    failed += 1
                    print(f"FAILED clip {futs[fut]}")
    except ApiStop as e:
        raise SoriError(f"API stop: {e}. Fix account/quota, then rerun "
                        f"to resume (valid clips are skipped).")
    train_rows = []
    for i, (lang, tag, text) in enumerate(rows):
        idx = start_index + i
        path = layout.raw_wav / f"clip_{idx:03d}.wav"
        # clips checked/generated above are not re-probed (that was a
        # second full validation pass over the whole dataset); only
        # rows outside an --only run still need their first check
        if idx in valid or is_valid_clip(path):
            train_rows.append([str(path), cfg["name"], lang, text])
    if not train_rows:
        raise SoriError("capture produced no valid clips; check the "
                        "helper/model, then rerun to resume")
    write_train_list(layout.raw_list, train_rows)
    print(f"generated={done} failed={failed} listed={len(train_rows)}")
    if failed:
        raise SoriError(f"{failed} clips failed; rerun to resume")
    return [layout.raw_list]


def _format_cmd(template, **kw):
    """Expand a user command template; stray braces/quotes are a
    clean error, not a KeyError/shlex traceback."""
    if not isinstance(template, str) or not template.strip():
        raise SoriError(f"command template must be a non-empty "
                        f"string, got {template!r}")
    try:
        return shlex.split(template.format(**kw))
    except (KeyError, IndexError, ValueError) as e:
        raise SoriError(f"bad command template {template!r}: {e} "
                        f"(placeholders: "
                        f"{', '.join('{' + k + '}' for k in kw)})")


def _run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        raise SoriError(f"could not run {cmd[0]}: {e} "
                        f"(is it installed and on PATH?)")
    if r.returncode != 0:
        raise SoriError(f"command failed: {cmd[0]} ...\n{r.stderr[-500:]}")
    return r


def silence_segments(wav, min_s=3.0, max_s=8.0):
    import math
    if not all(isinstance(v, (int, float))
               and not isinstance(v, bool) and math.isfinite(v)
               for v in (min_s, max_s)) or not (0 < min_s <= max_s):
        raise SoriError(f"segment bounds must satisfy 0 < min <= max, "
                        f"got min={min_s} max={max_s}")
    try:
        r = subprocess.run([find_tool("ffmpeg"), "-i", str(wav), "-af",
                            "silencedetect=noise=-40dB:d=0.35",
                            "-f", "null", "-"],
                           capture_output=True, text=True)
    except OSError as e:
        raise SoriError(f"could not run ffmpeg: {e} "
                        f"(install ffmpeg and put it on PATH)")
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    total = (int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60
             + float(dur_m.group(3))) if dur_m else 0
    if total <= 0:
        raise SoriError(f"ffmpeg could not read audio from {wav}")
    cuts = [0.0] + [float(m.group(1)) for m in
                    re.finditer(r"silence_(?:start|end): ([\d.]+)", r.stderr)]
    cuts.append(total)
    segs, cur = [], None
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 0.3:
            continue
        if cur is None:
            cur = [a, b]
        elif b - cur[0] <= max_s:
            cur[1] = b
        else:
            segs.append(tuple(cur))
            cur = [a, b]
        while cur and cur[1] - cur[0] > max_s:
            segs.append((cur[0], cur[0] + max_s))
            cur[0] += max_s
    if cur and cur[1] - cur[0] >= min_s:
        segs.append(tuple(cur))
    return [(a, b) for a, b in segs if b - a >= min_s]


def _require_extra(module, extra="import"):
    import importlib.util
    if importlib.util.find_spec(module) is None:
        raise SoriError(
            f"optional dependency {module} missing; install with "
            f"the sori[{extra}] extra (from a checkout: "
            f"`pip install '.[{extra}]'`) or pass a custom command")


def _download_url(source, work):
    _require_extra("yt_dlp")
    _run([sys.executable, "-m", "yt_dlp", "-x", "--audio-format", "wav",
          "-o", str(work / "source.%(ext)s"), source])
    got = sorted(work.glob("source.*"))
    if not got:
        raise SoriError("yt-dlp produced no file")
    return got[0]


def _separate_vocals(mono, work):
    """Demucs vocal isolation (optional extra). Returns vocals wav."""
    _require_extra("demucs")
    out_dir = work / "demucs"
    _run([sys.executable, "-m", "demucs", "--two-stems=vocals",
          "-o", str(out_dir), str(mono)])
    got = sorted(out_dir.rglob("vocals.wav"))
    if not got:
        raise SoriError("demucs produced no vocals.wav")
    vocals = work / "vocals.wav"
    if not convert_wav32k(got[0], vocals):
        raise SoriError("ffmpeg could not convert separated vocals")
    return vocals


class _WhisperTranscriber:
    """faster-whisper transcription (optional extra), model loaded once."""

    def __init__(self, model="small"):
        _require_extra("faster_whisper")
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model, device="auto",
                                  compute_type="auto")

    def __call__(self, wav, language):
        lang = {"zh": "zh", "ko": "ko"}.get(language)
        segments, _ = self.model.transcribe(str(wav), language=lang)
        return "".join(s.text for s in segments).strip()


# ------------------------------------------------- subtitles (SRT/VTT)
# Subtitle-assisted segmentation: when the recording ships with
# subtitles, cue timing + text beat silence guessing -- segments land
# on sentence boundaries and arrive already transcribed. Cues are
# merged into training-length clips (default 3-8 s); screen by ear
# anyway, subtitle timing/text is not always exact.
_CUE_TIME = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})")


def _cue_seconds(h, m, s, ms, where):
    m, s = int(m), int(s)
    if m >= 60 or s >= 60:
        raise SoriError(f"{where}: invalid cue time {h or 0}:{m}:{s}")
    return int(h or 0) * 3600 + m * 60 + s + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(path):
    """Parse an .srt/.vtt file into [{start, end, text}] sorted by start.

    Tolerates BOM/UTF-16, VTT headers/NOTE/STYLE blocks, cue numbers
    and identifiers, inline tags (<i>, {\\an8}) and cue settings after
    the end time. Malformed timing raises SoriError with the line."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise SoriError(f"subtitle file not found: {p}")
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") \
            else raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise SoriError(f"{p}: not UTF-8/UTF-16 text ({e}); "
                        f"convert the subtitles first")
    import html as _html
    cues, block, block_start = [], [], 1

    def flush():
        if not block:
            return
        head = block[0].strip()
        if head.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            return
        timing_at = next((i for i, ln in enumerate(block)
                          if "-->" in ln), None)
        if timing_at is None:
            raise SoriError(f"{p}:{block_start}: subtitle block has no "
                            f"'start --> end' timing line: {head!r}")
        m = _CUE_TIME.search(block[timing_at])
        if not m:
            raise SoriError(f"{p}:{block_start + timing_at}: cannot "
                            f"parse cue timing {block[timing_at]!r}")
        where = f"{p}:{block_start + timing_at}"
        start = _cue_seconds(*m.groups()[:4], where)
        end = _cue_seconds(*m.groups()[4:], where)
        if end <= start:
            raise SoriError(f"{where}: cue ends ({end:.3f}s) at or "
                            f"before it starts ({start:.3f}s)")
        body = " ".join(block[timing_at + 1:])
        body = re.sub(r"<[^>]+>|\{[^}]*\}", "", body)
        body = re.sub(r"\s+", " ", _html.unescape(body)).strip()
        if body:
            cues.append({"start": start, "end": end, "text": body})

    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            if not block:
                block_start = n
            block.append(line)
        else:
            flush()
            block = []
    flush()
    if not cues:
        raise SoriError(f"no subtitle cues with text in {p}")
    return sorted(cues, key=lambda c: (c["start"], c["end"]))


def _split_long_cue(cue, max_s):
    """Split a cue longer than max_s into near-equal time chunks, text
    split proportionally at word boundaries where possible. Timing of
    the split words is approximate; screen these clips by ear."""
    dur = cue["end"] - cue["start"]
    n = int(-(-dur // max_s))  # ceil
    words = cue["text"].split()
    out = []
    for i in range(n):
        a = cue["start"] + dur * i / n
        b = cue["start"] + dur * (i + 1) / n
        if len(words) >= n:
            lo = round(len(words) * i / n)
            hi = round(len(words) * (i + 1) / n)
            chunk = " ".join(words[lo:hi])
        else:  # no spaces (e.g. zh/ko without spacing): split by chars
            t = cue["text"]
            chunk = t[round(len(t) * i / n):round(len(t) * (i + 1) / n)]
        if chunk.strip():
            out.append({"start": a, "end": b, "text": chunk.strip()})
    return out


def subtitle_segments(cues, min_s=3.0, max_s=8.0, max_gap_s=1.5,
                      duration=None):
    """Merge cues into (start, end, text) training segments.

    Adjacent cues merge while the span stays <= max_s and the gap
    between them <= max_gap_s; a segment is emitted once it reaches
    min_s and the next cue no longer fits. A short tail merges into
    the previous segment when it fits, else is dropped. Cues past
    `duration` (media length) are clipped/dropped."""
    import math
    if not all(isinstance(v, (int, float))
               and not isinstance(v, bool) and math.isfinite(v)
               for v in (min_s, max_s)) or not (0 < min_s <= max_s):
        raise SoriError(f"segment bounds must satisfy 0 < min <= max, "
                        f"got min={min_s} max={max_s}")
    if duration is not None and (not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isfinite(duration) or duration < 0):
        raise SoriError(f"duration must be a finite number >= 0, "
                        f"got {duration!r}")
    if not isinstance(max_gap_s, (int, float)) \
            or isinstance(max_gap_s, bool) \
            or not math.isfinite(max_gap_s) or max_gap_s < 0:
        raise SoriError(f"max_gap_s must be a finite number >= 0, "
                        f"got {max_gap_s!r}")
    pieces = []
    for cue in cues:
        if not isinstance(cue, dict) \
                or not all(isinstance(cue.get(k), (int, float))
                           and not isinstance(cue.get(k), bool)
                           and math.isfinite(cue[k])
                           for k in ("start", "end")) \
                or not isinstance(cue.get("text"), str) \
                or cue["end"] <= cue["start"]:
            raise SoriError(f"malformed subtitle cue: {cue!r}")
        start, end = cue["start"], cue["end"]
        if duration is not None:
            if start >= duration:
                continue
            end = min(end, duration)
        if end - start > max_s:
            pieces.extend(_split_long_cue(
                {"start": start, "end": end, "text": cue["text"]}, max_s))
        else:
            pieces.append({"start": start, "end": end,
                           "text": cue["text"]})
    segs, cur = [], None
    for cue in pieces:
        if cur is None:
            cur = dict(cue)
            continue
        gap = cue["start"] - cur["end"]
        span = max(cur["end"], cue["end"]) - cur["start"]
        if gap <= max_gap_s and span <= max_s:
            cur["end"] = max(cur["end"], cue["end"])
            cur["text"] = f"{cur['text']} {cue['text']}".strip()
        else:
            segs.append(cur)
            cur = dict(cue)
    if cur is not None:
        segs.append(cur)
    out = []
    for seg in segs:
        if seg["end"] - seg["start"] >= min_s:
            out.append(seg)
        elif out and seg["start"] - out[-1]["end"] <= max_gap_s \
                and seg["end"] - out[-1]["start"] <= max_s:
            out[-1]["end"] = seg["end"]
            out[-1]["text"] = f"{out[-1]['text']} {seg['text']}".strip()
        # else: too short to teach from; dropped
    return [(round(s["start"], 3), round(s["end"], 3), s["text"])
            for s in out]


# ------------------------------------------- speaker clustering (diarize)
# Lightweight diarization with no extra dependency: a log-mel spectral
# embedding per clip + agglomerative cosine clustering. Enough to
# separate clearly different voices in a supplied recording and keep
# one speaker; it is NOT a substitute for listening -- similar voices,
# music and overlap still need screening by ear (docs/CAPTURE.md).
_MEL_BANKS = {}


def _mel_bank(sr, frame):
    """26-band mel filterbank 80 Hz..min(8 kHz, Nyquist), cached per
    (sr, frame): rebuilding it per clip was pure waste in diarize."""
    import numpy as np
    key = (sr, frame)
    bank = _MEL_BANKS.get(key)
    if bank is None:
        freqs = np.fft.rfftfreq(2 * frame, 1 / sr)
        lo, hi = 80.0, min(8000.0, sr / 2)
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        inv = lambda m: 700 * (10 ** (m / 2595) - 1)
        points = inv(np.linspace(mel(lo), mel(hi), 28))
        bank = np.zeros((26, len(freqs)), dtype=np.float32)
        for i in range(26):
            a, b, c = points[i], points[i + 1], points[i + 2]
            bank[i] = np.clip(
                np.minimum((freqs - a) / max(b - a, 1e-9),
                           (c - freqs) / max(c - b, 1e-9)), 0, None)
        _MEL_BANKS[key] = bank
    return bank


def speaker_embedding(path):
    """Mean+std log-mel spectrum of the voiced frames of one clip."""
    import numpy as np
    from scipy.io import wavfile
    from .audio import to_int16
    try:
        sr, y = wavfile.read(str(path))
    except Exception as e:
        raise SoriError(f"could not read clip {path}: {e}")
    if not sr or sr <= 0:
        raise SoriError(f"clip {path} has invalid sample rate {sr!r}")
    y = to_int16(y).astype(np.float32) / 32768.0
    frame = max(256, sr // 40)          # 25 ms
    hop = max(128, sr // 100)           # 10 ms
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    # strided view instead of stacking a copy of every frame
    n = 1 + (len(y) - frame) // hop
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n, frame),
        strides=(y.strides[0] * hop, y.strides[0]))
    frames = frames * np.hanning(frame).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, n=2 * frame, axis=1)) ** 2
    logmel = np.log(power @ _mel_bank(sr, frame).T + 1e-10)
    energy = 10 * np.log10(power.mean(axis=1) + 1e-12)
    voiced = logmel[energy > energy.max() - 40]
    if len(voiced) == 0:
        voiced = logmel
    emb = np.concatenate([voiced.mean(axis=0), voiced.std(axis=0)])
    norm = np.linalg.norm(emb)
    return emb / norm if norm else emb


def cluster_speakers(embeddings, n_speakers=0, threshold=0.80):
    """Agglomerative average-linkage cosine clustering.

    n_speakers > 0: merge until that many clusters remain.
    n_speakers = 0: merge while the best pair similarity >= threshold.
    Returns one integer label per embedding (first-appearance order)."""
    import math

    import numpy as np
    if not isinstance(threshold, (int, float)) \
            or isinstance(threshold, bool) \
            or not math.isfinite(threshold) \
            or not (-1.0 <= threshold <= 1.0):
        raise SoriError(f"diarize threshold must be in [-1, 1], "
                        f"got {threshold!r}")
    if not isinstance(n_speakers, int) or isinstance(n_speakers, bool) \
            or n_speakers < 0:
        raise SoriError(f"speakers must be an integer >= 0, "
                        f"got {n_speakers!r}")
    embs = [np.asarray(e, dtype=np.float64) for e in embeddings]
    if not embs:
        return []
    if any(e.ndim != 1 or e.shape != embs[0].shape
           or not np.isfinite(e).all() for e in embs):
        raise SoriError("speaker embeddings must be finite vectors "
                        "of one shared dimension")
    # Pairwise cosine once, then Lance-Williams average-linkage
    # updates: sim(A+B, C) is the size-weighted mean of sim(A, C) and
    # sim(B, C), so no pair similarity is ever recomputed. The old
    # sim() redid every dot product and norm for every cluster pair
    # on every merge (O(n^3) Python-level work).
    mat = np.stack(embs)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / (norms + 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    clusters = [[i] for i in range(len(embs))]
    while len(clusters) > 1:
        if n_speakers and len(clusters) <= n_speakers:
            break
        flat = int(np.argmax(sim))
        i, j = divmod(flat, sim.shape[1])
        if i > j:
            i, j = j, i
        best = float(sim[i, j])
        if not n_speakers and best < threshold:
            break
        ni, nj = len(clusters[i]), len(clusters[j])
        merged = (ni * sim[i] + nj * sim[j]) / (ni + nj)
        sim[i] = merged
        sim[:, i] = merged
        sim[i, i] = -np.inf
        sim = np.delete(np.delete(sim, j, axis=0), j, axis=1)
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    labels = [0] * len(embs)
    order = sorted(range(len(clusters)),
                   key=lambda c: min(clusters[c]))
    for label, c in enumerate(order):
        for i in clusters[c]:
            labels[i] = label
    return labels


def diarize_clips(paths, durations, n_speakers=0, threshold=0.80,
                  keep="largest"):
    """Cluster clips by speaker; return (kept_indices, report).

    Clusters are ranked by total duration (speaker 0 = most speech).
    keep='largest' keeps speaker 0; keep=<int> keeps that rank.
    Report: [{speaker, clips, duration_s, kept}] in rank order.
    Also returns the speaker rank of every clip."""
    if len(paths) != len(durations):
        raise SoriError(f"diarize: {len(paths)} clips but "
                        f"{len(durations)} durations")
    if not paths:
        raise SoriError("diarize: no clips to cluster")
    if isinstance(n_speakers, int) and n_speakers > len(paths):
        # asking for more speakers than clips made every clip its
        # own speaker and kept exactly one clip
        raise SoriError(f"speakers {n_speakers} exceeds clip count "
                        f"{len(paths)}")
    labels = cluster_speakers([speaker_embedding(p) for p in paths],
                              n_speakers=n_speakers, threshold=threshold)
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    ranked = sorted(groups.values(),
                    key=lambda idxs: -sum(durations[i] for i in idxs))
    if keep == "largest":
        keep_rank = 0
    else:
        try:
            keep_rank = int(keep)
        except (TypeError, ValueError):
            raise SoriError(f"keep_speaker must be 'largest' or a "
                            f"speaker rank, got {keep!r}")
        if not (0 <= keep_rank < len(ranked)):
            raise SoriError(f"keep_speaker {keep_rank} out of range: "
                            f"found {len(ranked)} speaker(s) "
                            f"(ranks 0..{len(ranked) - 1})")
    report = [{"speaker": rank, "clips": len(idxs),
               "duration_s": round(sum(durations[i] for i in idxs), 1),
               "kept": rank == keep_rank}
              for rank, idxs in enumerate(ranked)]
    ranks = [0] * len(paths)
    for rank, idxs in enumerate(ranked):
        for i in idxs:
            ranks[i] = rank
    return (set(ranked[keep_rank]) if ranked else set()), report, ranks


def import_audio(cfg, layout, source, language, start_index=1001,
                 vocal_isolation_cmd=None, transcribe_cmd=None,
                 separate=False, transcribe=None, whisper_model="small",
                 subtitles=None, diarize=False, speakers=0,
                 keep_speaker="largest", diarize_threshold=0.80,
                 segment_min_s=3.0, segment_max_s=8.0):
    """Import recordings the user supplies (file or URL). Never searches
    for voice sources; only voices the user has the right to use.

    separate=True: Demucs vocal isolation. transcribe='whisper':
    faster-whisper transcripts. Both need the import extra (from a checkout:
    `pip install '.[import]'`);
    custom *_cmd templates remain as an escape hatch.
    subtitles=<.srt/.vtt>: subtitle-assisted segmentation -- cues merge
    into segment_min_s..segment_max_s clips with the cue text as the
    transcript (transcription options are then ignored).
    diarize=True: cluster clips by speaker (log-mel embedding, no
    extra dependency) and keep one speaker -- keep_speaker='largest'
    (most speech) or a rank; speakers=0 auto-detects by
    diarize_threshold. Rejected clips move to import-work/rejected/
    for inspection, never silently deleted."""
    if not language or not isinstance(language, str):
        raise SoriError("language is required")
    if language not in cfg["languages"]:
        raise SoriError(
            f"language {language!r} not in config languages "
            f"{cfg['languages']} (add it to character.yaml first; "
            f"a typo here would poison the train list)")
    if not isinstance(start_index, int) \
            or isinstance(start_index, bool) or start_index < 1:
        raise SoriError(f"start_index must be an integer >= 1, "
                        f"got {start_index!r}")
    if separate and vocal_isolation_cmd:
        raise SoriError("choose --separate or --vocal-isolation-cmd, "
                        "not both")
    if transcribe and transcribe_cmd:
        raise SoriError("choose --transcribe or --transcribe-cmd, "
                        "not both")
    if transcribe not in (None, "whisper"):
        raise SoriError(f"transcribe must be 'whisper', "
                        f"got {transcribe!r}")
    if not isinstance(speakers, int) or isinstance(speakers, bool) \
            or speakers < 0:
        raise SoriError(f"speakers must be an integer >= 0, "
                        f"got {speakers!r}")
    if keep_speaker != "largest" and not (
            (isinstance(keep_speaker, int)
             and not isinstance(keep_speaker, bool)
             and keep_speaker >= 0)
            or (isinstance(keep_speaker, str)
                and keep_speaker.isdigit())):
        # int(True)==1 and int(1.5)==1 used to silently keep rank 1
        raise SoriError(f"keep_speaker must be 'largest' or a "
                        f"speaker rank >= 0, got {keep_speaker!r}")
    if transcribe == "whisper" and (not isinstance(whisper_model, str)
                                    or not whisper_model.strip()):
        raise SoriError(f"whisper_model must be a non-empty string, "
                        f"got {whisper_model!r}")
    import math
    if not isinstance(diarize_threshold, (int, float)) \
            or isinstance(diarize_threshold, bool) \
            or not math.isfinite(diarize_threshold) \
            or not (-1.0 <= diarize_threshold <= 1.0):
        raise SoriError(f"diarize_threshold must be in [-1, 1], "
                        f"got {diarize_threshold!r}")
    if not all(isinstance(v, (int, float))
               and not isinstance(v, bool) and math.isfinite(v)
               for v in (segment_min_s, segment_max_s)) \
            or not (0 < segment_min_s <= segment_max_s):
        raise SoriError(f"segment bounds must satisfy 0 < min <= max, "
                        f"got min={segment_min_s} max={segment_max_s}")
    if not isinstance(source, str) or not source:
        raise SoriError(f"input source is required, got {source!r}")
    cues = parse_subtitles(subtitles) if subtitles else None
    if cues and (transcribe or transcribe_cmd):
        print("note: subtitles supply transcripts; transcription "
              "options ignored")
    # Read the files we will append to BEFORE creating clips: a
    # corrupt import list / transcripts.todo used to surface only
    # after the clips were cut, leaving orphans no list referenced
    # (and reruns skipped their indices forever).
    try:
        existing_rows = (read_train_list(layout.import_list)
                         if layout.import_list.is_file() else [])
    except ValueError as e:
        raise SoriError(str(e))
    try:
        prior_todo = (layout.transcripts_todo.read_text(
            encoding="utf-8-sig").splitlines()
            if layout.transcripts_todo.is_file() else [])
    except UnicodeDecodeError as e:
        raise SoriError(f"{layout.transcripts_todo} is not UTF-8 "
                        f"text: {e}")
    work = layout.import_work
    work.mkdir(parents=True, exist_ok=True)
    layout.raw_wav.mkdir(parents=True, exist_ok=True)
    if re.match(r"https?://", source, re.IGNORECASE):
        media = _download_url(source, work)
    else:
        media = Path(source).expanduser()
        if not media.is_file():
            raise SoriError(f"input not found: {media}")
    mono = work / "mono32k.wav"
    if not convert_wav32k(media, mono):
        raise SoriError(f"ffmpeg could not extract audio from {media} "
                        f"(is ffmpeg installed and on PATH?)")
    if separate:
        mono = _separate_vocals(mono, work)
    elif vocal_isolation_cmd:
        vocals = work / "vocals.wav"
        _run(_format_cmd(vocal_isolation_cmd, input=mono,
                         output=vocals))
        if not vocals.is_file():
            raise SoriError("vocal isolation command produced no "
                            f"{vocals}")
        mono = vocals
    if cues:
        from .audio import probe
        probed = probe(mono)
        duration = probed[2] if probed else None
        segs = subtitle_segments(cues, min_s=segment_min_s,
                                 max_s=segment_max_s, duration=duration)
        if not segs:
            raise SoriError(
                "no subtitle segments in range: cues may not match "
                "this recording's timing, or all merged segments are "
                f"shorter than {segment_min_s}s (try --segment-min-s)")
    else:
        segs = [(a, b, "") for a, b in silence_segments(
            mono, min_s=segment_min_s, max_s=segment_max_s)]
        if not segs:
            raise SoriError(
                f"no speech segments of {segment_min_s}-"
                f"{segment_max_s}s found in {source}; check the "
                f"recording (silence/music?) or widen the bounds")
    print(f"{len(segs)} candidate segments"
          + (" (subtitle-assisted)" if cues else ""))
    transcriber = (_WhisperTranscriber(whisper_model)
                   if transcribe == "whisper" and not cues else None)
    created = []  # clips cut by this run, for rollback
    try:
        entries = []  # {out, text, duration}
        idx = start_index
        for a, b, cue_text in segs:
            while (layout.raw_wav / f"clip_{idx:03d}.wav").exists():
                idx += 1  # never overwrite clips from an earlier import
            out = layout.raw_wav / f"clip_{idx:03d}.wav"
            created.append(out)
            idx += 1
            _run([find_tool("ffmpeg"), "-y", "-v", "error", "-ss", str(a),
                  "-to", str(b), "-i", str(mono), "-ar", str(SR), "-ac", "1",
                  "-sample_fmt", "s16", str(out)])
            if not is_valid_clip(out, min_dur=min(2.5, segment_min_s - 0.5)
                                 if segment_min_s > 1 else 0.5):
                out.unlink(missing_ok=True)
                continue
            text = cue_text
            if not text and transcriber is not None:
                text = transcriber(out, language)
            elif not text and transcribe_cmd:
                try:
                    r = subprocess.run(
                        _format_cmd(transcribe_cmd, input=out),
                        capture_output=True, text=True)
                except OSError as e:
                    raise SoriError(f"transcribe command failed to start: {e}")
                if r.returncode != 0:
                    raise SoriError(
                        f"transcribe command failed ({r.returncode}): "
                        f"{r.stderr[-500:]}")
                text = r.stdout.strip()
            # a transcript with newlines (multi-line transcribe-cmd /
            # whisper output) would corrupt the pipe-delimited list:
            # the second line parses as a bogus row and preprocess dies
            text = re.sub(r"\s+", " ", text or "").strip()
            entries.append({"out": out, "text": text, "duration": b - a})
        if not entries:
            raise SoriError("import produced no valid clips (all segments "
                            "silent/too short?); nothing was listed")
        if diarize and len(entries) > 1:
            kept, report, ranks = diarize_clips(
                [e["out"] for e in entries],
                [e["duration"] for e in entries],
                n_speakers=speakers, threshold=diarize_threshold,
                keep=keep_speaker)
            for r in report:
                print(f"speaker {r['speaker']}: {r['clips']} clips "
                      f"{r['duration_s']}s"
                      + (" (kept)" if r["kept"] else " (rejected)"))
            if len(report) > 1:
                rejected = work / "rejected"
                rejected.mkdir(parents=True, exist_ok=True)
                for i, e in enumerate(entries):
                    if i not in kept:
                        dest = rejected / (f"speaker{ranks[i]}-"
                                           f"{e['out'].name}")
                        n = 1
                        while dest.exists():
                            dest = rejected / (f"speaker{ranks[i]}-"
                                               f"{e['out'].stem}-{n}.wav")
                            n += 1
                        e["out"].replace(dest)
                entries = [e for i, e in enumerate(entries) if i in kept]
                print(f"diarize: kept {len(entries)} clips from one "
                      f"speaker; rejected clips in {rejected} "
                      f"(screen kept clips by ear anyway)")
        elif diarize:
            print("diarize: single clip, nothing to cluster")
    except Exception:
        # roll back this run's clips: orphans no list references
        # would block their indices on every rerun
        for clip in created:
            clip.unlink(missing_ok=True)
        raise
    rows, todo = [], []
    for e in entries:
        if e["text"]:
            rows.append([str(e["out"]), cfg["name"], language,
                         e["text"]])
        else:
            todo.append(f"{e['out']}|{cfg['name']}|{language}|")
    if rows:
        seen = {r[0] for r in existing_rows}
        write_train_list(
            layout.import_list,
            existing_rows + [r for r in rows if r[0] not in seen])
    if todo:
        merged = prior_todo + [t for t in todo if t not in prior_todo]
        layout.transcripts_todo.write_text("\n".join(merged) + "\n",
                                           encoding="utf-8")
        print(f"{len(todo)} clips need transcripts: "
              f"{layout.transcripts_todo} (fill exact text, screen by ear)")
    print(f"imported={len(rows)} pending_transcript={len(todo)}")
    return [layout.import_list] if rows else []


def preprocess(cfg, layout, list_path=None):
    """Silence-trim derived dataset; originals untouched.

    Default input merges the capture list and the import list (either
    may be absent, deduped by clip path) so capture-only, import-only
    and mixed datasets all flow into preprocess without manual list
    surgery. --list overrides with one explicit list."""
    from scipy.io import wavfile
    from .audio import to_int16
    pp = cfg["preprocess"]

    def read_list(p):
        try:
            return read_train_list(p)
        except ValueError as e:
            raise SoriError(str(e))
    if list_path:
        src = Path(list_path)
        if not src.is_file():
            raise SoriError(f"missing {src}")
        rows = read_list(src)
        src_label = str(src)
    else:
        rows, seen_paths = [], set()
        for candidate in (layout.raw_list, layout.import_list):
            if candidate.is_file():
                for row in read_list(candidate):
                    if row[0] not in seen_paths:
                        seen_paths.add(row[0])
                        rows.append(row)
        if not rows:
            raise SoriError(
                f"no dataset list at {layout.raw_list} or "
                f"{layout.import_list}; run capture/import first "
                f"(imported clips without transcripts must be filled "
                f"in {layout.transcripts_todo} and merged first)")
        src_label = "capture+import lists"
    if not rows:
        raise SoriError(f"empty train list: {src_label}")
    layout.trim_wav.mkdir(parents=True, exist_ok=True)
    layout.reports.mkdir(parents=True, exist_ok=True)
    # Stage trimmed clips beside the real set and move them in only
    # after every clip succeeds: a failure halfway used to leave the
    # old train.list pointing at a half-overwritten clip set.
    import shutil
    import tempfile
    staging = Path(tempfile.mkdtemp(prefix=".trim-staging-",
                                     dir=layout.trim_wav.parent))
    try:
        return _preprocess_staged(cfg, layout, rows, src_label, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _preprocess_staged(cfg, layout, rows, src_label, staging):
    from scipy.io import wavfile
    from .audio import to_int16
    pp = cfg["preprocess"]
    before, after, dur_b, dur_a, by_lang, out_rows = [], [], 0, 0, {}, []
    seen_names = set()
    for path, spk, lang, text in rows:
        if Path(path).name in seen_names:
            raise SoriError(f"duplicate clip basename {Path(path).name} "
                            f"in {src_label}; trimmed output would "
                            f"overwrite")
        seen_names.add(Path(path).name)
        if not Path(path).is_file():
            raise SoriError(f"clip in train list not found: {path}")
        try:
            sr, y = wavfile.read(path)
        except Exception as e:
            raise SoriError(f"could not read clip {path}: {e}")
        if sr != SR:
            raise SoriError(f"{path}: expected 32 kHz, got sr={sr} "
                            f"(re-import/convert first)")
        y = to_int16(y)  # float/int32/stereo clips normalize, not crash
        out, ok = trim_clip(y, pp["head_s"], pp["tail_s"],
                            pp["internal_cap_s"],
                            pp["target_voiced_rms_db"])
        if not ok:
            raise SoriError(f"all-silent clip: {path}")
        name = Path(path).name
        wavfile.write(str(staging / name), SR, out)
        before.append(silence_ratio(y))
        after.append(silence_ratio(out))
        dur_b += len(y) / SR
        dur_a += len(out) / SR
        d = by_lang.setdefault(lang, {"n": 0, "before_s": 0, "after_s": 0})
        d["n"] += 1
        d["before_s"] += len(y) / SR
        d["after_s"] += len(out) / SR
        out_rows.append([str(layout.trim_wav / name), spk, lang, text])
    for staged in staging.iterdir():
        staged.replace(layout.trim_wav / staged.name)
    write_train_list(layout.trim_list, out_rows)
    summary = {
        "clips": len(rows),
        "silence_ratio_median_before": round(statistics.median(before), 4),
        "silence_ratio_median_after": round(statistics.median(after), 4),
        "duration_before_s": round(dur_b, 2),
        "duration_after_s": round(dur_a, 2),
        "by_lang": {k: {"n": v["n"], "before_s": round(v["before_s"], 1),
                        "after_s": round(v["after_s"], 1)}
                    for k, v in by_lang.items()},
        "params": pp,
    }
    layout.trim_stats.write_text(json.dumps(summary, indent=2),
                                 encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return [layout.trim_list, layout.trim_stats]
