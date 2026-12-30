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
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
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
    parallel = parallel or cfg["capture"]["parallel"]
    rows = []
    for n, line in enumerate(
            Path(sentences_path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.startswith("#"):
            parts = line.split("|", 2)
            if len(parts) != 3 or not parts[2].strip():
                raise SoriError(
                    f"{sentences_path}:{n}: expected lang|tag|sentence, "
                    f"got {line!r}")
            rows.append(tuple(p.strip() for p in parts))
    layout.raw_wav.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, (lang, tag, text) in enumerate(rows):
        idx = start_index + i
        if only and idx != only:
            continue
        path = layout.raw_wav / f"clip_{idx:03d}.wav"
        if is_valid_clip(path):
            print(f"skip {idx} (valid)")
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
                else:
                    failed += 1
                    print(f"FAILED clip {futs[fut]}")
    except ApiStop as e:
        raise SoriError(f"API stop: {e}. Fix account/quota, then rerun "
                        f"to resume (valid clips are skipped).")
    train_rows = []
    for i, (lang, tag, text) in enumerate(rows):
        path = layout.raw_wav / f"clip_{start_index + i:03d}.wav"
        if is_valid_clip(path):
            train_rows.append([str(path), cfg["name"], lang, text])
    write_train_list(layout.raw_list, train_rows)
    print(f"generated={done} failed={failed} listed={len(train_rows)}")
    if failed:
        raise SoriError(f"{failed} clips failed; rerun to resume")
    return [layout.raw_list]


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SoriError(f"command failed: {cmd[0]} ...\n{r.stderr[-500:]}")
    return r


def silence_segments(wav, min_s=3.0, max_s=8.0):
    r = subprocess.run([find_tool("ffmpeg"), "-i", str(wav), "-af",
                        "silencedetect=noise=-40dB:d=0.35", "-f", "null", "-"],
                       capture_output=True, text=True)
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    total = (int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60
             + float(dur_m.group(3))) if dur_m else 0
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
            f"`pip install 'sori[{extra}]'` (or pass a custom command)")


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


def import_audio(cfg, layout, source, language, start_index=1001,
                 vocal_isolation_cmd=None, transcribe_cmd=None,
                 separate=False, transcribe=None, whisper_model="small"):
    """Import recordings the user supplies (file or URL). Never searches
    for voice sources; only voices the user has the right to use.

    separate=True: Demucs vocal isolation. transcribe='whisper':
    faster-whisper transcripts. Both need `pip install 'sori[import]'`;
    custom *_cmd templates remain as an escape hatch."""
    work = layout.import_work
    work.mkdir(parents=True, exist_ok=True)
    layout.raw_wav.mkdir(parents=True, exist_ok=True)
    if re.match(r"https?://", source):
        media = _download_url(source, work)
    else:
        media = Path(source).expanduser()
        if not media.is_file():
            raise SoriError(f"input not found: {media}")
    mono = work / "mono32k.wav"
    if not convert_wav32k(media, mono):
        raise SoriError(f"ffmpeg could not extract audio from {media}")
    if separate:
        mono = _separate_vocals(mono, work)
    elif vocal_isolation_cmd:
        vocals = work / "vocals.wav"
        _run(shlex.split(vocal_isolation_cmd.format(input=mono, output=vocals)))
        mono = vocals
    transcriber = (_WhisperTranscriber(whisper_model)
                   if transcribe == "whisper" else None)
    segs = silence_segments(mono)
    print(f"{len(segs)} candidate segments")
    rows, todo = [], []
    idx = start_index
    for a, b in segs:
        while (layout.raw_wav / f"clip_{idx:03d}.wav").exists():
            idx += 1  # never overwrite clips from an earlier import
        out = layout.raw_wav / f"clip_{idx:03d}.wav"
        idx += 1
        _run([find_tool("ffmpeg"), "-y", "-v", "error", "-ss", str(a), "-to", str(b),
              "-i", str(mono), "-ar", str(SR), "-ac", "1",
              "-sample_fmt", "s16", str(out)])
        if not is_valid_clip(out, min_dur=2.5):
            out.unlink(missing_ok=True)
            continue
        text = ""
        if transcriber is not None:
            text = transcriber(out, language)
        elif transcribe_cmd:
            r = subprocess.run(shlex.split(transcribe_cmd.format(input=out)),
                               capture_output=True, text=True)
            text = r.stdout.strip()
        if text:
            rows.append([str(out), cfg["name"], language, text])
        else:
            todo.append(f"{out}|{cfg['name']}|{language}|")
    if rows:
        existing = (read_train_list(layout.import_list)
                    if layout.import_list.is_file() else [])
        seen = {r[0] for r in existing}
        write_train_list(layout.import_list,
                         existing + [r for r in rows if r[0] not in seen])
    if todo:
        prior = (layout.transcripts_todo.read_text(encoding="utf-8")
                 if layout.transcripts_todo.is_file() else "")
        layout.transcripts_todo.write_text(
            prior + "\n".join(todo) + "\n", encoding="utf-8")
        print(f"{len(todo)} clips need transcripts: "
              f"{layout.transcripts_todo} (fill exact text, screen by ear)")
    print(f"imported={len(rows)} pending_transcript={len(todo)}")
    return [layout.import_list] if rows else []


def preprocess(cfg, layout, list_path=None):
    """Silence-trim derived dataset; originals untouched."""
    from scipy.io import wavfile
    pp = cfg["preprocess"]
    src = Path(list_path) if list_path else layout.raw_list
    if not src.is_file():
        raise SoriError(f"missing {src}; run capture/import first")
    rows = read_train_list(src)
    layout.trim_wav.mkdir(parents=True, exist_ok=True)
    layout.reports.mkdir(parents=True, exist_ok=True)
    before, after, dur_b, dur_a, by_lang, out_rows = [], [], 0, 0, {}, []
    seen_names = set()
    for path, spk, lang, text in rows:
        if Path(path).name in seen_names:
            raise SoriError(f"duplicate clip basename {Path(path).name} "
                            f"in {src}; trimmed output would overwrite")
        seen_names.add(Path(path).name)
        sr, y = wavfile.read(path)
        if sr != SR or y.ndim != 1:
            raise SoriError(f"{path}: expected 32 kHz mono, got sr={sr} "
                            f"shape={y.shape}")
        out, ok = trim_clip(y, pp["head_s"], pp["tail_s"],
                            pp["internal_cap_s"], pp["target_voiced_rms_db"])
        if not ok:
            raise SoriError(f"all-silent clip: {path}")
        name = Path(path).name
        wavfile.write(str(layout.trim_wav / name), SR, out)
        before.append(silence_ratio(y))
        after.append(silence_ratio(out))
        dur_b += len(y) / SR
        dur_a += len(out) / SR
        d = by_lang.setdefault(lang, {"n": 0, "before_s": 0, "after_s": 0})
        d["n"] += 1
        d["before_s"] += len(y) / SR
        d["after_s"] += len(out) / SR
        out_rows.append([str(layout.trim_wav / name), spk, lang, text])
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
