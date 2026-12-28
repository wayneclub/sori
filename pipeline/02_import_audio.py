#!/usr/bin/env python3
"""Stage 02: import user-supplied recordings (video/audio files or URLs
the user provides) into training clips.

Real human speech carries breath, irregular pauses and emotion that
TTS-captured data cannot teach; mixing supplied recordings is the
main lever for naturalness. This stage never searches for voice
sources: input is exactly what the user hands over, and only voices
the user has the right to use.

Steps: extract audio (ffmpeg; yt-dlp for URLs) -> optional vocal
isolation hook (e.g. demucs, configured command) -> segment on
silence into 3-8 s clips -> transcribe hook (e.g. whisper) or emit
transcripts.todo.txt for manual fill -> train list. Clips with other
speakers or poor quality must be screened by ear before training.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import character_dir, is_valid_clip, load_config, write_train_list


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed: {cmd[0]} ...\n{r.stderr[-500:]}")
    return r


def fetch(source, work):
    """Return local media path; URLs via yt-dlp, files as-is."""
    if re.match(r"https?://", source):
        out = work / "source.%(ext)s"
        run(["yt-dlp", "-x", "--audio-format", "wav", "-o", str(out), source])
        got = sorted(work.glob("source.*"))
        if not got:
            raise SystemExit("yt-dlp produced no file")
        return got[0]
    p = Path(source).expanduser()
    if not p.is_file():
        raise SystemExit(f"input not found: {p}")
    return p


def silence_segments(wav, min_s=3.0, max_s=8.0):
    """Speech segments between silences (-40 dB, >=0.35 s), merged/split
    into [min_s, max_s] windows."""
    r = subprocess.run(["ffmpeg", "-i", str(wav), "-af",
                        "silencedetect=noise=-40dB:d=0.35", "-f", "null", "-"],
                       capture_output=True, text=True)
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    total = (int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60
             + float(dur_m.group(3))) if dur_m else 0
    cuts = [0.0]
    for m in re.finditer(r"silence_(?:start|end): ([\d.]+)", r.stderr):
        cuts.append(float(m.group(1)))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--input", required=True,
                    help="local media file or URL supplied by the user")
    ap.add_argument("--language", required=True, help="ko | zh | ...")
    ap.add_argument("--start-index", type=int, default=1001)
    ap.add_argument("--vocal-isolation-cmd",
                    help="optional command template with {input} {output}, "
                         "e.g. demucs wrapper; skip if clean single voice")
    ap.add_argument("--transcribe-cmd",
                    help="optional command template with {input} printing "
                         "transcript to stdout, e.g. whisper wrapper")
    args = ap.parse_args()
    load_config(args.character)  # validate character exists

    base = character_dir(args.character)
    work = base / "data" / "import-work"
    wav_dir = base / "data" / "wav"
    work.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    media = fetch(args.input, work)
    mono = work / "mono32k.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(media), "-ar", "32000",
         "-ac", "1", "-sample_fmt", "s16", str(mono)])
    if args.vocal_isolation_cmd:
        vocals = work / "vocals.wav"
        run(args.vocal_isolation_cmd.format(input=mono, output=vocals)
            .split())
        mono = vocals

    segs = silence_segments(mono)
    print(f"{len(segs)} candidate segments")
    rows, todo = [], []
    for i, (a, b) in enumerate(segs):
        idx = args.start_index + i
        out = wav_dir / f"clip_{idx:03d}.wav"
        run(["ffmpeg", "-y", "-v", "error", "-ss", str(a), "-to", str(b),
             "-i", str(mono), "-ar", "32000", "-ac", "1",
             "-sample_fmt", "s16", str(out)])
        if not is_valid_clip(out, min_dur=2.5):
            out.unlink(missing_ok=True)
            continue
        text = ""
        if args.transcribe_cmd:
            r = subprocess.run(
                args.transcribe_cmd.format(input=out).split(),
                capture_output=True, text=True)
            text = r.stdout.strip()
        if text:
            rows.append([str(out), args.character, args.language, text])
        else:
            todo.append(f"{out}|{args.character}|{args.language}|")
    if rows:
        write_train_list(base / "data" / "train-import.list", rows)
    if todo:
        (base / "data" / "transcripts.todo.txt").write_text(
            "\n".join(todo) + "\n", encoding="utf-8")
        print(f"{len(todo)} clips need transcripts: "
              "data/transcripts.todo.txt (fill exact text, screen by ear)")
    print(f"imported={len(rows)} pending_transcript={len(todo)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
