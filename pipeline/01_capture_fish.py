#!/usr/bin/env python3
"""Stage 01: capture a TTS dataset from a sentence list via Fish Audio.

Sentence file format, one per line:  lang|tag|sentence
  lang: ko | zh   tag: free-form mood label (calm, question, ...)
Resume-friendly: valid existing clips are skipped. Stops immediately
on HTTP 401/402/403/429.

Error parsing rule (learned the hard way): only a non-zero exit code
plus an explicit HTTP status pattern counts as an API stop. Never
substring-match bare digits in combined output -- a clip filename like
clip_402.wav once caused a false "402 insufficient credit" stop.

Credentials: FISH_REFERENCE_ID from environment; the API key stays in
your connector/credential store. Helper stdout may contain the
reference id, so it is captured and discarded, never printed/logged.
"""
import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import character_dir, is_valid_clip, load_config, write_train_list

STOP = threading.Event()
HTTP_STOP = re.compile(r"(?:HTTP|status(?:_code)?)[\s:=]*?(401|402|403|429)\b",
                       re.IGNORECASE)


class ApiStop(Exception):
    pass


def parse_http_stop(returncode, output, scrub_paths):
    """Return stop status int or None. Scrub paths/filenames first."""
    if returncode == 0:
        return None
    scrubbed = output
    for p in scrub_paths:
        scrubbed = scrubbed.replace(str(p), "")
    scrubbed = re.sub(r"clip_\d+", "clip_N", scrubbed)
    m = HTTP_STOP.search(scrubbed)
    return int(m.group(1)) if m else None


def synthesize(helper, ref_id, lang, text, model, final_path):
    raw = str(final_path) + ".raw.wav"
    fish_lang = "ko" if lang == "ko" else "zh-TW"
    for attempt in range(1, 4):
        if STOP.is_set():
            raise ApiStop("stopped")
        cmd = [sys.executable, helper, "tts", "--reference-id", ref_id,
               "--language", fish_lang, "--model", model, "--format", "wav",
               "--speed", "1.0", "--output", raw, "--text", text]
        if lang == "zh":
            cmd.append("--chinese-phonemes")
        r = subprocess.run(cmd, capture_output=True, text=True)
        status = parse_http_stop(r.returncode,
                                 (r.stdout or "") + (r.stderr or ""),
                                 [raw, final_path])
        if status:
            STOP.set()
            raise ApiStop(f"HTTP {status}")
        if r.returncode == 0 and os.path.isfile(raw):
            c = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", raw, "-ar", "32000",
                 "-ac", "1", "-sample_fmt", "s16", str(final_path)],
                capture_output=True, text=True)
            if c.returncode == 0 and is_valid_clip(final_path):
                os.remove(raw)
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--model", default="s3-pro-free",
                    help="s3-pro-free or paid s3-pro")
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--only", type=int, help="generate one clip (test)")
    args = ap.parse_args()

    cfg = load_config(args.character)
    ref_id = os.environ.get("FISH_REFERENCE_ID", "")
    if not ref_id:
        raise SystemExit("set FISH_REFERENCE_ID in environment "
                         "(never commit it)")
    helper = os.environ.get("FISH_HELPER") or cfg.get("fish_helper", "")
    if not helper or not Path(helper).is_file():
        raise SystemExit("set FISH_HELPER to your Fish Audio helper script")

    rows = []
    for line in Path(args.sentences).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            lang, tag, text = line.split("|", 2)
            rows.append((lang.strip(), tag.strip(), text.strip()))

    wav_dir = character_dir(args.character) / "data" / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, (lang, tag, text) in enumerate(rows):
        idx = args.start_index + i
        if args.only and idx != args.only:
            continue
        path = wav_dir / f"clip_{idx:03d}.wav"
        if is_valid_clip(path):
            print(f"skip {idx} (valid)")
            continue
        jobs.append((idx, lang, text, path))

    done = failed = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(args.parallel) as ex:
            futs = {ex.submit(synthesize, helper, ref_id, lang, text,
                              args.model, path): idx
                    for idx, lang, text, path in jobs}
            for fut in concurrent.futures.as_completed(futs):
                if fut.result():
                    done += 1
                else:
                    failed += 1
                    print(f"FAILED clip {futs[fut]}")
    except ApiStop as e:
        print(f"API stop: {e}. Fix account/quota, then rerun to resume.")
        return 2

    train_rows = []
    for i, (lang, tag, text) in enumerate(rows):
        idx = args.start_index + i
        path = wav_dir / f"clip_{idx:03d}.wav"
        if is_valid_clip(path):
            train_rows.append([str(path), args.character, lang, text])
    write_train_list(character_dir(args.character) / "data" / "train.list",
                     train_rows)
    print(f"generated={done} failed={failed} listed={len(train_rows)}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
