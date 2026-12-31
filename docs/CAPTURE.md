# Dataset capture sources

Two first-class ways to build a training dataset. Mix them: synthetic
capture gives clean, exactly-transcribed coverage; imported real
speech gives natural prosody (breath, pauses, emotion) that synthetic
data cannot teach.

## 1. Fish Audio adapter (`sori capture`)

Synthesize a sentence list with a Fish Audio voice you have the right
to use. This is the fastest way to a clean, balanced dataset.

```bash
export FISH_REFERENCE_ID=...   # your voice id, runtime only
export FISH_HELPER=/path/to/fish_audio.py   # or paths.fish_helper in character.yaml
sori capture --character mycharacter
sori capture --character mycharacter --model s3-pro       # paid model
sori capture --character mycharacter --only 402           # one clip test
```

- Sentences: `characters/<name>/sentences.txt`, one
  `lang|tag|sentence` per line. Long sentences (4-6 s) matter; tag
  moods so subsets can be included/excluded at training time.
- Model choice is config (`capture.model`) or `--model`: free tier
  model (e.g. `s3-pro-free`, fair-use limits apply) or paid model
  (e.g. `s3-pro`, billed per UTF-8 bytes against API credit — note
  API credit is separate from app/subscription credit). Speed is
  `capture.speed` (default 1.0); keep it at 1.0 unless you mean it —
  pacing defects are diagnosed, not masked.
- The adapter shells out to a small helper you control
  (`FISH_HELPER` / `paths.fish_helper`) with the API key held by your
  own credential store — sori never sees or stores the key. The voice
  reference ID comes from the environment only. Neither ever enters
  files, logs, or this repo; helper stdout is captured and discarded.
- Resume-friendly: valid clips are skipped, so rerunning after an
  interruption only fills gaps. Parallelism is `capture.parallel`
  (default 3).
- Error handling: an explicit HTTP 401/402/403/429 (non-zero exit +
  status pattern) stops the batch immediately with a clear message;
  fix account/quota/credit, then rerun to resume. Bare digits are
  never substring-matched — a clip named `clip_402.wav` once caused a
  false "402 insufficient credit" stop (see LESSONS.md). Other
  failures retry per clip, then report; rerun to resume.
- Chinese lines are sent with tone-number phoneme tags when the
  helper supports it (pronunciation matters); training-list text
  stays the exact characters spoken.

Any TTS with a similar helper CLI can be adapted the same way; Fish
Audio is the supported, tested path.

## 2. Import supplied recordings (`sori import`)

Real speech you supply — files, or URLs you provide. sori never
searches for voice sources; only use voices you have the right to use.

```bash
pip install '.[import]'     # from a checkout: yt-dlp + faster-whisper + demucs
sori import --character mycharacter --input ~/rec/session.mp4 --language ko
sori import --character mycharacter --input "https://..." --language ko \
            --separate --transcribe whisper
sori import --character mycharacter --input ~/rec/session.mp4 --language ko \
            --subtitles ~/rec/session.srt --diarize
```

- Extracts audio (ffmpeg), optionally isolates vocals (Demucs
  `--separate`), segments on silence into 3-8 s clips, optionally
  transcribes (faster-whisper `--transcribe whisper`,
  `--whisper-model small` default).
- Subtitle-assisted segmentation (`--subtitles file.srt|.vtt`):
  when the recording ships with subtitles, cue timing beats silence
  guessing. Adjacent cues merge into 3-8 s clips
  (`--segment-min-s`/`--segment-max-s`), cue text becomes the
  transcript, and transcription options are ignored. Long cues split
  proportionally at word boundaries (approximate timing). Subtitle
  timing/text is not always exact: screen by ear, and if no segments
  are found the cues probably do not match this recording.
- Speaker clustering (`--diarize`): clips are embedded (log-mel
  spectrum, no extra dependency) and clustered by cosine similarity;
  only one speaker is kept -- `--keep-speaker largest` (default,
  most speech) or a rank (`0`, `1`, ... by total duration).
  `--speakers N` fixes the count; otherwise `--diarize-threshold`
  (default 0.80) decides. Rejected clips move to
  `data/raw/import-work/rejected/` for inspection, never deleted.
  This separates clearly different voices; similar voices, overlap
  and music still need screening by ear.
- Without transcription or subtitles, clips land in
  `transcripts.todo.txt` for exact manual transcripts. Screen
  imported clips by ear: other speakers, music, and extreme emotion
  poison training.
- `sori preprocess` merges the capture list and the import list
  automatically, so capture-only, import-only and mixed datasets all
  flow through without manual list surgery.
- Custom tools can replace the built-ins:
  `--vocal-isolation-cmd 'cmd {input} {output}'`,
  `--transcribe-cmd 'cmd {input}'` (transcript on stdout).
- Missing optional dependencies fail with an install hint, never a
  traceback.

## After capture/import

```bash
sori preprocess --character mycharacter   # silence-trim derived set
sori status                               # stage + next step + metrics
```
