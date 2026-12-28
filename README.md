# sori

Automated local voice-clone training: capture a dataset, preprocess,
fine-tune GPT-SoVITS v2ProPlus, sweep parameters against objective
metrics, audition, then generate daily speech locally. Built so anyone
can train their own character voice and stop depending on a hosted TTS
API. Share the method and code; never share the voice itself.

## Architecture

- **Training** runs on a GPU machine (home PC / workstation / Colab).
  It only needs to be awake for training runs.
- **Daily generation** runs locally on CPU where the assistant lives.
  Measured: model load ~17-19 s, warm short line ~20 s, peak ~5 GB RAM
  on a small shared-CPU VM. Not realtime; a resident model saves reload.
- **Characters are separate**: one folder per character with its own
  dataset, reference clip, weights and config. Never mix characters
  into one dataset; audition and approve each character separately.

## Privacy rules (non-negotiable)

- Training audio and trained weights never enter this repo
  (`.gitignore` blocks audio/weights; verify before every commit).
  Publishing weights effectively publishes the voice.
- API keys and voice reference IDs never enter files, scripts, logs or
  chat. Pass them via environment / secure credential store at runtime.
- Only clone a voice you have the right to use. Operate a supplied
  voice exactly as instructed; do not investigate who is behind it.
- The user judges likeness by ear and approves before any voice switch.
  Metrics guide tuning; they do not replace the ear.

## Quickstart

```bash
cp -r characters/_template characters/mycharacter
# edit characters/mycharacter/config.yaml (languages, paths, GPU host)
export FISH_API_KEY=...            # or your connector's credential flow
export FISH_REFERENCE_ID=...       # runtime only, never committed

python3 pipeline/01_capture_fish.py --character mycharacter \
    --sentences characters/mycharacter/sentences.txt --model s3-pro-free
# and/or import recordings you supply:
python3 pipeline/02_import_audio.py --character mycharacter \
    --input ~/recordings/session1.mp4 --language ko

python3 pipeline/03_preprocess.py --character mycharacter
python3 pipeline/04_train.py --character mycharacter --dry-run
python3 tools/remote_train.py --character mycharacter --execute  # PC GPU
python3 pipeline/05_sweep.py --character mycharacter
python3 pipeline/06_audition.py --character mycharacter
python3 pipeline/07_generate.py --character mycharacter \
    --language ko --text "..." --output out.wav
```

## Pipeline stages

| Stage | Script | Purpose |
|---|---|---|
| 01 | `01_capture_fish.py` | Sentence list -> Fish Audio TTS dataset, resume-friendly |
| 02 | `02_import_audio.py` | User-supplied video/audio -> segmented, transcribed clips |
| 03 | `03_preprocess.py` | Silence trim, loudness norm, format verify, stats |
| 04 | `04_train.py` | GPT-SoVITS v2ProPlus s2/s1 fine-tune, local or SSH GPU |
| 05 | `05_sweep.py` | Parameter grid + metrics + Pareto front |
| 06 | `06_audition.py` | Fixed sentences, MP3s + metrics table |
| 07 | `07_generate.py` | Daily local generation, character registry |
| 08 | `08_score.py` | Score WAVs vs originals -> JSON (run where WAVs are) |

PC training code lives in `train/` (`pc_runner.py` stages:
prepare/preprocess/s2/s1/audition, `pc_audition.py`), environment
setup in `setup/` (`setup_pc.py`, `download_pretrained.py`), and
workstation tools in `tools/` (`remote_train.py` one-command
sync/train/pull, `backup.py` checksum backups, `benchmark_cpu.py`).

Docs: [INSTALL](docs/INSTALL.md) · [PC-TRAINING](docs/PC-TRAINING.md) ·
[METRICS](docs/METRICS.md) · [LESSONS](docs/LESSONS.md)

## Dataset guidance

- ~600 clips / ~45 min works well (e.g. 460 primary-language +
  140 secondary). Long sentences (4-6 s) matter: short clips teach
  compressed articulation. Cover moods separately and tag them so
  training can include/exclude subsets.
- Keep a clean 5-10 s reference clip separate from training lines.
- Transcript must match audio exactly. Verify every clip (32 kHz mono
  s16le, non-silent) and back up with checksums before training.

## License

MIT. See [LICENSE](LICENSE). The license covers this code only; it grants no rights to any voice, recording, or trained weights, which stay with their owners and are never included in this repository.
