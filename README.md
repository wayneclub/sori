# sori

Automated local voice-clone training: capture a dataset, preprocess,
fine-tune GPT-SoVITS v2ProPlus, sweep parameters against objective
metrics, audition, then generate daily speech locally. Built so anyone
can train their own character voice and stop depending on a hosted TTS
API. Share the method and code; never share the voice itself.

One package, one CLI, one config schema, one explicit stage flow:

```
init-character -> capture/import -> preprocess -> train -> sweep
               -> audition -> approve -> generate
```

State is recorded per character (`state.json`); commands refuse
out-of-order runs and tell you the next step (`sori status`).

## Quickstart

```bash
pip install .               # provides `sori` (or: python -m sori)
                            # editable checkout install also works:
                            # pip install -e .
sori doctor                 # environment check
# Run sori from your workspace directory: characters/ is created
# under the current directory (set SORI_HOME to pin it elsewhere).
# From a source checkout, characters/ lives in the checkout.

sori init-character mycharacter
# edit characters/mycharacter/character.yaml
#   paths.gptsovits_dir, hosts.train (local or ssh), references,
#   audition sentences; put reference clips in refs/
# edit characters/mycharacter/sentences.txt  (lang|tag|sentence)
export FISH_REFERENCE_ID=...   # runtime only, never committed

sori capture    --character mycharacter        # Fish TTS dataset
# and/or import recordings you supply (real speech = naturalness):
sori import     --character mycharacter --input ~/rec/session1.mp4 --language ko
                # extras: pip install '.[import]' (from a checkout)
                # for yt-dlp URLs,
                # --separate (Demucs) and --transcribe whisper
sori import     --character mycharacter --input ~/rec/session1.mp4 --language ko \
                --subtitles ~/rec/session1.srt --diarize
                # subtitle-assisted segmentation (cue text = transcript)
                # + speaker clustering, keep the largest speaker
sori preprocess --character mycharacter        # silence-trim derived set
                # (merges capture + import lists automatically)
sori train      --character mycharacter        # dry-run plan
sori train      --character mycharacter --execute   # local or SSH GPU PC
sori sweep      --character mycharacter \
                --s1 weights/...-e5.ckpt weights/...-e15.ckpt \
                --s2 weights/..._e6.pth
sori audition   --character mycharacter --label A \
                --s1 weights/...-e5.ckpt --s2 weights/..._e6.pth
# listen. Your ear decides; metrics only guide.
sori approve    --character mycharacter
sori generate   --language ko --text "..." --output out.wav
sori generate   --resident --language ko --text "..." --output out.wav
                # model stays loaded (server auto-starts, idle-exits)
sori status
```

## Architecture

- **Training** runs on a GPU machine (home PC / workstation / Colab),
  awake only for training runs. `hosts.train.kind: ssh` syncs the sori
  package + dataset zip, trains, pulls weights back.
- **Daily generation** runs locally on CPU where the assistant lives.
  Measured: model load ~17-19 s, warm short line ~20 s, peak ~5 GB RAM
  on a small shared-CPU VM. Not realtime. `sori generate --resident`
  (or `sori serve`) keeps the model loaded between requests and exits
  after an idle timeout, saving the reload on every line after the
  first; switching character (or replacing a weights file in place)
  reloads only when the weights actually differ. Reference prompts
  and speaker embeddings are cached across language switches
  (bit-identical, ~2.5 s + 0.94-2.94 s saved per switch/clause
  batch on CPU). On CUDA, varied sentences run ~1-2.2 s on an
  RTX 4060 Ti (cuDNN autotune disabled; it otherwise taxes every
  new sentence length 40-62 s).
- **Characters are separate**: one folder per character (config, data,
  references, weights, reports, state), registered in
  `characters/registry.json`; `approve` sets the active character.
  Never mix characters; audition and approve each separately.

Details: [ARCHITECTURE](docs/ARCHITECTURE.md) ·
[INSTALL](docs/INSTALL.md) · [PC-TRAINING](docs/PC-TRAINING.md) ·
[CAPTURE](docs/CAPTURE.md) · [METRICS](docs/METRICS.md) · [LESSONS](docs/LESSONS.md) ·
[CHANGELOG](CHANGELOG.md)

All logic lives in the `sori/` package behind one CLI. (The numbered
scripts from 0.1 and their 0.2 wrappers were removed in 0.3; use the
subcommands above.)

## Privacy rules (non-negotiable)

- Training audio and trained weights never enter this repo
  (`.gitignore` blocks audio/weights and whole character folders;
  verify before every commit). Publishing weights publishes the voice.
- API keys and voice reference IDs never enter files, scripts, logs or
  chat. Pass them via environment / secure credential store at runtime.
- Only clone a voice you have the right to use. Operate a supplied
  voice exactly as instructed; do not investigate who is behind it.
- The user judges likeness by ear and approves before any voice switch.
  Metrics guide tuning; they do not replace the ear.

## Dataset guidance

- ~600 clips / ~45 min works well (e.g. 460 primary-language +
  140 secondary). Long sentences (4-6 s) matter: short clips teach
  compressed articulation. Cover moods separately and tag them so
  training can include/exclude subsets.
- Keep a clean 5-10 s reference clip per language in `refs/`, separate
  from training lines. Chinese generation uses a Chinese reference.
- Transcript must match audio exactly. Verify every clip (32 kHz mono
  s16le, non-silent) and back up with checksums (`sori backup`)
  before training.

## License

MIT. See [LICENSE](LICENSE). The license covers this code only; it
grants no rights to any voice, recording, or trained weights, which
stay with their owners and are never included in this repository.

## Support

sori is free and open source. If it helped you train a voice you love,
you can [buy me a coffee](https://buymeacoffee.com/wayneclub) to support continued development.
