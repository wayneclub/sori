# Architecture

## Shape

```
                    sori CLI  (python -m sori / `sori`)
  init-character capture import preprocess train sweep audition
  approve generate serve score backup benchmark setup-pc doctor status
                              |
        +---------------------+----------------------+
        |                     |                      |
   sori/config.py        sori/state.py          sori/cli.py
   character.yaml        stage machine          arg parsing,
   schema+validate       state.json/character   registry, doctor
        |                     |
   +----+----------+----------+-----------+-------------+
   |               |          |           |             |
dataset.py     remote.py  evaluate.py  audio.py     metrics.py/tts.py
capture/import train      sweep/       probe/trim/  cosine/F0/artic,
preprocess     dispatch   audition/    backup       clause rules
                          score/gen
        |
   hosts.train.kind = ssh  ---- sync package+data zip (SHA256) ---->
                              GPU PC: sori/pcrunner.py stages
                              prepare->preprocess->s2->s1->audition
                              (sori/pcaudition.py renders)
                          <--- weights + stage status JSON ---
```

Dataset sources are first-class adapters: Fish Audio capture
(`dataset.py`, see CAPTURE.md) and supplied-recording import
(yt-dlp/Demucs/faster-whisper behind the `import` extra, plus
dependency-free subtitle-assisted segmentation and speaker
clustering in `dataset.py`). Preprocess merges capture + import
lists. Metrics report articulation and speech rate as a pair.
Resident generation (`resident.py`): `sori serve` holds one loaded
model behind a localhost JSON-lines socket with idle timeout;
`generate --resident` auto-starts it and reloads only on weight
change. The 0.1 numbered scripts and 0.2 wrappers were removed in
0.3 — the CLI is the only entry point.

## Stage flow (state machine)

```
dataset -> preprocessed -> trained -> swept -> auditioned -> approved
  ^ capture/import   ^ preprocess  ^ train   ^ sweep   ^ audition  ^ approve
                                                                |
                                              generate (active character)
```

- `characters/<name>/state.json` records each stage: timestamp,
  inputs SHA256, outputs, forced flag, note.
- Commands refuse out-of-order runs, naming the missing stage and the
  next command. `--force` overrides and is recorded.
- Re-running an earlier stage invalidates later stages (inputs changed).
- `sori status` shows stage + next step per character; `approve` sets
  the active character in `characters/registry.json` for `generate`.

## Config (single schema)

`characters/<name>/character.yaml`, validated on load with
human-readable errors; unknown keys are rejected. Sections:
`languages`, `paths`, `hosts.train` (local|ssh), `references` (per
language), `training`, `preprocess`, `generation` (incl. per-language
`modes`: ko clause / zh whole, cut5 enforced), `audition`, `metrics`
targets, `capture`. Defaults encode the proven recipe. No secrets:
keys/voice IDs come from the environment. Legacy flat `config.yaml`
is read and mapped onto the schema.

## Character layout (deterministic, gitignored)

```
characters/<name>/
  character.yaml  sentences.txt  state.json
  refs/                  reference clips per language
  data/raw/wav/  data/raw/train.list        (capture)
  data/raw/train-import.list                (import)
  data/raw/import-work/  transcripts.todo.txt
  data/trim/wav/ data/trim/train.list
  weights/  audition/  reports/  backup/
characters/registry.json   known characters + active (local only)
characters/_template/      the only tracked character folder
```

## Machines

- Workstation/VM: dataset, preprocess, sweep/audition scoring,
  daily CPU generation. No dependence on the training PC or a
  hosted API after approval.
- GPU PC: GPT-SoVITS + venv + pretrained models (setup once via
  `sori setup-pc`), dataset zip, experiment logs, weights.
  sori code syncs from this repo; nothing character-specific is
  baked into code (pc config JSON is generated from character.yaml).

## Proven defaults (do not drift silently)

v2ProPlus; s2 6 epochs / s1 15 epochs / batch 2; checkpoints
s2 e2/e4/e6, s1 e5/e10/e15; cut5; Korean clause assembly (0.30 s
pause), Chinese whole-sentence + Chinese reference; silence trim
head 0.05 / tail 0.10 / internal cap 0.35 s, voiced RMS -20 dBFS;
metrics targets in `metrics:` (cosine is not a percentage, see
METRICS.md). Changing a default needs measured evidence in LESSONS.md.
