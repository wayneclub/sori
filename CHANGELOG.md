# Changelog

## 0.3.0 — 2026-12-28

- Removed deprecated wrappers: `pipeline/`, `tools/`, `setup/`,
  `train/` are gone; the `sori` CLI is the only entry point.
  Migration: numbered script -> subcommand of the same name
  (01_capture_fish -> capture, 02_import_audio -> import,
  03_preprocess -> preprocess, 04_train/remote_train -> train,
  05_sweep -> sweep, 06_audition -> audition, 07_generate -> generate,
  08_score -> score, backup -> backup, benchmark_cpu -> benchmark,
  setup_pc/download_pretrained -> setup-pc).
- Resident generation: `sori serve` keeps the model loaded behind a
  localhost JSON-lines socket with idle timeout (default 900 s);
  `sori generate --resident` auto-starts it, saving the 17-19 s CPU
  reload on every line after the first. Character switch reloads
  only when weights differ. `sori benchmark --resident` measures it.
- Fish Audio capture adapter is a first-class, documented dataset
  source (docs/CAPTURE.md): free/paid model choice, env-only
  reference ID, helper-held API key, resume, HTTP-stop handling.
  Mocked adapter tests added; no network in tests.
- Import extras are real: `pip install 'sori[import]'` provides
  yt-dlp (user-supplied URLs), Demucs vocal isolation
  (`--separate`) and faster-whisper transcription
  (`--transcribe whisper`); missing extras fail with install hints.
  Custom command templates remain.
- `sori doctor` checks CUDA GPU/torch build, nvidia-smi, import
  extras, pretrained model dirs and generation weights, with fix
  hints. `sori status` shows best-metrics summary per character
  from reports/.

## 0.2.0 — 2026-12-28

Architecture refactor; behavior and proven defaults unchanged.

- Unified CLI: `sori` / `python -m sori` with subcommands
  init-character, capture, import, preprocess, train, sweep, audition,
  approve, generate, score, backup, benchmark, setup-pc, doctor, status.
- `sori/` package (config, state, audio, metrics, tts, dataset, remote,
  evaluate, pcrunner, pcaudition, setup_env, cli); `pyproject.toml`
  console script. Numbered `pipeline/`, `tools/`, `setup/`, `train/`
  scripts are now deprecated thin wrappers with no duplicated logic.
- Single config schema `character.yaml`, validated with human-readable
  errors; hosts merged into `hosts.train`; generation modes, metrics
  targets and preprocess params are config, not constants. Legacy flat
  `config.yaml` is still read and mapped automatically.
- Explicit stage state machine per character
  (dataset -> preprocessed -> trained -> swept -> auditioned ->
  approved) in `state.json` with inputs hash/outputs/timestamps;
  out-of-order commands refuse with the next step; `--force` recorded;
  re-running a stage invalidates later stages.
- Deterministic character layout: `refs/`, `data/raw/`, `data/trim/`,
  `weights/`, `audition/`, `reports/`, `backup/`; character registry
  with active character for `generate`.
- Remote training syncs the whole `sori/` package to the PC and runs
  `python -m sori.pcrunner`; pc config is generated from character.yaml.
- Docs: README quickstart in flow order, new docs/ARCHITECTURE.md.
- Tests expanded: CLI parsing, config validation, legacy config,
  state transitions/invalidation, plus previous regressions.

Migration: old commands keep working via wrappers. Old character
folders keep working (legacy config mapped; note new layout paths
`data/raw`, `data/trim`, `refs/` — move or symlink old `data/wav`,
`data-trim/`, `data/ref*.wav` when convenient, or pass `--list`).

## 0.1.0 — 2026-12-28

Initial public release: numbered pipeline scripts, PC training runner,
setup/remote/backup/benchmark tools, metrics + lessons docs, character
template, privacy gitignore, MIT license.
