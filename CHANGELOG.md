# Changelog

## 0.3.5 — 2026-12-30

Deeper audit: config/import/capture fuzzing, resident concurrency,
fresh-user install simulation (clean venv, non-editable install),
plus a generation-latency profiling pass (VM CPU + RTX 4060 Ti CUDA).

- Packaging (the big one): a plain `pip install .` put `characters/`
  inside site-packages (package-parent rule), seeded a header-only
  `sentences.txt` (no `_template` in the wheel), and shipped no
  `pc_config.example.json`. Workspace root is now `$SORI_HOME`, else
  the source checkout (editable), else the nearest ancestor with
  `characters/registry.json`, else the cwd; the sentences example
  ships in code, the JSON example is package-data, `MANIFEST.in`
  makes the sdist a usable checkout (docs/template/tests), and the
  license is a PEP 639 SPDX expression (no build deprecation).
  Extras hints say `pip install '.[import]'` from a checkout instead
  of `pip install 'sori[import]'` (which would resolve elsewhere).
  CI gains a fresh-user non-editable install smoke.
- Resident: connections are threaded — ping/shutdown answer while a
  generation runs (they queued behind it, and a client that never
  sent a newline wedged the server for the 600 s socket timeout);
  generations still serialize on the engine lock, shutdown waits for
  in-flight work, a non-serializable reply no longer kills the
  server, ping reports the workspace root and `generate --resident`
  refuses a server from a different workspace. Request validation:
  `force` must be a boolean (`"false"` bypassed the approval check),
  empty language/text rejected, NaN/inf timeouts are clean errors
  (`wait_s=nan` spawned a server then leaked it). Engine rejects bad
  text/device before loading; failed load/render keeps the old model.
- Config fuzz: inconsistent indentation silently dropped the rest
  of the file; unclosed quotes/lists, empty keys and block scalars
  now error; an apostrophe ("don't") no longer swallows a trailing
  comment; dump->parse round-trips CR/control characters;
  `validate()` never crashes on bad section types and rejects a
  non-string `paths.fish_helper` (crashed capture downstream) and
  non-mapping `audition.heldout`/`combos`; legacy `config.yaml`
  non-mapping sections error cleanly.
- Capture/import fuzz: BOM in `sentences.txt` poisoned the first
  language code; non-UTF-8 sentences/transcripts.todo tracebacked;
  a multi-line transcript corrupted the pipe-delimited train list;
  corrupt import list/todo now fail before clips are cut, and a
  failed import rolls back its clips instead of leaving orphans
  that block their indices forever. `keep_speaker=True`/`1.5`,
  boolean thresholds/segment bounds, empty whisper model and
  non-string capture model are rejected; uppercase `HTTPS://` URLs
  are URLs; `--speakers` greater than the clip count errors instead
  of keeping exactly one clip.
- Generation perf (profiled, bit-identical where cached): CUDA
  loads pre-import upstream Accel and disable cuDNN (re-disabled
  before each generation) -- Accel's import force-enabled cuDNN +
  benchmark, so every NEW sentence length paid 40-62 s of conv
  autotune in VITS while exact repeats looked fast (~1 s); varied
  sentences now run ~1-2.2 s on an RTX 4060 Ti with no measured
  cosine loss. A bounded multi-entry prompt cache (keyed by
  reference path/text/language + file signature) replaces
  upstream's single-entry cache, saving ~2.5 s per ko<->zh
  reference switch on CPU, and a content-keyed sv_emb cache saves
  the 0.94-2.94 s speaker-embedding recomputation upstream did on
  every run() call; both fall back to upstream behaviour on any
  cache error, and a reference replaced in place invalidates
  instead of serving stale prompt tensors.
- Metrics: `speaker_cosine` works standalone again (it always
  returned None outside the GPT-SoVITS checkout cwd: the eres2net
  path was cwd-derived, the checkpoint path was passed as the
  model's `block` argument, and the raw waveform was fed as fbank
  features). The eres2net dir is now derived from the checkpoint
  location, the model is built as upstream does
  (baseWidth=24/scale=4/expansion=4 + Kaldi fbank + forward3),
  and clips are read/resampled with scipy -- no torchaudio/FFmpeg
  needed for scoring.
- State/registry: concurrent stage records merge instead of
  last-writer-wins losing a stage; state tmp file is per-process;
  a corrupt `registry.json` errors instead of silently resetting
  (the next save made the loss permanent); `sori status` tolerates
  hand-edited metric values; CLI filesystem errors are clean
  messages, not tracebacks.

## 0.3.4 — 2026-12-30

Full audit + performance pass. Measured on this VM (5 s clips,
medians): clip validation 164 ms -> 1.9 ms (PCM WAV read directly
instead of ffprobe+ffmpeg subprocesses; capture also stopped
re-validating every clip a second time, so a 600-clip resume check
goes from ~3 min of subprocesses to ~1 s), frame silence
1.62 -> 0.15 ms, trim 5.9 -> 3.0 ms, score_clip 5.7 -> 0.35 ms
(one silence pass instead of three; naturalness reuses score's F0
instead of running YIN twice per clip in sweep/audition/score),
speaker embedding 34 -> 16 ms, speaker clustering at 120 clips
101 -> 0.8 ms (pairwise cosine once + Lance-Williams updates).

- PC audition: `-whole.wav` renders were actually clause-assembled
  for Korean (generate's default), so the whole/clause A/B compared
  a render against itself; modes are now explicit. Combos sharing a
  checkpoint pair no longer reload the model; s2 weights pick newest
  by mtime (lexical sort chose `_s999` over `_s1000`).
- Resident: weights key includes size+mtime — retraining over the
  same filename no longer serves the old voice forever.
- Remote: dataset-zip SHA256 is compared against the PC copy (was
  printed both sides, never checked); `mkdir` sync step is
  idempotent (reruns failed); host/user starting with `-` rejected
  (ssh option injection, e.g. `-oProxyCommand=...`); dry-run
  validates stages/exp/host; local training uses the configured
  GPT-SoVITS dir, this Python, and real reference paths (remote
  defaults pointed nowhere locally); checkpoint save interval
  derives from `training.s*_checkpoints` gcd instead of hard-coded
  2/5 (requested epochs could never be written).
- Config: NaN/inf no longer validate (range checks are False for
  NaN); partial `references:` keeps other languages' defaults;
  YAML same-indent block lists parse; dump->parse round-trips
  scalar-looking strings ("123", "true", "~"); non-mapping config
  and non-UTF-8 config error cleanly; `base_model` other than
  v2ProPlus rejected instead of silently ignored.
- Audio: uint16/32/64 and int8 normalization fixed (offset binary
  centre / scaling), float NaN/inf sanitized; probe subprocesses
  time out instead of hanging; train lists tolerate BOM, reject
  empty fields, and write atomically; backup no longer
  self-invalidates on a pre-existing SHA256SUMS.txt, hashes while
  copying (one read pass), and stores POSIX paths.
- Dataset: preprocess stages trimmed clips and only moves them in
  after every clip succeeds (a mid-run failure left the old list
  pointing at a half-overwritten set); import validates language
  against config, transcribe/keep-speaker/segment values up front;
  custom command template errors are clean; capture leaves no
  `.raw.wav` litter and validates index/parallel types.
- Evaluate: audition label cannot escape its directories, empty
  audition sentences error instead of recording success, and
  device/temperature/top_k/seed/reference checks all run before
  the model load; score manifest paths stay inside the score dir,
  corrupt WAVs and missing `--sv-ckpt` error cleanly; `.MP3`
  output actually converts and a failed conversion leaves no
  WAV-bytes-in-.mp3 behind; benchmark validates threads/device/
  sentences and missing torch.
- TTS: torchaudio load patch no longer stacks wrappers per reload;
  relative checkout/weights paths resolve against the caller's cwd
  before chdir; empty text/mode/clause-pause validated.
- Docs/template consistency: template gains
  `speech_rate_error_pct_max`; README sweep example fixed (repeated
  `--s1` overwrote itself); CAPTURE speed is config, not fixed;
  INSTALL covers Python 3.14 torch pin + segmented-install caveats;
  ARCHITECTURE layout lists import files; METRICS states what
  naturalness actually computes and that targets are not
  auto-enforced; pc_config example formatted + checkpoints added.

## 0.3.3 — 2026-12-30

Remaining-defects audit: import diarization/subtitles, speech-rate
metrics, and error paths that still tracebacked or silently did the
wrong thing.

- Import: `--subtitles file.srt|.vtt` subtitle-assisted segmentation
  (cues merged into 3-8 s clips, cue text = transcript, long cues
  split proportionally, malformed cues error with line numbers).
- Import: `--diarize` speaker clustering (log-mel embedding +
  agglomerative cosine clustering, no new dependency);
  `--speakers`, `--keep-speaker largest|<rank>`,
  `--diarize-threshold`; rejected clips move to
  `import-work/rejected/`, never deleted.
- Import: `--segment-min-s`/`--segment-max-s`; conflicting options
  rejected; transcribe/vocal-isolation command failures now error
  instead of silently producing transcript-less clips; no-segment
  and no-valid-clip imports error instead of reporting success.
- Preprocess merges capture + import lists by default (import-only
  datasets previously dead-ended); float/int32/stereo clips
  normalize instead of crashing or scoring as silence.
- Metrics: speech rate (chars/total second) reported beside
  articulation (chars/voiced second) in score/sweep/audition/status,
  with `speech_rate_error_pct` and a config target; voiced/pause
  seconds and char count included. Rates now use the clip's own
  sample rate (non-32 kHz clips scored wrong before) and dtype
  (int32 overflowed). Speaker-cosine cache is keyed by checkpoint;
  model/clip failures return None instead of crashing.
- Resident: bad ports, bind conflicts, non-sori/garbage replies,
  empty replies, busy-server detection and spawned-server death all
  error cleanly with the fix named; request field types validated;
  a disconnected client no longer kills the server.
- Remote: unknown/duplicate train stages and shell-unsafe
  exp_name/host/user/remote_dir/venv_python rejected before any SSH;
  ssh/scp failures become clean errors; the dataset zip contains
  exactly the listed clips (stray WAVs no longer shipped, missing
  clips error); `--skip-sync` still pushes the pc config (stale
  config was a silent defect).
- Capture: helper timeout/start failure no longer tracebacks the
  batch; missing/empty sentence file, unknown language, bad
  parallel/start/only values error cleanly.
- `init-character --force` refills missing files only; it no longer
  overwrites an edited character.yaml.
- Score/audition/benchmark/setup-pc/pc-runner error paths cleaned
  (missing dirs/files/manifests, ffmpeg failures, zip-slip guard on
  the G2PW download, asserts replaced with named errors).
- Resident Chinese generation: generation chdirs into the
  GPT-SoVITS checkout (G2PW resolves relative to cwd, lazily on
  first zh request) and restores cwd afterwards.
- CI: ffmpeg installed explicitly (tests shell out to it), package
  installed so the `sori` console script is smoke-tested, Python
  3.10-3.12, read-only permissions, timeout, cancel-in-progress.

## 0.3.2 — 2026-12-30

Full audit fixes. Resident measured on RTX 4060 Ti: cold 48.6 s,
resident repeat generate 2.2 s (load 0 s). Python 3.14 training venv
verified (186 pkgs, segmented install; bulk pip wedged the PC twice,
install in small batches with liveness checks).

- Missing imports crashed real paths: `metrics.speaker_cosine`
  (`sys`), `setup_env.download_pretrained` (`urllib`/`zipfile`).
- Float WAVs scored as silence (astype int16 zeroed -1..1 samples).
- Sweep crashed printing Pareto rows with missing F0/articulation;
  pareto now drops None-metric rows; articulation div-by-zero guard.
- Reference fallback used the requested language label with another
  language's clip; now carries the clip's own language.
- Capture: malformed sentence lines error with line number (was
  traceback); config capture.speed was validated but ignored
  (hard-coded 1.0); helper subprocess gets a 300 s timeout.
- Import custom commands shlex-split (quoted paths with spaces work).
- Preprocess rejects duplicate clip basenames (silent overwrite).
- Resident: silent client can no longer wedge the server
  (connection timeout); client caps response size like requests.
- Corrupt registry.json with wrong types no longer crashes CLI.
- Remote train pulled checkpoint globs onto one colliding filename;
  now pulls into the weights directory.
- Backup verify tolerates malformed SHA256SUMS lines; train lists
  validate field count with line numbers.
- TTS empty-output raises instead of concatenate crash; duplicate
  YAML keys rejected; custom audition combo names allowed.
- PC runner: unknown stage names error cleanly; dataset zip-slip
  guard on extract.
- Peak-RSS units fixed on macOS (bytes, not KB).
- Runtime ffmpeg/ffprobe lookup now uses the training-PC
  tools/ffmpeg/bin layout like doctor did (import died WinError 2
  on PC while doctor passed).

## 0.3.1 — 2026-12-28

Defect fixes from a full audit + real-PC benchmark attempt.
Docs/comments/help are English-only from here (example sentences in
characters/_template stay ko/zh: they are data, not docs).

- `load_tts` chdirs into the GPT-SoVITS checkout BEFORE importing
  upstream: `sv.py` builds sys.path from cwd at import time, so
  generate/resident failed with `ModuleNotFoundError: ERes2NetV2`
  from any other cwd.
- `sori benchmark` no longer crashes on Windows (`resource` is
  Unix-only; peak RSS now optional) and takes `--device cpu|cuda`
  (was hard-coded CPU). Measured on RTX 4060 Ti: cold generate
  17.2 s wall for a 4.02 s clip; resident success-path split still
  to re-measure (PC went offline mid-benchmark).
- Resident: `{"shutdown":true}` + `sori serve --stop`; ping no
  longer resets idle timer; errors return a traceback (was one
  opaque line, server stderr was DEVNULL); request size capped at
  1 MB; Windows spawn uses DETACHED_PROCESS so the server survives
  the launching SSH/console session; client sends absolute output
  path (relative resolved in server cwd).
- Config validation never crashes on bad types (temperature/top_p/
  seed/parallel/speed/metrics/checkpoints/device/modes/heldout/
  combos all checked; bool is not an int; checkpoints must be
  sorted, unique, within epochs; duplicate languages rejected;
  reference text required).
- YAML subset: inline lists split respecting quotes (`["x,y"]`);
  quoted escapes round-trip.
- Corrupt/hand-edited state.json is sanitized (unknown stages and
  non-mapping values dropped) instead of crashing.
- `sori status --character <unknown>` errors (was success with
  stage=none). Doctor: missing FISH_REFERENCE_ID is a warning, not
  a FAIL that still printed "all required checks passed".
- Import never overwrites clips or lists from earlier imports
  (index skips existing files; train list and transcripts.todo
  append with dedupe).
- Metrics summary tolerates malformed report JSON.
- CI: GitHub Actions, Python 3.11/3.12, compileall + pytest +
  CLI smoke.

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
