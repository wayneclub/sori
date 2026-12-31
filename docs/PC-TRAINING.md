# PC training, managed from sori

Training happens on your GPU PC; sori owns the code and the workflow.
The PC holds only: GPT-SoVITS checkout + venv + pretrained models
(setup once), the dataset zip (private), experiment logs and weights
(private). Everything else syncs from this repo.

## One-time PC setup

```bash
# on the PC (Windows + NVIDIA GPU, Python 3.11, Git, ffmpeg)
sori setup-pc --base C:/Users/YOU/voice-clone-train          # dry-run
sori setup-pc --base C:/Users/YOU/voice-clone-train --execute
```

Install order matters: CUDA torch first, GPT-SoVITS requirements second,
then re-assert CUDA torch — requirements can silently replace it with a
CPU build. Verify `torch.cuda.is_available()` before every training run;
a silent CPU fallback turns minutes into hours.

Reference timings (RTX 4060 Ti 16 GB, 600 clips): preprocess ~156 s,
s2 6 epochs ~688 s, s1 15 epochs ~448 s.

## Character config (stays local, never committed with real values)

```yaml
hosts:
  train:
    kind: ssh
    host: your-pc-ssh-alias        # e.g. a Tailscale hostname
    user: YourWindowsUser
    remote_dir: C:/Users/YOU/voice-clone-train
    ssh_options: -o ProxyCommand=...   # optional tunnel options
```

## Train run (one command from your workstation)

```bash
sori train --character mycharacter            # dry-run
sori train --character mycharacter --execute
```

What it does:
1. Zips trimmed dataset + relative train list + reference clips;
   the zip SHA256 is compared against the PC's copy after upload
   and training refuses to start on a mismatch.
2. Syncs the `sori/` package and a generated `pc_config_<exp>.json`
   (from character.yaml) to the PC; runs `python -m sori.pcrunner`.
3. Runs stages over SSH: prepare → preprocess (text/HuBERT/SV/semantic)
   → s2 (6 epochs, checkpoints e2/e4/e6) → s1 (15 epochs, e5/e10/e15)
   → audition (A/B/C combos, Korean whole + clause variants,
   Chinese whole). Checkpoint save interval derives from
   `training.s1_checkpoints` / `s2_checkpoints` (their gcd), so
   every requested epoch is written.
4. Pulls weights + stage status back; prints SHA256 of every weight.
   Back them up with `sori backup` before anything else.

Experiment names are unique per run (`<character>600`, ...); old
experiments and weights are never overwritten, so any earlier version
stays available for A/B.

## Scoring without moving WAVs

Score on the PC, ship JSON only:

```bash
sori score --dir audition-<exp> \
    --manifest manifest.json --sv-ckpt <sv checkpoint> --out scores.json
```

## SSH quirks (Windows)

- `set "PYTHONUTF8=1"` — quoted; unquoted adds a trailing space and
  breaks encoding (cp950 failures otherwise).
- Detached processes die with the SSH session unless launched via WMI
  `Win32_Process.Create`. Foreground stage runs are fine.
- AC sleep timeout must be "never" or training dies mid-run.
- File transfer over tunnels can be tens of KB/s: one zip + JSON
  results, never hundreds of loose WAVs.
