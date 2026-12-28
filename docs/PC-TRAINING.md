# PC training, managed from sori

Training happens on your GPU PC; sori owns the code and the workflow.
The PC holds only: GPT-SoVITS checkout + venv + pretrained models
(setup once), the dataset zip (private), experiment logs and weights
(private). Everything else syncs from this repo.

## One-time PC setup

```bash
# on the PC (Windows + NVIDIA GPU, Python 3.11, Git, ffmpeg)
python setup/setup_pc.py --base C:/Users/YOU/voice-clone-train          # dry-run
python setup/setup_pc.py --base C:/Users/YOU/voice-clone-train --execute
```

Install order matters: CUDA torch first, GPT-SoVITS requirements second,
then re-assert CUDA torch — requirements can silently replace it with a
CPU build. Verify `torch.cuda.is_available()` before every training run;
a silent CPU fallback turns minutes into hours.

Reference timings (RTX 4060 Ti 16 GB, 600 clips): preprocess ~156 s,
s2 6 epochs ~688 s, s1 15 epochs ~448 s.

## Character config (stays local, never committed with real values)

```yaml
train_host: your-pc-ssh-alias        # e.g. a Tailscale hostname
train_user: YourWindowsUser
train_remote_dir: C:/Users/YOU/voice-clone-train
train_ssh_options: -o ProxyCommand=...   # optional tunnel options
```

## Train run (one command from your workstation)

```bash
python tools/remote_train.py --character mycharacter            # dry-run
python tools/remote_train.py --character mycharacter --execute
```

What it does:
1. Zips trimmed dataset + relative train list + reference clips,
   SHA256 printed and verified on the PC.
2. Syncs `train/pc_runner.py`, `train/pc_audition.py`,
   `pipeline/tts.py` and a generated `pc_config_<exp>.json` to the PC.
3. Runs stages over SSH: prepare → preprocess (text/HuBERT/SV/semantic)
   → s2 (6 epochs, checkpoints e2/e4/e6) → s1 (15 epochs, e5/e10/e15)
   → audition (A/B/C combos, Korean clause + whole, Chinese whole).
4. Pulls weights + stage status back; prints SHA256 of every weight.
   Back them up with `tools/backup.py` before anything else.

Experiment names are unique per run (`<character>600`, ...); old
experiments and weights are never overwritten, so any earlier version
stays available for A/B.

## Scoring without moving WAVs

Score on the PC, ship JSON only:

```bash
python pipeline/08_score.py --dir audition-<exp> \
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
