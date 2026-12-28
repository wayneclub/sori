# Install

## Pipeline utilities (any OS)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# ffmpeg + ffprobe on PATH
```

## Training machine (Windows + NVIDIA GPU, known working)
Automated: `python setup/setup_pc.py --base <workdir> --execute`
(dry-run by default). Manual equivalent:
- Python 3.11, Git, ffmpeg.
- Clone GPT-SoVITS (official repo), create venv, install its
  requirements with CUDA torch: `torch==2.7.1+cu126`,
  `transformers==4.57.6`. Verify `torch.cuda.is_available()` and the
  GPU name before training.
- Download official pretrained models only: v2ProPlus (+ speaker
  verification, HuBERT, RoBERTa). No community voice models.
- Set `PYTHONUTF8=1` (quoted: `set "PYTHONUTF8=1"`) to avoid cp950
  encoding failures on Windows.
- Detached processes over SSH die with the session unless launched
  via WMI `Win32_Process.Create`.
- Reference timings (RTX 4060 Ti 16 GB, 600 clips): preprocess
  ~156 s, s2 6 epochs ~688 s, s1 15 epochs ~448 s.

## Generation machine (Linux CPU)
- Python 3.12, `torch==2.7.1+cpu`, GPT-SoVITS checkout + weights +
  reference clips copied over (private transfer, checksums verified).
- Measured: load 17-19 s, warm short line ~20 s, peak ~5 GB RAM.
  Keep the model resident if latency matters.

## Colab alternative
A T4 is enough for training; upload only your own dataset zip
(no keys, no reference IDs in the package), train, download weights.
Delete the runtime data afterwards.
