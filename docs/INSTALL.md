# Install

## Pipeline utilities (any OS)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install .               # sori core (numpy + scipy); provides `sori`
# (from a source checkout, `pip install -e .` also works and keeps
# characters/ in the checkout; a plain install puts characters/
# under the directory you run sori from -- your workspace -- or
# under $SORI_HOME when set. Character data never lives in
# site-packages.)
pip install '.[metrics]'    # + metrics extras (librosa etc.),
                            # from the checkout directory
pip install '.[import]'     # yt-dlp / faster-whisper / demucs
# ffmpeg + ffprobe on PATH
```

## Training machine (Windows + NVIDIA GPU, known working)
Automated: `sori setup-pc --base <workdir> --execute`
(dry-run by default). Manual equivalent:
- Python 3.11/3.12 (proven combo) or 3.14 (verified 2026-12-30,
  see below), Git, ffmpeg.
- Clone GPT-SoVITS (official repo), create venv, install its
  requirements with CUDA torch matching the venv Python
  (`sori setup-pc` picks the pin): 3.11/3.12 ->
  `torch==2.7.1+cu126`; 3.14 -> `torch==2.11.0+cu128` (2.7.1 has no
  3.14 wheels). `transformers==4.57.6`. Verify
  `torch.cuda.is_available()` and the GPU name before training.
- Python 3.14 caveats (measured): install GPT-SoVITS requirements in
  small segmented batches with liveness checks, never one bulk pip
  run (it wedged the training PC twice); `gradio<5` (pillow pin has
  no 3.14 wheel; UI only) and `pydantic<=2.10.6` (source build
  fails; newer pydantic works) do not install; funasr pulls
  numpy>=2 and umap-learn 0.6, so re-pin `numpy<2` +
  `umap-learn==0.5.12` afterwards.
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
