# Lessons (measured, not guessed)

## Sentence splitting: cut5, never cut1
cut1 generates the whole sentence as one chunk and compresses
inter-sentence pauses; speech sounds rushed even at equal total
duration. cut5 (punctuation splitting) restored near-original pacing
without any speed factor. Diagnose pacing by cause; do not mask with
a slow-speed render.

## Clause assembly is language-specific
Korean: generate clause by clause, trim edges, join with fixed
0.30 s pause -> natural, articulation near original.
Chinese: comma clauses get sentence-final intonation and seams sound
fake -> generate whole-sentence. Chinese also improves clearly with
a Chinese reference clip instead of a Korean one (cosine 0.887 vs
0.856 in our case).

## Short clips teach compressed articulation
A dataset of ~2.7 s clips produced rushed word segments with long
pauses (silence ratio 35% vs original 27%). Long 4-6 s sentences +
silence trimming (head 0.05 / tail 0.10 / internal cap 0.35 s)
improved timbre and pitch; articulation improved from +21% to ~+13%.

## s1 token under-generation is the remaining ceiling
Training articulation (7.69 cps), reference (7.77) and original
(7.76) agree, and s1 epoch barely changes speed. Inference generates
~13-16% fewer semantic tokens than needed. Parameter sweeps plateau;
next levers are s1 training variants or real human recordings mixed
in (breath/irregular pauses TTS data cannot teach).

## Error parsing: never substring-match status codes
A capture script matched "402" inside the output filename
`clip_402.wav` and reported false "402 insufficient credit" stops.
Parse only non-zero exits with an explicit HTTP status pattern, and
scrub paths/filenames first. (sori/dataset.py implements this.)

## Architecture and process
- Train on GPU, generate locally on CPU; do not make daily generation
  depend on the training machine or a hosted API quota.
- Verify GPU is actually used after install (silent CPU fallback).
- Back up dataset + weights in duplicate with checksums; verify.
- Audition same fixed sentences, one variable at a time; user
  approves by ear before switching; never promise identical likeness.
- Weights/audio/keys never in git. Share method, not the voice.
