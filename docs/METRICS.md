# Metrics and acceptance

Objective metrics guide tuning; the user's ear approves. Natural,
human-sounding speech is the standard -- metrics are proxies.

## Speaker-embedding cosine is not a percentage

ERes2NetV2 cosine against a fixed original, same voice, measured:

- Genuine clips, different sentences: median ~0.82, p90 ~0.86,
  max ~0.89 (Korean sample). Reference clip vs original: 0.883.
- A clone speaking the exact audition sentence can exceed that
  baseline (0.90+) partly because content matches.

So "0.95 similarity" is above the metric's same-voice cross-sentence
baseline. Calibrated targets instead:

- Multi-sentence average cosine >= 0.90 (held-out sentences).
- F0 median error <= 5%.
- Articulation rate (chars per voiced second) error <= 5% ideal;
  parameter tuning alone plateaued around +13% in our case.
- Silence ratio within ~5 points of the original.
- Naturalness proxies near original: F0 width (semitones), contour
  smoothness, pause placement, sentence-final lengthening/decay.
  Flat F0, uniform pauses, abrupt endings = robotic, reject even if
  cosine is high.

## What to measure per variant

Duration, silence ratio, articulation cps, F0 median/p10/p90,
cosine vs original, naturalness proxies. Total duration alone lies:
a render can match total length while rushing words and inflating
pauses. Always split speech time from silence time.

## Sweep discipline

- Grid checkpoints x temperature x top_k x seed; rank by composite
  objective with constraints; report the Pareto front.
- Seed effect is large (0.03-0.05 cosine). Single-sentence optima
  overfit; validate top configs on held-out sentences + other
  language before deciding.
- Record the winning combination with measured numbers.
