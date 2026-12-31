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
- Speech rate (chars per total second, pauses included) error
  <= 5% ideal (`metrics.speech_rate_error_pct_max`). The two rates
  are a pair: articulation can look right while pauses inflate, and
  speech rate can look right while words rush behind long pauses.
  Score/sweep/audition report both, plus voiced/pause seconds.
- Silence ratio within ~5 points of the original.
- Naturalness proxy near original: F0 width (semitones p10-p90) is
  what `naturalness` computes; contour smoothness, pause placement
  and sentence-final lengthening/decay are judged by ear. Flat F0,
  uniform pauses, abrupt endings = robotic, reject even if cosine
  is high.
- The `metrics:` targets in character.yaml are the acceptance bar
  to compare reported values against; sweep/audition/status report
  the numbers, they do not auto-approve or auto-reject.

## What to measure per variant

Duration, voiced/pause seconds, silence ratio, articulation cps,
speech-rate cps, F0 median/p10/p90, cosine vs original, naturalness
proxies. Rates use the clip's own sample rate and dtype (float/int32
and non-32 kHz WAVs score correctly). Total duration alone lies:
a render can match total length while rushing words and inflating
pauses. Always split speech time from silence time.

## Sweep discipline

- Grid checkpoints x temperature x top_k x seed; rank by composite
  objective with constraints; report the Pareto front.
- Seed effect is large (0.03-0.05 cosine). Single-sentence optima
  overfit; validate top configs on held-out sentences + other
  language before deciding.
- Record the winning combination with measured numbers.
