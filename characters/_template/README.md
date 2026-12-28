# Character template

Copy to `characters/<name>/`. Layout inside your copy:

```
config.yaml      # paths, training/generation/audition settings
sentences.txt    # capture list (lang|tag|sentence)
data/wav/        # captured/imported clips (gitignored)
data/train.list  # path|character|lang|exact transcript
data/ref-ko.wav  # clean 5-10 s reference, kept out of training list
data-trim/       # stage 03 derived dataset (gitignored)
weights/         # trained checkpoints (gitignored, back up privately)
audition/        # fixed-sentence renders + metrics (gitignored)
backup/          # checksummed duplicate of data + weights
```

One character per folder. Never mix characters in a dataset.
