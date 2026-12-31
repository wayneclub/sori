# Character template

Prefer: `sori init-character <name>` (creates this layout + registry
entry). Manual copy of this folder also works (rename
`sentences.example.txt` to `sentences.txt`).

```
character.yaml     # single config schema (paths/hosts/refs/training/...)
sentences.txt      # capture list (lang|tag|sentence)
refs/              # clean 5-10 s reference clips per language
data/raw/wav/      # captured/imported clips (gitignored)
data/raw/train.list        # capture list
data/raw/train-import.list # import list (preprocess merges both)
data/raw/import-work/      # import scratch; rejected/ = other speakers
data/raw/transcripts.todo.txt  # imported clips awaiting transcripts
data/trim/wav/     # preprocessed derived set (gitignored)
data/trim/train.list
weights/           # trained checkpoints (gitignored, back up privately)
audition/          # fixed-sentence renders + originals (gitignored)
reports/           # metrics/sweep/trim JSON
backup/            # checksummed duplicate of data + weights
state.json         # stage state machine (dataset->...->approved)
```

One character per folder. Never mix characters in a dataset.
