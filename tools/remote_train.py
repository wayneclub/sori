#!/usr/bin/env python3
"""Deprecated thin wrapper -> `sori train`. Logic lives in sori/ package.
Remote is chosen by hosts.train.kind=ssh in character.yaml."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
