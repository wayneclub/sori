#!/usr/bin/env python3
"""Deprecated thin wrapper -> `sori preprocess`. Logic lives in sori/ package.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["preprocess", *sys.argv[1:]]))
