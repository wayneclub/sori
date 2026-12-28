#!/usr/bin/env python3
"""Deprecated wrapper -> sori.pcrunner (synced to PC as sori/ package)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.pcrunner import main
if __name__ == "__main__":
    raise SystemExit(main())
