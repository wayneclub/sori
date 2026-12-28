#!/usr/bin/env python3
"""Deprecated wrapper -> sori.setup_env download (python -m sori.setup_env)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.setup_env import main
if __name__ == "__main__":
    raise SystemExit(main())
