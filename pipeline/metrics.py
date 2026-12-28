"""Deprecated re-export; use sori.metrics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.metrics import *  # noqa: F401,F403
