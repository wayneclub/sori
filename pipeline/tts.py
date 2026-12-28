"""Deprecated re-export; use sori.tts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.tts import *  # noqa: F401,F403
