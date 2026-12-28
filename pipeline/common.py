"""Deprecated re-export; use sori.config / sori.audio."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sori.audio import *  # noqa: F401,F403
from sori.audio import (FRAME, SR, articulation_cps, f0_stats, frame_silence,
                        is_valid_clip, probe, read_train_list, silence_ratio,
                        write_train_list)
from sori.config import ROOT, character_dir

def load_config(name):
    from sori.config import load_character
    cfg, layout = load_character(name)
    cfg["_dir"] = str(layout.root)
    return cfg
