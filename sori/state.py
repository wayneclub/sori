"""Explicit stage state machine, one state.json per character.

    dataset -> preprocessed -> trained -> swept -> auditioned -> approved

Each transition records stage, timestamp, inputs hash and outputs.
Commands check prerequisites and refuse out-of-order runs with a
message naming the missing stage and the command that produces it;
--force overrides (recorded as forced). Re-running an earlier stage
invalidates later stages (they are dropped, with a note), because
their inputs changed.
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

from .errors import StateError

STAGES = ["dataset", "preprocessed", "trained", "swept", "auditioned",
          "approved"]

# command -> stage it produces / stage it requires first
COMMAND_STAGE = {
    "capture": ("dataset", None),
    "import": ("dataset", None),
    "preprocess": ("preprocessed", "dataset"),
    "train": ("trained", "preprocessed"),
    "sweep": ("swept", "trained"),
    "audition": ("auditioned", "trained"),
    "approve": ("approved", "auditioned"),
    "generate": (None, "approved"),
}
NEXT_COMMAND = {
    None: "sori capture / sori import (build the dataset)",
    "dataset": "sori preprocess",
    "preprocessed": "sori train",
    "trained": "sori sweep, then sori audition",
    "swept": "sori audition",
    "auditioned": "listen, then sori approve (your ear decides)",
    "approved": "sori generate",
}


def hash_inputs(paths):
    """SHA256 over file contents (missing files hash as their name).
    Chunked: read_bytes() loaded whole inputs into memory."""
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        h.update(str(p).encode())
        h.update(b"\0")
        if p.is_file():
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


class State:
    def __init__(self, layout):
        self.layout = layout
        self.path = layout.state
        self.data = {"character": layout.root.name,
                     "stages": self._disk_stages()}

    def _disk_stages(self):
        if not self.path.is_file():
            return {}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}  # corrupt state: start fresh, re-verify
        if isinstance(loaded, dict) \
                and isinstance(loaded.get("stages"), dict):
            # keep only known stages with mapping values; a hand-
            # edited or corrupt state.json must not crash commands
            return {k: v for k, v in loaded["stages"].items()
                    if k in STAGES and isinstance(v, dict)}
        return {}

    @property
    def current(self):
        done = [s for s in STAGES if s in self.data["stages"]]
        return done[-1] if done else None

    def has(self, stage):
        return stage in self.data["stages"]

    def require(self, command, force=False):
        """Refuse out-of-order commands unless --force."""
        _, needed = COMMAND_STAGE[command]
        if needed and not self.has(needed) and not force:
            raise StateError(
                f"cannot run '{command}': stage '{needed}' is not done "
                f"for {self.data['character']} (current: "
                f"{self.current or 'nothing yet'}). Next step: "
                f"{NEXT_COMMAND[self.current]}. "
                f"Use --force only if you know the inputs are ready.")
        return bool(needed and not self.has(needed))

    def record(self, stage, inputs=(), outputs=(), forced=False, note=""):
        # merge stages recorded by another process since we loaded:
        # two concurrent CLI runs used to lose each other's stage
        # (last writer won the whole file)
        for k, v in self._disk_stages().items():
            self.data["stages"].setdefault(k, v)
        idx = STAGES.index(stage)
        dropped = [s for s in STAGES[idx + 1:] if s in self.data["stages"]]
        for s in dropped:
            del self.data["stages"][s]
        self.data["stages"][stage] = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "inputs_sha256": hash_inputs(inputs) if inputs else None,
            "outputs": [str(o) for o in outputs],
            "forced": forced,
            "note": note or (f"invalidated later stages: {dropped}"
                             if dropped else ""),
        }
        self.save()
        return dropped

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # unique tmp per process+thread: a shared state.json.tmp
        # let concurrent saves truncate/replace each other's file
        tmp = self.path.with_name(
            f".state.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(self.path)

    def summary(self):
        cur = self.current
        return {"character": self.data["character"], "stage": cur,
                "done": [s for s in STAGES if self.has(s)],
                "next": NEXT_COMMAND[cur]}
