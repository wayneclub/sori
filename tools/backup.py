#!/usr/bin/env python3
"""Checksum backup for datasets and weights (private, never in git).

  python tools/backup.py create --src characters/x/data3 \
      --dst characters/x/backup/data3-2026-01-01
  python tools/backup.py verify --dir characters/x/backup/data3-2026-01-01

create copies files and writes SHA256SUMS.txt; verify re-hashes and
reports every mismatch. Two copies + verified checksums before any
training run or voice switch -- weights are irreplaceable once the
source TTS quota is gone.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def create(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"destination not empty: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            entries.append((sha256(target), str(rel)))
    (dst / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {rel}\n" for h, rel in entries), encoding="utf-8")
    print(f"backed up {len(entries)} files -> {dst}")
    return verify(dst)


def verify(directory):
    directory = Path(directory)
    sums = directory / "SHA256SUMS.txt"
    if not sums.exists():
        raise SystemExit(f"no SHA256SUMS.txt in {directory}")
    bad = []
    total = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        expected, rel = line.split("  ", 1)
        p = directory / rel
        if not p.exists() or sha256(p) != expected:
            bad.append(rel)
    print(f"verify {directory}: {total - len(bad)}/{total} OK")
    for rel in bad:
        print("  MISMATCH", rel)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--src", required=True)
    c.add_argument("--dst", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--dir", required=True)
    args = ap.parse_args()
    if args.cmd == "create":
        return create(args.src, args.dst)
    return verify(args.dir)


if __name__ == "__main__":
    raise SystemExit(main())
