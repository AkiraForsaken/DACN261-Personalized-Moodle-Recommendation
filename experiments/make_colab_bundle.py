#!/usr/bin/env python3
"""Pack the data an experiment notebook needs into one zip for Google Colab.

The repository (code and notebooks) is public, so Colab clones it; data and
trained results are not in it. This script packs, for one part, every data
file the notebooks read, including the saved predictions of every trained
model, so Colab can show or recompute every result without training again.
Model checkpoints and pyKT caches are left out: no notebook needs them unless
it trains.

    part              notebooks   contents
    kt_benchmark      01-05, A1   EdNet-KT1 cohorts, benchmark runs (data/benchmarks),
                                  the synthetic English log and its prepared files
    real_learners     06          the EdNet-KT3 workspace (courses/ednet/2001)
    reference_course  07          the frozen reference course (courses/frozen/13, made by
                                  experiments/freeze_course.py): data, gate, replay, rules

Usage (repository root):
    .venv-kt/bin/python experiments/make_colab_bundle.py                 # all three parts
    .venv-kt/bin/python experiments/make_colab_bundle.py real_learners

Output: data/colab/<part>.zip (git-ignored), each with BUNDLE_MANIFEST.json
(sha256 of every file, the git commit it was built from). Upload the zips to
Google Drive as MyDrive/DACN261/<part>.zip; see experiments/COLAB.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "colab"
# Model weights stay out (the notebooks read saved predictions); train.log stays
# in: notebooks 04 and A1 read epoch counts and convergence curves from it.
SKIP_SUFFIXES = {".ckpt", ".pt", ".pth", ".pkl"}
SKIP_DIRS = {"__pycache__", "report"}

PARTS = {
    "kt_benchmark": {
        "notebooks": "01-05, A1",
        "include": [
            "data/external/ednet/ednet_manifest.json",
            "data/external/ednet/questions.csv",
            "data/external/ednet/kt1_events_*.csv",
            "data/benchmarks",
            "data/raw/english_learning_events.csv",
            "data/processed",
            "knowledge_tracing/artifacts/tuning/tuning_results.csv",
            "knowledge_tracing/artifacts/evaluation/test_comparison.csv",
        ],
    },
    "real_learners": {
        "notebooks": "06",
        "include": ["courses/ednet/2001", "courses/ednet/2005"],
    },
    "reference_course": {
        "notebooks": "07",
        "include": [
            "courses/frozen/13/course.json",
            "courses/frozen/13/data",
            "courses/frozen/13/knowledge",
            "courses/frozen/13/kt",
            "courses/frozen/13/evaluation",
            "courses/frozen/13/recommendations",
        ],
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def files_of(part: str) -> list[Path]:
    tracked = set(git("ls-files").splitlines())
    found: set[Path] = set()
    for pattern in PARTS[part]["include"]:
        matches = sorted(ROOT.glob(pattern))
        if not matches:
            sys.exit(f"ERROR: {pattern} not found; this part cannot be built here")
        for match in matches:
            candidates = [match] if match.is_file() else sorted(match.rglob("*"))
            for path in candidates:
                rel = path.relative_to(ROOT)
                if (path.is_file() and path.suffix not in SKIP_SUFFIXES
                        and not SKIP_DIRS & set(rel.parts) and not rel.name.startswith("_backup")
                        and rel.as_posix() not in tracked):
                    found.add(rel)
    return sorted(found)


def build(part: str) -> Path:
    files = files_of(part)
    manifest = {
        "part": part,
        "notebooks": PARTS[part]["notebooks"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "HEAD"),
        "sha256": {rel.as_posix(): sha256(ROOT / rel) for rel in files},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{part}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in files:
            zf.write(ROOT / rel, rel.as_posix())
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2))
    raw = sum((ROOT / rel).stat().st_size for rel in files) / 1e6
    print(f"{out.relative_to(ROOT)}: {len(files)} files, {raw:.0f} MB -> {out.stat().st_size / 1e6:.0f} MB zipped")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", help=f"which parts to build: {', '.join(PARTS)} (default: all)")
    args = ap.parse_args()
    unknown = [p for p in args.parts if p not in PARTS]
    if unknown:
        ap.error(f"unknown part(s) {unknown}; choose from {list(PARTS)}")
    for part in args.parts or PARTS:
        build(part)
    print("Upload each zip to Google Drive as MyDrive/DACN261/<part>.zip (experiments/COLAB.md).")


if __name__ == "__main__":
    main()
