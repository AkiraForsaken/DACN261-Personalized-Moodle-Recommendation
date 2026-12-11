"""Run the experiment notebooks locally or on Google Colab, the same way.

Each notebook's first cell finds the repository (on Colab it clones the public
repository first) and calls ``setup(ROOT, "<data part>")``:

* on Colab it mounts Google Drive and unpacks ``MyDrive/DACN261/<part>.zip``
  into the clone, once per session. The zips hold data only (no code) and are
  built locally by ``experiments/make_colab_bundle.py``; nothing is trained
  again, because trained models' predictions are in them;
* everywhere it prints where the notebook ran: machine, Python and library
  versions, GPU, the code's git commit, and the data bundle with its checksum.
  That cell output is the record of the run.

``save_to_drive(folder)`` zips a folder to ``MyDrive/DACN261/outputs/`` so
that what a Colab session wrote (for example a GPU training run) survives the
session.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/DACN261")
PARTS = {
    "kt_benchmark": "notebooks 01-05 and A1",
    "real_learners": "notebook 06",
    "reference_course": "notebook 07",
}
MARKER = ".colab_bundle_{}.json"


def in_colab() -> bool:
    return "google.colab" in sys.modules


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _mount_drive() -> None:
    from google.colab import drive  # type: ignore

    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")


def _unpack(root: Path, part: str) -> dict:
    """Unpack MyDrive/DACN261/<part>.zip into the repository (once per session)."""
    marker = root / MARKER.format(part)
    _mount_drive()
    bundle = DRIVE_DIR / f"{part}.zip"
    if marker.is_file() and bundle.is_file():
        record = json.loads(marker.read_text())
        # Unpacked already, unless a newer zip was uploaded since.
        if record.get("bundle_bytes") == bundle.stat().st_size and record.get("bundle_mtime") == int(bundle.stat().st_mtime):
            return record
    if not bundle.is_file():
        raise SystemExit(
            f"{bundle} not found. Build it locally with "
            f"`python experiments/make_colab_bundle.py {part}` and upload it to "
            "MyDrive/DACN261/ (see experiments/COLAB.md)."
        )
    print(f"Unpacking {bundle.name} ({bundle.stat().st_size / 1e6:.0f} MB) ...", flush=True)
    with zipfile.ZipFile(bundle) as zf:
        manifest = json.loads(zf.read("BUNDLE_MANIFEST.json"))
        for info in zf.infolist():
            if info.filename == "BUNDLE_MANIFEST.json":
                continue
            path = zf.extract(info, root)
            # Keep the original times: the training runner compares them.
            mtime = time.mktime(info.date_time + (0, 0, -1))
            os.utime(path, (mtime, mtime))
    record = {
        "bundle": bundle.name,
        "bundle_sha256": _sha256(bundle),
        "bundle_bytes": bundle.stat().st_size,
        "bundle_mtime": int(bundle.stat().st_mtime),
        "built_utc": manifest.get("created_utc"),
        "built_from_commit": manifest.get("git_head"),
        "files": len(manifest.get("sha256", {})),
    }
    marker.write_text(json.dumps(record, indent=2))
    return record


def _gpu() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def _versions(*packages: str) -> str:
    parts = []
    for name in packages:
        try:
            parts.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            pass
    return ", ".join(parts)


def setup(root: Path, part: str) -> dict:
    """Prepare the data for ``part`` (on Colab) and print where this run happens."""
    if part not in PARTS:
        raise ValueError(f"unknown data part {part!r}; one of {sorted(PARTS)}")
    root = Path(root).resolve()
    os.chdir(root)
    data = _unpack(root, part) if in_colab() else {"bundle": "none: local data folders"}
    commit = _git(root, "rev-parse", "--short", "HEAD") or "unknown"
    dirty = bool(_git(root, "status", "--porcelain", "--", "experiments", "knowledge_engine",
                      "knowledge_tracing", "learner_model", "recommender"))
    env = {
        "ran on": "Google Colab" if in_colab() else f"local machine ({platform.system()})",
        "python": platform.python_version(),
        "libraries": _versions("numpy", "pandas", "scikit-learn", "matplotlib", "torch",
                               "pykt-toolkit"),
        "GPU": _gpu(),
        "code (git commit)": commit + (" + uncommitted changes" if dirty else ""),
        "data": data,
    }
    for key, value in env.items():
        print(f"{key:>18}: {value}")
    return env


def ensure_pykt() -> None:
    """On Colab, install the pinned pyKT before anything is retrained (it is not preinstalled)."""
    if not in_colab():
        return
    try:
        version("pykt-toolkit")
    except PackageNotFoundError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pykt-toolkit==0.0.38"], check=True)


def save_to_drive(folder: str | Path, name: str | None = None) -> Path | None:
    """Zip a folder of the repository to MyDrive/DACN261/outputs/ (Colab only)."""
    if not in_colab():
        print("Not on Colab: nothing to save.")
        return None
    _mount_drive()
    folder = Path(folder)
    # Names inside the zip are relative to the repository (or to the folder's parent).
    base = Path.cwd().resolve()
    if not folder.resolve().is_relative_to(base):
        base = folder.resolve().parent
    target = DRIVE_DIR / "outputs" / f"{name or folder.name}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.resolve().relative_to(base).as_posix())
    print(f"Saved {folder} to {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return target


def unassign_runtime(delay_seconds: int = 5, enabled: bool = True) -> bool:
    """Release the Google Colab runtime so compute units are not wasted after Run All.

    No-op outside Google Colab (or when ``enabled=False``). Waits briefly and
    flushes I/O so Drive writes and cell outputs finish syncing first.
    """
    if not enabled or not in_colab():
        return False
    print(f"Run complete — releasing Google Colab runtime in {delay_seconds}s ...", flush=True)
    try:
        os.sync()
    except OSError:
        pass
    if delay_seconds > 0:
        time.sleep(delay_seconds)
    from google.colab import runtime  # type: ignore

    runtime.unassign()
    return True
