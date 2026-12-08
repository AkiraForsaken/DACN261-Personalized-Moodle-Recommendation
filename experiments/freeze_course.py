"""Freeze a Moodle course workspace for the offline experiments.

The live workspace ``courses/local/<id>/`` is rewritten whenever Moodle asks
for a refresh (a quiz submission, a demonstration with "Log in as", the nightly
run), so an experiment that reads it directly changes with every click. This
command copies what the experiments read into ``courses/<to-site>/<id>/`` once,
and the experiment notebooks read that copy:

* ``data/``: the collected course export, **simulated learners only**. Real
  accounts on a development site are developer test accounts; the promotion
  gate already trains on one population only, and now the replay does too.
* ``kt/`` and ``knowledge/``: the trained models, their saved predictions and
  the promotion decision, unchanged.

The copy is marked ``offline_only``, so the Moodle bundle refuses it and it can
never be imported into Moodle.

    .venv-kt/bin/python -m experiments.freeze_course --course 13
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COPIED_DIRS = ("kt", "knowledge")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(course: int, from_site: str = "local", to_site: str = "frozen") -> Path:
    source = ROOT / "courses" / from_site / str(course)
    target = ROOT / "courses" / to_site / str(course)
    if not (source / "knowledge" / "active_model.json").is_file():
        raise SystemExit(f"{source} has no promotion decision; run knowledge-engine.py train first")
    if from_site == to_site or source.resolve() == target.resolve():
        raise SystemExit("--to-site must differ from --from-site: the copy replaces its target")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    roster = pd.read_csv(source / "data" / "learner_roster.csv", dtype={"learner_id": str})
    simulated = set(roster.loc[roster["is_simulated"].eq(1), "learner_id"])
    excluded = sorted(set(roster["learner_id"]) - simulated)
    (target / "data").mkdir()
    rows = {}
    for path in sorted((source / "data").iterdir()):
        if path.suffix == ".csv":
            frame = pd.read_csv(path, low_memory=False, dtype={"learner_id": str})
            if "learner_id" in frame.columns:
                kept = frame[frame["learner_id"].isin(simulated)]
                rows[path.name] = {"kept": len(kept), "dropped": len(frame) - len(kept)}
                kept.to_csv(target / "data" / path.name, index=False)
                continue
        if path.is_file():
            shutil.copy2(path, target / "data" / path.name)
    for name in COPIED_DIRS:
        shutil.copytree(source / name, target / name)
    # The knowledge states of the live workspace also hold the real accounts
    # (kt/ is trained on one population and keeps its own learner indices).
    for name in ("knowledge",):
        for path in sorted((target / name).rglob("*.csv")):
            header = pd.read_csv(path, nrows=0)
            if "learner_id" not in header.columns:
                continue
            frame = pd.read_csv(path, low_memory=False, dtype={"learner_id": str})
            kept = frame[frame["learner_id"].isin(simulated)]
            rows[str(path.relative_to(target))] = {"kept": len(kept), "dropped": len(frame) - len(kept)}
            kept.to_csv(path, index=False)
    simulation_file = target / "data" / "simulation_manifest.json"
    if simulation_file.is_file():
        simulation = json.loads(simulation_file.read_text())
        simulation.update(cohort="simulated", real_learners=0)
        simulation_file.write_text(json.dumps(simulation, indent=2) + "\n")

    manifest_file = target / "data" / "collection_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    frozen = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen_from": f"courses/{from_site}/{course}",
        "learners_kept": "simulated only",
        "excluded_real_learners": len(excluded),
        "rows": rows,
        "question_answer_events_sha256": _sha256(target / "data" / "question_answer_events.csv"),
    }
    manifest.update(offline_only=True, frozen=frozen)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")

    course_json = json.loads((source / "course.json").read_text())
    course_json.update(site=to_site, offline_only=True, built_by="experiments.freeze_course",
                       frozen_from=frozen["frozen_from"], frozen_at=frozen["frozen_at"])
    (target / "course.json").write_text(json.dumps(course_json, indent=2) + "\n")
    print(f"{target.relative_to(ROOT)}: simulated learners {len(simulated)}, "
          f"excluded real accounts {len(excluded)}, answers "
          f"{rows['question_answer_events.csv']['kept']} (dropped "
          f"{rows['question_answer_events.csv']['dropped']})")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--course", type=int, required=True)
    ap.add_argument("--from-site", default="local")
    ap.add_argument("--to-site", default="frozen")
    args = ap.parse_args()
    freeze(args.course, args.from_site, args.to_site)


if __name__ == "__main__":
    main()
