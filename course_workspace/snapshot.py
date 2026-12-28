"""Shared snapshot provenance and learner-population helpers.

Every pipeline stage after collection enforces the separation between real
Moodle learners (``moodle_collector``) and simulated learners (``simulated``),
and hashes collector files to bind profiles, recommendations and trained models
to one export.
"""

import hashlib
from pathlib import Path

import pandas as pd

from . import REAL_POPULATION, SIMULATED_POPULATION

MOODLE_POPULATION = REAL_POPULATION
MIXED_COHORT = "mixed"
ROSTER_FILE = "learner_roster.csv"
SIMULATION_MANIFEST_NAME = "simulation_manifest.json"


def sha256_file(path):
    """Return the hex-encoded SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_population(data_dir):
    """Fallback population for a learner the roster does not label.

    A directory holding ``simulation_manifest.json`` contains simulated
    learners, so unlabelled learners there are never reported as real Moodle
    data. Learners explicitly labelled by the roster take precedence.
    """
    if (Path(data_dir) / SIMULATION_MANIFEST_NAME).is_file():
        return SIMULATED_POPULATION
    return MOODLE_POPULATION


def roster_populations(roster, source="Learner roster"):
    """Return ``{learner_id: population}`` from ``roster['is_simulated']``.

    An export without the ``is_simulated`` column labels nobody and callers
    fall back to ``detect_population``. Any row with a non-binary value or a
    conflicting label for the same ``learner_id`` raises ``ValueError``.
    """
    if roster.empty or not {"learner_id", "is_simulated"} <= set(roster.columns):
        return {}
    flags = pd.to_numeric(roster["is_simulated"], errors="coerce")
    if flags.isna().any() or not flags.isin([0, 1]).all():
        raise ValueError(f"{source}: is_simulated must be 0 or 1 on every row")
    labels = flags.map({1: SIMULATED_POPULATION, 0: MOODLE_POPULATION})
    raw_ids = roster["learner_id"]
    if raw_ids.isna().any():
        raise ValueError(f"{source}: learner_id must not be missing")
    learner_ids = raw_ids.astype(str)
    if learner_ids.str.strip().eq("").any():
        raise ValueError(f"{source}: learner_id must not be blank")
    conflicting = (
        pd.DataFrame({"learner_id": learner_ids, "p": labels})
        .groupby("learner_id")["p"]
        .nunique()
        .gt(1)
    )
    if conflicting.any():
        raise ValueError(
            f"{source}: a learner is listed as both simulated and real: "
            f"{sorted(conflicting[conflicting].index)[:10]}"
        )
    return dict(zip(learner_ids, labels))


def load_roster_populations(data_dir):
    """Load ``{learner_id: population}`` from ``data_dir/learner_roster.csv``."""
    path = Path(data_dir) / ROSTER_FILE
    if not path.is_file():
        return {}
    roster = pd.read_csv(path, dtype={"learner_id": "string"})
    return roster_populations(roster, source=str(path))


def cohort_label(populations):
    """Return the single population name, ``'mixed'`` for >1 distinct, else None."""
    distinct = sorted(set(populations))
    if len(distinct) > 1:
        return MIXED_COHORT
    return distinct[0] if distinct else None
