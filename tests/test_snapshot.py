"""Unit tests for shared snapshot provenance and population helpers."""

import hashlib
import json

import pandas as pd
import pytest

from course_workspace import REAL_POPULATION, SIMULATED_POPULATION
from course_workspace.snapshot import (
    MIXED_COHORT,
    ROSTER_FILE,
    SIMULATION_MANIFEST_NAME,
    cohort_label,
    detect_population,
    load_roster_populations,
    roster_populations,
    sha256_file,
)


def test_sha256_file_matches_hashlib(tmp_path):
    target = tmp_path / "sample.bin"
    payload = b"microlearning-snapshot-check" * 200
    target.write_bytes(payload)
    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_detect_population_uses_simulation_manifest(tmp_path):
    assert detect_population(tmp_path) == REAL_POPULATION
    (tmp_path / SIMULATION_MANIFEST_NAME).write_text(json.dumps({"seed": 1}), encoding="utf-8")
    assert detect_population(tmp_path) == SIMULATED_POPULATION


def test_roster_populations_validates_flags_and_conflicts(tmp_path):
    roster = pd.DataFrame([
        {"learner_id": 7, "is_simulated": 0},
        {"learner_id": 8, "is_simulated": 1},
    ])
    assert roster_populations(roster) == {"7": REAL_POPULATION, "8": SIMULATED_POPULATION}

    assert roster_populations(pd.DataFrame([{"learner_id": 7}])) == {}
    assert roster_populations(pd.DataFrame()) == {}

    bad_flag = pd.DataFrame([{"learner_id": 7, "is_simulated": 2}])
    with pytest.raises(ValueError, match="0 or 1"):
        roster_populations(bad_flag)

    conflicting = pd.DataFrame([
        {"learner_id": 7, "is_simulated": 0},
        {"learner_id": 7, "is_simulated": 1},
    ])
    with pytest.raises(ValueError, match="both simulated and real"):
        roster_populations(conflicting)

    roster_path = tmp_path / ROSTER_FILE
    roster.to_csv(roster_path, index=False)
    assert load_roster_populations(tmp_path) == {"7": REAL_POPULATION, "8": SIMULATED_POPULATION}


@pytest.mark.parametrize(
    "missing_id",
    [None, float("nan"), pd.NA, "", "   "],
)
def test_roster_populations_rejects_missing_or_blank_learner_id(missing_id):
    roster = pd.DataFrame([
        {"learner_id": 7, "is_simulated": 0},
        {"learner_id": missing_id, "is_simulated": 1},
    ])
    with pytest.raises(ValueError, match="learner_id"):
        roster_populations(roster)


def test_roster_populations_rejects_missing_id_from_csv_string_dtype(tmp_path):
    roster_path = tmp_path / ROSTER_FILE
    roster_path.write_text("learner_id,is_simulated\n7,0\n,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learner_id"):
        load_roster_populations(tmp_path)


def test_cohort_label():
    assert cohort_label([]) is None
    assert cohort_label([REAL_POPULATION, REAL_POPULATION]) == REAL_POPULATION
    assert cohort_label([REAL_POPULATION, SIMULATED_POPULATION]) == MIXED_COHORT
