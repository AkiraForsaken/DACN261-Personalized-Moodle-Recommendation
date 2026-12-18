"""Configuration for the learner-model build."""

from pathlib import Path

from course_workspace import REAL_POPULATION, SIMULATED_POPULATION  # noqa: F401 (re-exported)
from course_workspace.policy import (
    HIGH_PREDICTED_CORRECTNESS,
    LOW_OBSERVED_ACCURACY,
    LOW_PREDICTED_CORRECTNESS,
    MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN,
    STRONG_OBSERVED_ACCURACY,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Inputs and outputs live in the course workspace (see course_workspace): the
# collector export (data/), the knowledge engine's learner_kc_state.csv (the
# only knowledge input; no benchmark dataset or benchmark learner state is
# ever read here), and this package's output (learner_model/).

KC_CATALOG_FILE = "kc_catalog.csv"
KC_TOPIC_MAP_FILE = "kc_topic_map.csv"
ROSTER_FILE = "learner_roster.csv"
# Present when the data directory contains simulated learners. Which learner
# is simulated is the roster's `is_simulated` column; the manifest alone only
# decides the label of learners the roster does not label.
SIMULATION_MANIFEST_NAME = "simulation_manifest.json"
# Shared with every package: course_workspace defines the population names.
MOODLE_POPULATION = REAL_POPULATION
# Label of a cohort (never of a learner) that holds both populations.
MIXED_COHORT = "mixed"

PROFILE_SCHEMA_VERSION = "2.0.0"
UNVERSIONED_MAPPING = "unversioned"

# Canonical threshold values live in course_workspace.policy; imported here
# so callers and sensitivity sweeps can override module attributes per build.
