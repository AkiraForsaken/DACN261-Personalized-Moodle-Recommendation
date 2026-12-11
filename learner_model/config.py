"""Configuration for the learner-model build."""

from pathlib import Path

from course_workspace import REAL_POPULATION, SIMULATED_POPULATION  # noqa: F401 (re-exported)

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

# These are auditable screening thresholds, not calibrated mastery cutoffs.
LOW_PREDICTED_CORRECTNESS = 0.60
# Used by knowledge_levels.py as the "strong" cutoff once a learner has at
# least MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN direct answers (not used by
# weak-area screening, and never promotes fewer attempts to "strong").
HIGH_PREDICTED_CORRECTNESS = 0.80
MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN = 3
# Written to build_manifest.json and read by the recommender as the fallback
# cutoff for selecting weak KCs of a failed quiz.
LOW_OBSERVED_ACCURACY = 0.60
# Retained for compatibility; knowledge_levels.py uses HIGH_PREDICTED_CORRECTNESS
# over KT predicted_correctness (falling back to observed_accuracy).
STRONG_OBSERVED_ACCURACY = 0.80
