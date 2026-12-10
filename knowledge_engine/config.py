"""Paths and tunable settings for the knowledge engine.

Every number below is a documented configuration choice. None is calibrated on
learner data, and the thesis must not present them as empirically optimised.
"""

from pathlib import Path

from course_workspace import REAL_POPULATION, SIMULATED_POPULATION  # noqa: F401 (re-exported)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Course data, knowledge states, the active-model record and the course's deep
# model all live in the course workspace (see course_workspace): the command
# line resolves them from --course. Offline simulation is not a Moodle course
# and keeps a project-level default.
DEFAULT_SIMULATED_DIR = PROJECT_ROOT / "data" / "simulated"

STATE_FILE_NAME = "learner_kc_state.csv"
MANIFEST_FILE_NAME = "knowledge_state_manifest.json"
SIMULATION_MANIFEST_NAME = "simulation_manifest.json"
# Attempt-plan manifest written by `moodle_setup simulate-learners`.
PLAN_MANIFEST_NAME = "simulation_plan_manifest.json"

# Shared with every package: course_workspace defines the population names.
MOODLE_POPULATION = REAL_POPULATION
# Label of a cohort (never of a learner) that holds both populations.
MIXED_COHORT = "mixed"

# The deep KT toolkit keeps every non-benchmark dataset under this name.
DEEP_DATASET_NAME = "moodle_kt"

# --- cold start: item-level BKT parameters (fixed, uncalibrated) ------------
# One observation is one graded answer to one question of the KC.
BKT_P_INIT = 0.30  # prior probability the KC is already known
BKT_P_LEARN = 0.10  # probability of learning between two answers on the KC
BKT_P_SLIP = 0.10  # P(wrong | known)
BKT_P_GUESS = 0.25  # P(right | not known); about one in four options
BKT_P_FORGET = 0.0  # classic BKT: no forgetting

# --- training: when is there enough data to fit BKT and train a deep model? -
MIN_LEARNERS_WITH_ANSWERS = 100
MIN_ANSWER_EVENTS = 5_000
MIN_ANSWERS_PER_KC = 20
MIN_KC_COVERAGE = 0.80  # share of catalog KCs reaching MIN_ANSWERS_PER_KC

# --- promotion gate ----------------------------------------------------------
# The deep model must beat fitted BKT and the logistic baseline, each with a
# paired-bootstrap interval above zero (phase.py).
GATE_BOOTSTRAP_REPS = 1000

# Evidence tiers, shared with the deep-model export: none / low / moderate / high.
EVIDENCE_TIER_BINS = [-1, 0, 2, 5, float("inf")]
EVIDENCE_TIER_LABELS = ["none", "low", "moderate", "high"]
