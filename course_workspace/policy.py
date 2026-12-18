"""Canonical screening and queue-layout policy defaults shared across packages.

Every threshold and slot cap here is an explicit, auditable design choice ---
not calibrated on learner outcome data. Defining them once ensures that the
learner model's weak-area screening, the knowledge-level display bands and the
recommender's remediation/challenge rules stay aligned without drifting.

``learner_model.config`` and ``recommender.config`` re-export these names so
callers and sensitivity sweeps (for example ``experiments.replay.robustness``)
continue to work seamlessly.
"""

# --- Weak-area screening and display bands (learner_model & recommender) -----
LOW_PREDICTED_CORRECTNESS = 0.60
HIGH_PREDICTED_CORRECTNESS = 0.80
LOW_OBSERVED_ACCURACY = 0.60
STRONG_OBSERVED_ACCURACY = 0.80
MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN = 3

# --- Queue window and slot caps (recommender) --------------------------------
TOP_N = 5
MAX_REMEDIATION = 3
MAX_PREPARE = 2

# --- Challenge qualification (recommender) -----------------------------------
CHALLENGE_MIN_ANSWERS = 5
CHALLENGE_MIN_ACCURACY = HIGH_PREDICTED_CORRECTNESS
