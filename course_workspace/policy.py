"""Canonical screening and queue-layout policy defaults shared across packages.

Every threshold and slot cap here is an explicit, auditable design choice ---
not calibrated on learner outcome data. Defining them once ensures that the
learner model's weak-area screening, the knowledge-level display bands and the
recommender's remediation/challenge rules stay aligned without drifting.

``learner_model.config`` and ``recommender.config`` re-export these names so
callers and sensitivity sweeps (for example ``experiments.replay.robustness``)
continue to work seamlessly.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyConfig:
    """Validated bundle of screening thresholds and queue-layout caps."""

    # Weak-area screening and display bands (learner_model & recommender)
    low_predicted_correctness: float = 0.60
    high_predicted_correctness: float = 0.80
    low_observed_accuracy: float = 0.60
    strong_observed_accuracy: float = 0.80
    min_attempts_for_evidence_concern: int = 3

    # Queue window and slot caps (recommender)
    top_n: int = 5
    max_remediation: int = 3
    max_prepare: int = 2

    # Challenge qualification (recommender)
    challenge_min_answers: int = 5
    challenge_min_accuracy: float = 0.80

    def __post_init__(self):
        if not (0 < self.low_predicted_correctness < self.high_predicted_correctness <= 1):
            raise ValueError(
                "Expected 0 < low_predicted_correctness < high_predicted_correctness <= 1, "
                f"got ({self.low_predicted_correctness}, {self.high_predicted_correctness})"
            )
        if not (0 < self.low_observed_accuracy < self.strong_observed_accuracy <= 1):
            raise ValueError(
                "Expected 0 < low_observed_accuracy < strong_observed_accuracy <= 1, "
                f"got ({self.low_observed_accuracy}, {self.strong_observed_accuracy})"
            )
        if self.min_attempts_for_evidence_concern < 1:
            raise ValueError(
                f"min_attempts_for_evidence_concern must be >= 1, "
                f"got {self.min_attempts_for_evidence_concern}"
            )
        if self.top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {self.top_n}")
        if self.max_remediation < 0:
            raise ValueError(f"max_remediation must be >= 0, got {self.max_remediation}")
        if self.max_prepare < 0:
            raise ValueError(f"max_prepare must be >= 0, got {self.max_prepare}")
        if self.max_remediation + self.max_prepare > self.top_n:
            raise ValueError(
                f"max_remediation ({self.max_remediation}) + max_prepare ({self.max_prepare}) "
                f"must be <= top_n ({self.top_n})"
            )
        if self.challenge_min_answers < 1:
            raise ValueError(
                f"challenge_min_answers must be >= 1, got {self.challenge_min_answers}"
            )
        if not (0 < self.challenge_min_accuracy <= 1):
            raise ValueError(
                f"Expected 0 < challenge_min_accuracy <= 1, got {self.challenge_min_accuracy}"
            )


DEFAULT_POLICY = PolicyConfig()

# --- Weak-area screening and display bands (learner_model & recommender) -----
LOW_PREDICTED_CORRECTNESS = DEFAULT_POLICY.low_predicted_correctness
HIGH_PREDICTED_CORRECTNESS = DEFAULT_POLICY.high_predicted_correctness
LOW_OBSERVED_ACCURACY = DEFAULT_POLICY.low_observed_accuracy
STRONG_OBSERVED_ACCURACY = DEFAULT_POLICY.strong_observed_accuracy
MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN = DEFAULT_POLICY.min_attempts_for_evidence_concern

# --- Queue window and slot caps (recommender) --------------------------------
TOP_N = DEFAULT_POLICY.top_n
MAX_REMEDIATION = DEFAULT_POLICY.max_remediation
MAX_PREPARE = DEFAULT_POLICY.max_prepare

# --- Challenge qualification (recommender) -----------------------------------
CHALLENGE_MIN_ANSWERS = DEFAULT_POLICY.challenge_min_answers
CHALLENGE_MIN_ACCURACY = DEFAULT_POLICY.challenge_min_accuracy
