"""Knowledge levels: one mastery category per learner and KC, driven by the
knowledge-tracing model's estimated understanding once enough direct evidence exists.

    not_assessed  0 answers on the KC (no personal signal; cold-start prior only)
    started       1 or 2 answers: early estimate, too few answers for a firm level
    weak          >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN answers and KT
                  predicted_correctness below LOW_PREDICTED_CORRECTNESS (0.60)
                  (matches evidence_based_concern; falls back to observed_accuracy
                  only when no prediction is available)
    developing    >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN answers and KT
                  predicted_correctness in [0.60, 0.80)
    strong        >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN answers and KT
                  predicted_correctness >= HIGH_PREDICTED_CORRECTNESS (0.80)

Using the sequential KT estimate instead of lifetime cumulative accuracy allows
a learner who struggled early and later mastered the KC to recover cleanly
rather than remaining trapped below a lifetime ratio. Thresholds (3 answers,
0.60, 0.80) remain prototype configuration choices to be calibrated per course
in Phase 2.
"""

import numpy as np
import pandas as pd

from .config import (
    HIGH_PREDICTED_CORRECTNESS,
    LOW_PREDICTED_CORRECTNESS,
    MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN,
)

LEVEL_STRONG = "strong"
LEVEL_DEVELOPING = "developing"
LEVEL_WEAK = "weak"
LEVEL_STARTED = "started"
LEVEL_NOT_ASSESSED = "not_assessed"
# Display order, best first.
KNOWLEDGE_LEVELS = (
    LEVEL_STRONG,
    LEVEL_DEVELOPING,
    LEVEL_WEAK,
    LEVEL_STARTED,
    LEVEL_NOT_ASSESSED,
)
LEVEL_COUNT_COLUMNS = [f"{level}_kc_count" for level in KNOWLEDGE_LEVELS]


def _effective_score(observed_accuracy, predicted_correctness):
    """Prefer KT predicted_correctness when present, else observed_accuracy."""
    if predicted_correctness is not None and not pd.isna(predicted_correctness):
        return float(predicted_correctness)
    if observed_accuracy is not None and not pd.isna(observed_accuracy):
        return float(observed_accuracy)
    return None


def knowledge_level(attempts, observed_accuracy, predicted_correctness=None):
    """The mastery category of one learner-KC state from evidence count and KT estimate."""
    attempts = 0 if attempts is None or pd.isna(attempts) else int(attempts)
    if attempts == 0:
        return LEVEL_NOT_ASSESSED
    score = _effective_score(observed_accuracy, predicted_correctness)
    if attempts < MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN or score is None:
        return LEVEL_STARTED
    if score < LOW_PREDICTED_CORRECTNESS:
        return LEVEL_WEAK
    if score < HIGH_PREDICTED_CORRECTNESS:
        return LEVEL_DEVELOPING
    return LEVEL_STRONG


def levels_of(states):
    """A Series with the level of every row of a learner-KC state frame."""
    if states.empty:
        return pd.Series([], dtype="object", index=states.index)
    attempts = (
        pd.to_numeric(states["attempt_count"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float64)
        .astype(np.int64)
    )
    observed = pd.to_numeric(states["observed_accuracy"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if "predicted_correctness" in states.columns:
        predicted = pd.to_numeric(
            states["predicted_correctness"], errors="coerce"
        ).to_numpy(dtype=np.float64)
    else:
        predicted = np.full(len(states), np.nan, dtype=np.float64)
    score = np.where(np.isnan(predicted), observed, predicted)
    result = np.select(
        [
            attempts == 0,
            (attempts < MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN) | np.isnan(score),
            score < LOW_PREDICTED_CORRECTNESS,
            score < HIGH_PREDICTED_CORRECTNESS,
        ],
        [
            LEVEL_NOT_ASSESSED,
            LEVEL_STARTED,
            LEVEL_WEAK,
            LEVEL_DEVELOPING,
        ],
        default=LEVEL_STRONG,
    )
    return pd.Series(result, index=states.index, dtype="object")


def level_counts(states, keys):
    """Per group of ``keys``: how many KCs sit at each level (columns LEVEL_COUNT_COLUMNS)."""
    if states.empty:
        return pd.DataFrame(columns=[*keys, *LEVEL_COUNT_COLUMNS])
    levels = levels_of(states).to_numpy()
    frame = states[list(keys)].copy()
    for level in KNOWLEDGE_LEVELS:
        frame[f"{level}_kc_count"] = (levels == level).astype(np.int64)
    return frame.groupby(list(keys), sort=True, dropna=True, as_index=False)[
        LEVEL_COUNT_COLUMNS
    ].sum()
