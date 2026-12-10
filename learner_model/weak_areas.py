"""Explainable KT-driven weak-area screening.

Rules (first match wins), applied per learner-KC row:

1. >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN direct attempts and KT
   predicted_correctness (fallback observed_accuracy) below
   LOW_PREDICTED_CORRECTNESS (0.60)       -> evidence_based_concern
2. >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN direct attempts and KT
   predicted_correctness at or above 0.60 -> no_current_concern
3. fewer attempts and predicted_correctness below LOW_PREDICTED_CORRECTNESS
                                          -> prediction_based_concern
4. otherwise                              -> insufficient_evidence

Using the sequential KT estimate for Rules 1–2 lets a learner who struggled
early and later demonstrated mastery recover cleanly instead of remaining
trapped by a lifetime cumulative ratio. Cold-start rows (0 attempts with a
shared prior in stages 1–2) still stay insufficient_evidence so unseen KCs
are never spuriously flagged.
"""

import pandas as pd

from .config import (
    LOW_PREDICTED_CORRECTNESS,
    MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN,
    UNVERSIONED_MAPPING,
)
from .knowledge_levels import knowledge_level
from .schemas import WEAK_AREA_COLUMNS

CONCERN_STATUSES = (
    "evidence_based_concern",
    "prediction_based_concern",
    "insufficient_evidence",
    "no_current_concern",
)


def _classify(attempts, observed, predicted, is_shared_prior=False):
    low_pred = f"{LOW_PREDICTED_CORRECTNESS:.2f}"
    score = predicted if predicted is not None else observed
    if attempts >= MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN and score is not None:
        obs_note = f" (observed accuracy {observed:.3f})" if observed is not None else ""
        metric = "Estimated understanding" if predicted is not None else "Observed accuracy"
        if score < LOW_PREDICTED_CORRECTNESS:
            reason = (
                f"{metric} {score:.3f} is below {low_pred} "
                f"after {attempts} direct attempts{obs_note}"
            )
            return "evidence_based_concern", reason
        return (
            "no_current_concern",
            f"{metric} {score:.3f} is at or above {low_pred} "
            f"after {attempts} direct attempts{obs_note}",
        )

    basis = (
        "no direct attempts (cold-start)"
        if attempts == 0
        else f"only {attempts} direct attempt(s), fewer than {MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN}"
    )
    if is_shared_prior:
        return (
            "insufficient_evidence",
            "No answers on this KC yet; the estimate is the cold-start prior shared "
            "by every new learner, not a signal about this learner",
        )
    if predicted is not None and predicted < LOW_PREDICTED_CORRECTNESS:
        return (
            "prediction_based_concern",
            f"Estimated understanding {predicted:.3f} is below {low_pred}; {basis}. "
            "Early model estimate with limited direct evidence",
        )
    if predicted is None:
        return (
            "insufficient_evidence",
            f"{basis[0].upper()}{basis[1:]} and no prediction available",
        )
    return (
        "insufficient_evidence",
        f"{basis[0].upper()}{basis[1:]}; estimated understanding {predicted:.3f} is not below "
        f"{low_pred}, so no concern is raised",
    )


def _count(value):
    """A count from a CSV cell: 0 where missing (None or NaN)."""
    return 0 if value is None or pd.isna(value) else int(value)


def identify_weak_areas(
    states, generated_at, mapping_version=UNVERSIONED_MAPPING, kc_names=None
):
    """Classify KC-level concerns from the KT knowledge state and direct evidence count."""
    kc_names = kc_names or {}
    rows = []
    answered = (
        pd.to_numeric(states["attempt_count"], errors="coerce").fillna(0)
        .groupby(states["learner_id"].astype(str)).sum()
        if len(states) and "attempt_count" in states
        else pd.Series(dtype=float)
    )
    for state in states.itertuples(index=False):
        attempts = _count(getattr(state, "attempt_count", 0))
        evidence = _count(getattr(state, "evidence_count", 0))
        observed = getattr(state, "observed_accuracy", None)
        predicted = getattr(state, "predicted_correctness", None)
        observed = None if observed is None or pd.isna(observed) else float(observed)
        predicted = (
            None if predicted is None or pd.isna(predicted) else float(predicted)
        )
        phase = getattr(state, "estimator_phase", None)
        known_phase = phase is not None and not pd.isna(phase)
        is_shared_prior = attempts == 0 and known_phase and (
            int(phase) in (1, 2) or answered.get(str(state.learner_id), 0) == 0
        )
        concern_status, reason = _classify(
            attempts, observed, predicted, is_shared_prior
        )
        rows.append(
            {
                "learner_id": state.learner_id,
                "entity_type": "kc",
                "entity_id": state.kc_id,
                "entity_name": kc_names.get(str(state.kc_id), state.kc_id),
                "concern_status": concern_status,
                "knowledge_level": knowledge_level(attempts, observed, predicted),
                "observed_accuracy": observed,
                "predicted_correctness": predicted,
                "evidence_count": evidence,
                "reason": reason,
                "mapping_version": mapping_version,
                "generated_at": generated_at,
            }
        )
    return pd.DataFrame(rows, columns=WEAK_AREA_COLUMNS)
