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

import numpy as np
import pandas as pd

from .config import (
    LOW_PREDICTED_CORRECTNESS,
    MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN,
    UNVERSIONED_MAPPING,
)
from .knowledge_levels import levels_of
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
    if states.empty:
        return pd.DataFrame(columns=WEAK_AREA_COLUMNS)
    kc_names = kc_names or {}
    n = len(states)
    low_threshold = LOW_PREDICTED_CORRECTNESS
    min_attempts = MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN
    low_pred = f"{low_threshold:.2f}"

    if "attempt_count" in states:
        attempt_num = pd.to_numeric(states["attempt_count"], errors="coerce").fillna(0)
    else:
        attempt_num = pd.Series(0.0, index=states.index, dtype=np.float64)
    attempts = attempt_num.to_numpy(dtype=np.float64).astype(np.int64)

    if "evidence_count" in states:
        evidence = (
            pd.to_numeric(states["evidence_count"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.float64)
            .astype(np.int64)
        )
    else:
        evidence = np.zeros(n, dtype=np.int64)

    if "observed_accuracy" in states:
        observed = pd.to_numeric(states["observed_accuracy"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    else:
        observed = np.full(n, np.nan, dtype=np.float64)

    if "predicted_correctness" in states:
        predicted = pd.to_numeric(
            states["predicted_correctness"], errors="coerce"
        ).to_numpy(dtype=np.float64)
    else:
        predicted = np.full(n, np.nan, dtype=np.float64)

    learner_str = states["learner_id"].astype(str)
    if "attempt_count" in states:
        answered_by_learner = attempt_num.groupby(learner_str).sum()
        learner_answered = learner_str.map(answered_by_learner).to_numpy(dtype=np.float64)
    else:
        learner_answered = np.zeros(n, dtype=np.float64)

    if "estimator_phase" in states:
        phase_num = pd.to_numeric(states["estimator_phase"], errors="coerce")
        known_phase = phase_num.notna().to_numpy()
        phase_int = phase_num.fillna(-1).to_numpy(dtype=np.float64).astype(np.int64)
        is_shared_prior = (
            (attempts == 0)
            & known_phase
            & ((phase_int == 1) | (phase_int == 2) | (learner_answered == 0))
        )
    else:
        is_shared_prior = np.zeros(n, dtype=bool)

    has_pred = ~np.isnan(predicted)
    has_obs = ~np.isnan(observed)
    score = np.where(has_pred, predicted, observed)
    has_score = ~np.isnan(score)
    in_evidence_zone = (attempts >= min_attempts) & has_score

    concern_status = np.select(
        [
            in_evidence_zone & (score < low_threshold),
            in_evidence_zone,
            is_shared_prior,
            has_pred & (predicted < low_threshold),
        ],
        [
            "evidence_based_concern",
            "no_current_concern",
            "insufficient_evidence",
            "prediction_based_concern",
        ],
        default="insufficient_evidence",
    )

    # Exact reason strings using CPython float formatting to preserve parity.
    shared_reason = (
        "No answers on this KC yet; the estimate is the cold-start prior shared "
        "by every new learner, not a signal about this learner"
    )
    cold_basis = "no direct attempts (cold-start)"
    reasons = [shared_reason] * n
    att_list = attempts.tolist()
    obs_list = observed.tolist()
    pred_list = predicted.tolist()
    score_list = score.tolist()
    ev_zone_list = in_evidence_zone.tolist()
    shared_list = is_shared_prior.tolist()
    has_pred_list = has_pred.tolist()
    has_obs_list = has_obs.tolist()
    for i in range(n):
        att = att_list[i]
        if ev_zone_list[i]:
            s = score_list[i]
            metric = "Estimated understanding" if has_pred_list[i] else "Observed accuracy"
            obs_note = f" (observed accuracy {obs_list[i]:.3f})" if has_obs_list[i] else ""
            if s < low_threshold:
                reasons[i] = (
                    f"{metric} {s:.3f} is below {low_pred} "
                    f"after {att} direct attempts{obs_note}"
                )
            else:
                reasons[i] = (
                    f"{metric} {s:.3f} is at or above {low_pred} "
                    f"after {att} direct attempts{obs_note}"
                )
        elif shared_list[i]:
            continue
        else:
            basis = (
                cold_basis
                if att == 0
                else f"only {att} direct attempt(s), fewer than {min_attempts}"
            )
            if has_pred_list[i] and pred_list[i] < low_threshold:
                reasons[i] = (
                    f"Estimated understanding {pred_list[i]:.3f} is below {low_pred}; {basis}. "
                    "Early model estimate with limited direct evidence"
                )
            elif not has_pred_list[i]:
                reasons[i] = f"{basis[0].upper()}{basis[1:]} and no prediction available"
            else:
                reasons[i] = (
                    f"{basis[0].upper()}{basis[1:]}; estimated understanding {pred_list[i]:.3f} "
                    f"is not below {low_pred}, so no concern is raised"
                )

    kc_values = states["kc_id"].tolist()
    entity_names = (
        [kc_names.get(str(kc_id), kc_id) for kc_id in kc_values]
        if kc_names
        else kc_values
    )
    level_input = states
    if "attempt_count" not in states or "observed_accuracy" not in states:
        level_input = states.assign(
            attempt_count=attempt_num,
            observed_accuracy=observed,
        )
    levels = levels_of(level_input).to_numpy()

    return pd.DataFrame(
        {
            "learner_id": states["learner_id"].to_numpy(),
            "entity_type": "kc",
            "entity_id": states["kc_id"].to_numpy(),
            "entity_name": entity_names,
            "concern_status": concern_status,
            "knowledge_level": levels,
            "observed_accuracy": observed,
            "predicted_correctness": predicted,
            "evidence_count": evidence,
            "reason": reasons,
            "mapping_version": mapping_version,
            "generated_at": generated_at,
        },
        columns=WEAK_AREA_COLUMNS,
    )
