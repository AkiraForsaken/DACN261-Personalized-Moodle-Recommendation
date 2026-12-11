"""Scientific robustness checks for the offline replay on real learners.

    .venv-kt/bin/python -m experiments.replay.robustness --site ednet --course 2001

Runs three CPU-only checks using the exact same temporal cutoffs, 7-day horizon,
zero-leakage snapshot pipeline, and learner-clustered bootstrap as
``experiments.replay.evaluate``:

1. **Within-KC screening check** (`robustness_within_kc.json`):
   Tests whether learners flagged weak on KC ``k`` answer less accurately in
   the next 7 days than learners NOT flagged weak on the **same** KC ``k``,
   ruling out that the raw targeting gap is purely KC difficulty. Computes
   within-KC stratified differences (flagged-answer weighted, total-answer
   weighted, and unweighted across comparable KCs), a KC-fixed-effects linear
   probability model (KC-demeaned OLS), and a KC-fixed-effects logistic
   regression (log-odds, odds ratio, average marginal effect), all with 95 %
   learner-bootstrap confidence intervals.

2. **Future-error coverage@5** (`robustness_future_error.csv`,
   `robustness_future_error_diff.csv`):
   Defines the target purely from the **future** -- the set of KCs on which a
   learner actually answers at least one question incorrectly in the next
   7 days, completely independent of the rules' own weak-KC definition -- and
   measures the share of those KCs whose lesson or practice activity appears in
   each policy's top-5 list, with 95 % paired learner-bootstrap CIs for
   ``rules - baseline``.

3. **Threshold sensitivity sweep** (`robustness_sensitivity.csv`):
   Sweeps ``(weak_threshold, min_answers)`` over
   ``[(0.50, 3), (0.60, 2), (0.60, 3), (0.60, 5), (0.70, 3)]`` on the BKT
   replay (6 cutoffs, 7-day horizon) to check whether the headline conclusions
   (``rules`` beats ``content_based`` on weak-KC coverage@5; flagged KCs remain
   weaker over the next 7 days, both overall and within KC) hold across
   threshold choices.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import tempfile
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from course_workspace import CourseWorkspace
from experiments.replay.evaluate import (
    DAY,
    _held_out_learners,
    _top_lists,
    choose_cutoffs,
    coverage_sums,
    kc_target_activities,
    learner_agreement,
    learner_coverage,
    load_activity_log,
    load_answers,
    next_activities,
    paired_differences,
    targeting_difference,
    targeting_metrics,
    weak_kcs,
)
from recommender import config as rec_config
from recommender import schemas
from recommender.generate import PERSONALISED_BASES, POLICIES, recommend_all
from recommender.inputs import load_inputs

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_THRESHOLDS = (
    (0.50, 3),
    (0.60, 2),
    (0.60, 3),
    (0.60, 5),
    (0.70, 3),
)
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261201


@contextlib.contextmanager
def override_weak_thresholds(weak_threshold: float, min_answers: int):
    """Temporarily override weak-area screening thresholds in memory.

    Patches every module-level binding imported from ``learner_model.config``
    and ``recommender.config`` without modifying any package source files, and
    restores the exact original values on exit.
    """
    from learner_model import builder as lm_builder
    from learner_model import config as lm_config
    from learner_model import knowledge_levels as lm_levels
    from learner_model import weak_areas as lm_weak

    weak_threshold = float(weak_threshold)
    min_answers = int(min_answers)
    if weak_threshold >= lm_config.HIGH_PREDICTED_CORRECTNESS:
        raise ValueError(
            f"weak_threshold ({weak_threshold}) must be strictly below "
            f"HIGH_PREDICTED_CORRECTNESS ({lm_config.HIGH_PREDICTED_CORRECTNESS})"
        )
    if min_answers < 1:
        raise ValueError(f"min_answers must be >= 1; got {min_answers}")

    targets = [
        (lm_config, "LOW_PREDICTED_CORRECTNESS", weak_threshold),
        (lm_config, "LOW_OBSERVED_ACCURACY", weak_threshold),
        (lm_config, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", min_answers),
        (lm_weak, "LOW_PREDICTED_CORRECTNESS", weak_threshold),
        (lm_weak, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", min_answers),
        (lm_levels, "LOW_PREDICTED_CORRECTNESS", weak_threshold),
        (lm_levels, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", min_answers),
        (lm_builder, "LOW_PREDICTED_CORRECTNESS", weak_threshold),
        (lm_builder, "LOW_OBSERVED_ACCURACY", weak_threshold),
        (lm_builder, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", min_answers),
        (rec_config, "LOW_OBSERVED_ACCURACY", weak_threshold),
    ]
    originals = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in targets]
    try:
        for mod, attr, value in targets:
            setattr(mod, attr, value)
        yield
    finally:
        for mod, attr, old_value in originals:
            setattr(mod, attr, old_value)


def _estimate_states(data_dir, states_dir, cutoff, force_estimator, active_model_file):
    """Run knowledge_engine.estimate strictly up to ``cutoff - 1`` (inclusive)."""
    from knowledge_engine.estimate import estimate

    estimate(
        data_dir,
        states_dir,
        as_of=cutoff - 1,
        active_model_file=active_model_file,
        force_estimator=force_estimator,
    )
    return Path(states_dir) / "learner_kc_state.csv"


def _build_inputs(data_dir, profile_dir, knowledge_state_file, cutoff):
    """Build learner profiles strictly before ``cutoff`` and load RecommenderInputs."""
    from learner_model.builder import build_complete_learner_model

    build_complete_learner_model(
        data_dir=data_dir,
        output_dir=profile_dir,
        knowledge_state_file=knowledge_state_file,
        as_of=cutoff,
    )
    return load_inputs(profile_dir, data_dir)


def reclassify_inputs_for_thresholds(
    base_inputs,
    kc_states_frame: pd.DataFrame,
    weak_threshold: float,
    min_answers: int,
):
    """Return a copy of ``base_inputs`` reclassified under ``(weak_threshold, min_answers)``.

    Re-runs ``learner_model.weak_areas.identify_weak_areas`` on the snapshot's
    ``learner_kc_state.csv`` (built strictly before the cutoff) so that every
    ``KCState.concern`` and ``inputs.low_accuracy`` match a full rebuild under
    those thresholds without re-reading unchanged behavioural exports.
    """
    from learner_model.weak_areas import identify_weak_areas

    with override_weak_thresholds(weak_threshold, min_answers):
        weak_df = identify_weak_areas(
            kc_states_frame,
            generated_at=base_inputs.generated_at or "1970-01-01T00:00:00Z",
        )
    concerns = dict(
        zip(
            zip(weak_df["learner_id"].astype(str), weak_df["entity_id"].astype(str)),
            weak_df["concern_status"],
        )
    )
    new_learners = {}
    for lid, learner in base_inputs.learners.items():
        new_kcs = {
            kc_id: replace(state, concern=concerns.get((lid, kc_id), state.concern))
            for kc_id, state in learner.kcs.items()
        }
        new_learners[lid] = replace(learner, kcs=new_kcs)
    return replace(base_inputs, learners=new_learners, low_accuracy=float(weak_threshold))


# ---------------------------------------------------------------------------
# Check 1: Within-KC screening validity
# ---------------------------------------------------------------------------


def collect_within_kc_observations(
    recommendations: pd.DataFrame,
    inputs,
    answers: pd.DataFrame,
    cutoff: int,
    horizon_seconds: int,
    learner_ids,
) -> pd.DataFrame:
    """Future answers in ``[cutoff, cutoff + horizon)`` on KCs taught before ``cutoff``.

    Each row is one future answer on a taught KC for a learner in ``learner_ids``,
    annotated with three strictly pre-cutoff indicators:
      - ``is_recommended``: KC appeared in the learner's remediation items
        (same weakness filter as ``evaluate.targeting_metrics``).
      - ``is_screened_weak``: learner model flagged the KC as
        ``evidence_based_concern`` before ``cutoff``.
      - ``is_no_concern``: learner model classified the KC as
        ``no_current_concern`` (>= min_answers and >= weak_threshold) before ``cutoff``.
    """
    cols = [
        "cutoff",
        "learner_id",
        "kc_id",
        "correct",
        "is_recommended",
        "is_screened_weak",
        "is_no_concern",
    ]
    scoped_ids = set(learner_ids)
    if answers.empty or not scoped_ids:
        return pd.DataFrame(columns=cols)

    scoped_answers = answers[answers["learner_id"].isin(scoped_ids)]
    if scoped_answers.empty:
        return pd.DataFrame(columns=cols)

    is_checkin = (
        scoped_answers["checkin"].astype(bool)
        if "checkin" in scoped_answers.columns
        else pd.Series(False, index=scoped_answers.index)
    )
    before = scoped_answers["time"] < cutoff
    window = (~before) & (scoped_answers["time"] < cutoff + horizon_seconds)
    after = scoped_answers[window]
    if after.empty:
        return pd.DataFrame(columns=cols)

    taught = (
        scoped_answers[before & ~is_checkin]
        .groupby("learner_id")["kc_id"]
        .agg(set)
        .to_dict()
    )

    flagged_recs = recommendations[recommendations["kc_id"].notna()]
    remediation = (
        flagged_recs[
            flagged_recs["reason_code"].isin(schemas.REMEDIATION_CODES)
            & flagged_recs["reason_code"].ne(schemas.REFRESH_AFTER_ABSENCE)
        ]
        .groupby("learner_id")["kc_id"]
        .agg(set)
        .to_dict()
    )

    rows = []
    for learner_id, group in after.groupby("learner_id", sort=False):
        known = taught.get(learner_id)
        if not known:
            continue
        eligible = group[group["kc_id"].isin(known)]
        if eligible.empty:
            continue
        rec_kcs = remediation.get(learner_id, set())
        learner_state = inputs.learners.get(learner_id)
        kc_states = learner_state.kcs if learner_state is not None else {}
        for kc_id, correct in zip(eligible["kc_id"], eligible["correct"]):
            state = kc_states.get(kc_id)
            concern = state.concern if state is not None else None
            rows.append(
                {
                    "cutoff": int(cutoff),
                    "learner_id": str(learner_id),
                    "kc_id": str(kc_id),
                    "correct": int(correct),
                    "is_recommended": kc_id in rec_kcs,
                    "is_screened_weak": concern == "evidence_based_concern",
                    "is_no_concern": concern == "no_current_concern",
                }
            )
    return pd.DataFrame(rows, columns=cols)


def _kc_fixed_effects_alphas(beta: float, n1: np.ndarray, n0: np.ndarray, c_tot: np.ndarray):
    """Exact closed-form MLE of KC fixed effects ``u_k = exp(alpha_k)`` for a given ``beta``."""
    r = float(np.exp(beta))
    n_tot = n1 + n0
    a = r * (n_tot - c_tot)
    b = r * (n1 - c_tot) + (n0 - c_tot)
    d = -c_tot
    disc = np.maximum(b * b - 4.0 * a * d, 0.0)
    u = (-b + np.sqrt(disc)) / (2.0 * a)
    p1 = (r * u) / (1.0 + r * u)
    p0 = u / (1.0 + u)
    return u, p1, p0


def fit_kc_fixed_effects_logit(
    n1: np.ndarray, c1: np.ndarray, n0: np.ndarray, c0: np.ndarray
) -> dict:
    """Exact unconditional KC-fixed-effects logistic regression MLE.

    Model: ``logit(P(correct = 1 | flagged, kc)) = beta * flagged + alpha_kc``.
    Restricted to informative KCs where both flagged and non-flagged answers
    exist and outcomes are not all 0 or all 1 (degenerate KCs have zero score
    contribution to ``beta``).
    """
    n1 = np.asarray(n1, dtype=float)
    c1 = np.asarray(c1, dtype=float)
    n0 = np.asarray(n0, dtype=float)
    c0 = np.asarray(c0, dtype=float)
    n_tot = n1 + n0
    c_tot = c1 + c0
    valid = (n1 > 0) & (n0 > 0) & (c_tot > 0) & (c_tot < n_tot)
    if not np.any(valid):
        return {
            "log_odds": None,
            "odds_ratio": None,
            "avg_marginal_effect": None,
            "kcs_used": 0,
            "answers_used": 0,
        }
    n1v, c1v, n0v, c0v = n1[valid], c1[valid], n0[valid], c0[valid]
    c_tot_v = c1v + c0v
    n_tot_v = n1v + n0v
    c1_sum = float(c1v.sum())

    def score(beta: float) -> float:
        _, p1, _ = _kc_fixed_effects_alphas(beta, n1v, n0v, c_tot_v)
        return float(c1_sum - np.dot(n1v, p1))

    lo, hi = -10.0, 10.0
    s_lo, s_hi = score(lo), score(hi)
    if s_lo <= 0.0 or s_hi >= 0.0:
        return {
            "log_odds": None,
            "odds_ratio": None,
            "avg_marginal_effect": None,
            "kcs_used": int(valid.sum()),
            "answers_used": int(n_tot_v.sum()),
        }
    beta = float(brentq(score, lo, hi, xtol=1e-10, rtol=1e-10))
    _, p1, p0 = _kc_fixed_effects_alphas(beta, n1v, n0v, c_tot_v)
    ame = float(np.dot(n_tot_v, p1 - p0) / n_tot_v.sum())
    return {
        "log_odds": beta,
        "odds_ratio": float(np.exp(beta)),
        "avg_marginal_effect": ame,
        "kcs_used": int(valid.sum()),
        "answers_used": int(n_tot_v.sum()),
    }


def _ci95(values: np.ndarray, digits: int = 4):
    clean = values[~np.isnan(values)]
    if len(clean) == 0:
        return None
    return [round(float(np.percentile(clean, q)), digits) for q in (2.5, 97.5)]


def _round_or_none(val, digits: int = 4):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), digits)


def summarize_within_kc(
    obs: pd.DataFrame,
    flag_col: str,
    eligible_mask: pd.Series | None = None,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Compute within-KC screening checks with 95 % learner-bootstrap CIs.

    Learners (not individual answers or cutoffs) are resampled with replacement
    so that overlapping cutoffs and repeated answers from the same learner stay
    clustered together.
    """
    frame = obs if eligible_mask is None else obs[eligible_mask]
    if frame.empty:
        return {"empty": True, "learners": 0, "comparable_kcs": 0}

    learners = sorted(frame["learner_id"].unique())
    kcs = sorted(frame["kc_id"].unique())
    l_idx = {lid: i for i, lid in enumerate(learners)}
    k_idx = {kc: j for j, kc in enumerate(kcs)}
    n_l, n_k = len(learners), len(kcs)

    n1_mat = np.zeros((n_l, n_k), dtype=float)
    c1_mat = np.zeros((n_l, n_k), dtype=float)
    n0_mat = np.zeros((n_l, n_k), dtype=float)
    c0_mat = np.zeros((n_l, n_k), dtype=float)

    grouped = frame.groupby(["learner_id", "kc_id", flag_col])["correct"].agg(["count", "sum"])
    for (lid, kc, is_flag), row in grouped.iterrows():
        i, j = l_idx[lid], k_idx[kc]
        if bool(is_flag):
            n1_mat[i, j] += row["count"]
            c1_mat[i, j] += row["sum"]
        else:
            n0_mat[i, j] += row["count"]
            c0_mat[i, j] += row["sum"]

    n1 = n1_mat.sum(axis=0)
    c1 = c1_mat.sum(axis=0)
    n0 = n0_mat.sum(axis=0)
    c0 = c0_mat.sum(axis=0)

    comp = (n1 > 0) & (n0 > 0)
    raw_f_acc = float(c1.sum() / n1.sum()) if n1.sum() > 0 else np.nan
    raw_o_acc = float(c0.sum() / n0.sum()) if n0.sum() > 0 else np.nan
    raw_diff = raw_f_acc - raw_o_acc

    def _within_stats(N1, C1, N0, C0):
        c_mask = (N1 > 0) & (N0 > 0)
        p1 = np.where(c_mask, C1 / np.maximum(N1, 1.0), 0.0)
        p0 = np.where(c_mask, C0 / np.maximum(N0, 1.0), 0.0)
        delta = np.where(c_mask, p1 - p0, 0.0)
        n_comp = c_mask.sum(axis=-1)

        unweighted = np.where(n_comp > 0, delta.sum(axis=-1) / np.maximum(n_comp, 1), np.nan)
        unw_p1 = np.where(n_comp > 0, p1.sum(axis=-1) / np.maximum(n_comp, 1), np.nan)
        unw_p0 = np.where(n_comp > 0, p0.sum(axis=-1) / np.maximum(n_comp, 1), np.nan)

        w_f = np.where(c_mask, N1, 0.0)
        w_f_sum = w_f.sum(axis=-1)
        f_weighted = np.where(w_f_sum > 0, (w_f * delta).sum(axis=-1) / np.maximum(w_f_sum, 1.0), np.nan)
        fw_p1 = np.where(w_f_sum > 0, (w_f * p1).sum(axis=-1) / np.maximum(w_f_sum, 1.0), np.nan)
        fw_p0 = np.where(w_f_sum > 0, (w_f * p0).sum(axis=-1) / np.maximum(w_f_sum, 1.0), np.nan)

        w_tot = np.where(c_mask, N1 + N0, 0.0)
        w_tot_sum = w_tot.sum(axis=-1)
        tot_weighted = np.where(
            w_tot_sum > 0, (w_tot * delta).sum(axis=-1) / np.maximum(w_tot_sum, 1.0), np.nan
        )

        # Exact KC-fixed-effects OLS slope on binary flagged indicator:
        # beta_FE = sum(h_k * delta_k) / sum(h_k) where h_k = n1_k * n0_k / (n1_k + n0_k).
        w_fe = np.where(c_mask, (N1 * N0) / np.maximum(N1 + N0, 1.0), 0.0)
        w_fe_sum = w_fe.sum(axis=-1)
        fe_lpm = np.where(w_fe_sum > 0, (w_fe * delta).sum(axis=-1) / np.maximum(w_fe_sum, 1.0), np.nan)

        tot_n1 = N1.sum(axis=-1)
        tot_n0 = N0.sum(axis=-1)
        raw = np.where(
            (tot_n1 > 0) & (tot_n0 > 0),
            C1.sum(axis=-1) / np.maximum(tot_n1, 1.0) - C0.sum(axis=-1) / np.maximum(tot_n0, 1.0),
            np.nan,
        )
        return {
            "raw": raw,
            "flagged_weighted": f_weighted,
            "fw_p1": fw_p1,
            "fw_p0": fw_p0,
            "total_weighted": tot_weighted,
            "unweighted": unweighted,
            "unw_p1": unw_p1,
            "unw_p0": unw_p0,
            "fe_lpm": fe_lpm,
        }

    pt = _within_stats(n1, c1, n0, c0)
    logit_pt = fit_kc_fixed_effects_logit(n1, c1, n0, c0)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_l, size=(reps, n_l))
    weights = np.zeros((reps, n_l), dtype=float)
    row_ids = np.repeat(np.arange(reps), n_l)
    np.add.at(weights, (row_ids, draws.ravel()), 1.0)

    boot_N1 = weights @ n1_mat
    boot_C1 = weights @ c1_mat
    boot_N0 = weights @ n0_mat
    boot_C0 = weights @ c0_mat

    bt = _within_stats(boot_N1, boot_C1, boot_N0, boot_C0)

    boot_log_odds = np.full(reps, np.nan)
    boot_or = np.full(reps, np.nan)
    boot_ame = np.full(reps, np.nan)
    for r in range(reps):
        res = fit_kc_fixed_effects_logit(boot_N1[r], boot_C1[r], boot_N0[r], boot_C0[r])
        if res["log_odds"] is not None:
            boot_log_odds[r] = res["log_odds"]
            boot_or[r] = res["odds_ratio"]
            boot_ame[r] = res["avg_marginal_effect"]

    kc_deltas = []
    for j in np.where(comp)[0]:
        kc_deltas.append(
            {
                "kc_id": kcs[j],
                "flagged_answers": int(n1[j]),
                "flagged_accuracy": round(float(c1[j] / n1[j]), 4),
                "other_answers": int(n0[j]),
                "other_accuracy": round(float(c0[j] / n0[j]), 4),
                "diff": round(float(c1[j] / n1[j] - c0[j] / n0[j]), 4),
            }
        )
    share_kcs_negative = (
        round(float(np.mean([d["diff"] < 0 for d in kc_deltas])), 4) if kc_deltas else None
    )

    return {
        "flag_definition": flag_col,
        "learners": int(n_l),
        "flagged_learners": int((n1_mat.sum(axis=1) > 0).sum()),
        "other_learners": int((n0_mat.sum(axis=1) > 0).sum()),
        "total_kcs_with_flagged": int((n1 > 0).sum()),
        "comparable_kcs": int(comp.sum()),
        "share_comparable_kcs_flagged_lower": share_kcs_negative,
        "flagged_answers_all": int(n1.sum()),
        "other_answers_all": int(n0.sum()),
        "flagged_answers_comparable_kcs": int(n1[comp].sum()),
        "other_answers_comparable_kcs": int(n0[comp].sum()),
        "raw_pooled": {
            "flagged_accuracy": _round_or_none(raw_f_acc),
            "other_accuracy": _round_or_none(raw_o_acc),
            "difference": _round_or_none(raw_diff),
            "ci_95": _ci95(bt["raw"]),
        },
        "within_kc_flagged_weighted": {
            "flagged_accuracy": _round_or_none(float(pt["fw_p1"])),
            "counterfactual_other_accuracy": _round_or_none(float(pt["fw_p0"])),
            "difference": _round_or_none(float(pt["flagged_weighted"])),
            "ci_95": _ci95(bt["flagged_weighted"]),
        },
        "within_kc_total_weighted": {
            "difference": _round_or_none(float(pt["total_weighted"])),
            "ci_95": _ci95(bt["total_weighted"]),
        },
        "within_kc_unweighted": {
            "flagged_accuracy": _round_or_none(float(pt["unw_p1"])),
            "other_accuracy": _round_or_none(float(pt["unw_p0"])),
            "difference": _round_or_none(float(pt["unweighted"])),
            "ci_95": _ci95(bt["unweighted"]),
        },
        "kc_fixed_effects_lpm": {
            "beta": _round_or_none(float(pt["fe_lpm"])),
            "ci_95": _ci95(bt["fe_lpm"]),
        },
        "kc_fixed_effects_logit": {
            "log_odds": _round_or_none(logit_pt["log_odds"]),
            "log_odds_ci_95": _ci95(boot_log_odds),
            "odds_ratio": _round_or_none(logit_pt["odds_ratio"]),
            "odds_ratio_ci_95": _ci95(boot_or),
            "avg_marginal_effect": _round_or_none(logit_pt["avg_marginal_effect"]),
            "avg_marginal_effect_ci_95": _ci95(boot_ame),
            "kcs_used": logit_pt["kcs_used"],
            "answers_used": logit_pt["answers_used"],
        },
        "bootstrap": {"reps": int(reps), "seed": int(seed), "unit": "learner"},
    }


# ---------------------------------------------------------------------------
# Check 2: Future-error coverage@5
# ---------------------------------------------------------------------------


def future_error_kcs(
    answers: pd.DataFrame,
    cutoff: int,
    horizon_seconds: int,
    learner_ids,
) -> dict[str, set[str]]:
    """``learner_id -> {kc_id}`` where the learner got >= 1 answer wrong in ``[cutoff, cutoff + horizon)``."""
    scoped_ids = set(learner_ids)
    if answers.empty or not scoped_ids:
        return {}
    window = (
        answers["learner_id"].isin(scoped_ids)
        & (answers["time"] >= cutoff)
        & (answers["time"] < cutoff + horizon_seconds)
        & (answers["correct"] == 0)
    )
    wrong = answers[window]
    if wrong.empty:
        return {}
    return wrong.groupby("learner_id")["kc_id"].agg(set).to_dict()


def learner_future_error_coverage(
    recommendations: pd.DataFrame,
    future_errors: dict[str, set[str]],
    targets: dict[str, set[int]],
    k: int = rec_config.TOP_N,
) -> dict[str, dict]:
    """Per-learner future-error coverage@k and future-error hit@k."""
    lists = _top_lists(recommendations, k)
    rows = {}
    for learner_id, error_kcs in future_errors.items():
        if not error_kcs:
            continue
        shown = set(lists.get(learner_id, []))
        covered = sum(bool(targets.get(kc, set()) & shown) for kc in error_kcs)
        rows[learner_id] = {
            "future_error_coverage": covered / len(error_kcs),
            "future_error_hit": int(covered > 0),
            "n_future_error_kcs": len(error_kcs),
        }
    return rows


def summarize_future_error(
    per_learner: pd.DataFrame,
    reference: str = "rules",
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool future-error coverage@k per policy and compute paired ``rules - baseline`` CIs."""
    summary_rows = []
    diff_rows = []
    if per_learner.empty:
        return pd.DataFrame(summary_rows), pd.DataFrame(diff_rows)

    rng_sum = np.random.default_rng(seed)
    for (estimator, policy), group in per_learner.groupby(["estimator", "policy"], sort=False):
        per = group.groupby("learner_id").agg(
            cov_sum=("future_error_coverage", "sum"),
            hit_sum=("future_error_hit", "sum"),
            cnt=("future_error_coverage", "size"),
        )
        cov_s = per["cov_sum"].to_numpy(dtype=float)
        hit_s = per["hit_sum"].to_numpy(dtype=float)
        cnts = per["cnt"].to_numpy(dtype=float)
        draws = rng_sum.integers(0, len(cnts), size=(reps, len(cnts)))
        boot_cov = cov_s[draws].sum(axis=1) / cnts[draws].sum(axis=1)
        boot_hit = hit_s[draws].sum(axis=1) / cnts[draws].sum(axis=1)
        cov_lo, cov_hi = np.percentile(boot_cov, [2.5, 97.5])
        hit_lo, hit_hi = np.percentile(boot_hit, [2.5, 97.5])
        summary_rows.append(
            {
                "estimator": estimator,
                "policy": policy,
                "learner_cutoffs": int(len(group)),
                "learners": int(len(cnts)),
                "mean_future_error_kcs": round(float(group["n_future_error_kcs"].mean()), 2),
                "future_error_coverage_at_5": round(float(cov_s.sum() / cnts.sum()), 4),
                "coverage_ci_low": round(float(cov_lo), 4),
                "coverage_ci_high": round(float(cov_hi), 4),
                "future_error_hit_at_5": round(float(hit_s.sum() / cnts.sum()), 4),
                "hit_ci_low": round(float(hit_lo), 4),
                "hit_ci_high": round(float(hit_hi), 4),
            }
        )

    rng_diff = np.random.default_rng(seed)
    keys = ["cutoff", "learner_id"]
    for estimator, frame in per_learner.groupby("estimator", sort=False):
        ref = frame[frame["policy"].eq(reference)]
        if ref.empty:
            continue
        for policy in frame["policy"].unique():
            if policy == reference:
                continue
            other = frame[frame["policy"].eq(policy)]
            for metric in ("future_error_coverage", "future_error_hit"):
                pair = ref[keys + [metric]].merge(
                    other[keys + [metric]], on=keys, suffixes=("_ref", "_other")
                ).dropna()
                if pair.empty:
                    continue
                pair["diff"] = pair[f"{metric}_ref"] - pair[f"{metric}_other"]
                per = pair.groupby("learner_id")["diff"].agg(["sum", "count"])
                sums, counts = per["sum"].to_numpy(dtype=float), per["count"].to_numpy(dtype=float)
                draws = rng_diff.integers(0, len(sums), size=(reps, len(sums)))
                boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                diff_rows.append(
                    {
                        "estimator": estimator,
                        "reference": reference,
                        "policy": policy,
                        "metric": metric,
                        "reference_mean": round(float(pair[f"{metric}_ref"].mean()), 4),
                        "policy_mean": round(float(pair[f"{metric}_other"].mean()), 4),
                        "difference": round(float(pair["diff"].mean()), 4),
                        "ci_low": round(float(lo), 4),
                        "ci_high": round(float(hi), 4),
                        "paired_rows": int(len(pair)),
                        "learners": int(len(sums)),
                        "reps": int(reps),
                        "seed": int(seed),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(diff_rows)


# ---------------------------------------------------------------------------
# End-to-end runner
# ---------------------------------------------------------------------------


def run_robustness(
    data_dir,
    output_dir,
    n_cutoffs: int = 6,
    horizon_days: float = 7.0,
    top_n: int = rec_config.TOP_N,
    thresholds=DEFAULT_THRESHOLDS,
    active_model_file=None,
    split_file=None,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
):
    """Run all three robustness checks and write the 4 output files."""
    from knowledge_engine.phase import course_kt_dir, load_active_model

    data_dir, output_dir = Path(data_dir), Path(output_dir)
    log, answers = load_activity_log(data_dir), load_answers(data_dir)
    cutoffs = choose_cutoffs(log, n_cutoffs)
    if not cutoffs:
        raise ValueError(f"No learner activity in {data_dir}; nothing to replay")
    horizon = int(horizon_days * DAY)

    active = load_active_model(active_model_file)
    if split_file is None and active_model_file is not None:
        split_file = course_kt_dir(active_model_file) / "processed" / "split_assignments.csv"

    variants = [("bkt", "bkt", None)]
    if active.get("estimator") == "bkt_fitted":
        held_out = _held_out_learners(split_file)
        if held_out:
            variants.append(("bkt_fitted", None, held_out))
    elif active.get("phase") == 3:
        held_out = _held_out_learners(split_file)
        if held_out:
            variants.append(("active", None, held_out))

    within_kc_obs_by_est: dict[str, list[pd.DataFrame]] = {}
    future_error_rows: list[dict] = []
    # Cache default (0.60, 3) BKT snapshots and kc_states frames for threshold sweep.
    default_pair = (0.60, 3)
    default_bkt_frames: dict[int, tuple] = {}

    with tempfile.TemporaryDirectory(prefix="robustness_eval_") as tmp:
        work_dir = Path(tmp)

        # ---- Checks 1 & 2 (at default thresholds 0.60, 3) ------------------
        for est_name, force_estimator, scope in variants:
            est_obs = []
            for idx, cutoff in enumerate(cutoffs, start=1):
                print(
                    f"[robustness] estimator={est_name} cutoff {idx}/{len(cutoffs)} ({cutoff})",
                    flush=True,
                )
                states_dir = work_dir / "states" / est_name / str(cutoff)
                profile_dir = work_dir / "profiles" / est_name / str(cutoff)
                state_file = _estimate_states(
                    data_dir, states_dir, cutoff, force_estimator, active_model_file
                )
                inputs = _build_inputs(data_dir, profile_dir, state_file, cutoff)
                learner_ids = [
                    lid for lid in inputs.learners if scope is None or lid in scope
                ]
                targets = kc_target_activities(inputs.course)
                fut_err = future_error_kcs(answers, cutoff, horizon, learner_ids)

                rules_frame = None
                cb_frame = None
                for policy in POLICIES:
                    frame = recommend_all(inputs, policy, top_n, seed=cutoff)
                    frame = frame[frame["learner_id"].isin(learner_ids)]
                    if policy == "rules":
                        rules_frame = frame
                    elif policy == "content_based":
                        cb_frame = frame

                    fe_cov = learner_future_error_coverage(frame, fut_err, targets, k=top_n)
                    for lid, stats in fe_cov.items():
                        future_error_rows.append(
                            {
                                "estimator": est_name,
                                "cutoff": cutoff,
                                "policy": policy,
                                "learner_id": lid,
                                **stats,
                            }
                        )

                est_obs.append(
                    collect_within_kc_observations(
                        rules_frame, inputs, answers, cutoff, horizon, learner_ids
                    )
                )
                if est_name == "bkt":
                    kc_states_frame = pd.read_csv(
                        profile_dir / "learner_kc_state.csv",
                        dtype={"learner_id": "string", "kc_id": "string"},
                    )
                    default_bkt_frames[cutoff] = (
                        inputs,
                        kc_states_frame,
                        learner_ids,
                        rules_frame,
                        cb_frame,
                    )

            within_kc_obs_by_est[est_name] = est_obs

        # ---- Check 3: Threshold sensitivity sweep (BKT, 6 cutoffs) ---------
        sensitivity_rows = []
        for weak_thresh, min_ans in thresholds:
            print(
                f"[robustness] sensitivity sweep weak_threshold={weak_thresh:.2f}, min_answers={min_ans}",
                flush=True,
            )
            pair_learner_metrics = []
            pair_fe_rows = []
            pair_targeting_rows = []
            pair_within_obs = []
            tot_targeted_ans = tot_targeted_cor = 0
            tot_other_ans = tot_other_cor = 0
            tot_hits = tot_active = 0
            tot_pers = tot_learners = 0
            tot_flagged_pairs = 0
            tot_weak_learners = 0
            tot_rules_cov_sum = tot_rules_ev_sum = 0.0
            tot_rules_ev_n = 0
            tot_cb_cov_sum = 0.0

            with override_weak_thresholds(weak_thresh, min_ans):
                for cutoff in cutoffs:
                    base_inputs, kc_states_frame, learner_ids, base_rules, base_cb = (
                        default_bkt_frames[cutoff]
                    )
                    if (weak_thresh, min_ans) == default_pair:
                        inputs = base_inputs
                        rules_frame = base_rules
                        cb_frame = base_cb
                    else:
                        inputs = reclassify_inputs_for_thresholds(
                            base_inputs, kc_states_frame, weak_thresh, min_ans
                        )
                        rules_frame = recommend_all(inputs, "rules", top_n, seed=cutoff)
                        rules_frame = rules_frame[rules_frame["learner_id"].isin(learner_ids)]
                        # content_based depends only on observed_accuracy, not weak thresholds,
                        # so base_cb is unchanged, though its weak-KC coverage@5 shifts with weak_kcs(inputs).
                        cb_frame = base_cb

                    learner_id_set = set(learner_ids)
                    weak = weak_kcs(inputs, learner_ids)
                    targets = kc_target_activities(inputs.course)
                    upcoming = {
                        lid: done
                        for lid, done in next_activities(log, cutoff, horizon).items()
                        if lid in learner_id_set
                    }
                    fut_err = future_error_kcs(answers, cutoff, horizon, learner_ids)

                    tot_flagged_pairs += sum(
                        1
                        for lid in learner_ids
                        for st in inputs.learners[lid].kcs.values()
                        if st.concern == "evidence_based_concern"
                    )
                    tot_learners += len(learner_ids)
                    tot_pers += int(
                        rules_frame.loc[
                            rules_frame["basis"].isin(PERSONALISED_BASES), "learner_id"
                        ].nunique()
                    )

                    rules_ag = learner_agreement(rules_frame, upcoming, top_n)
                    tot_active += len(rules_ag)
                    tot_hits += sum(r["hit"] for r in rules_ag.values())

                    rules_cov = learner_coverage(rules_frame, weak, targets, top_n)
                    cb_cov = learner_coverage(cb_frame, weak, targets, top_n)
                    rules_cov_sums = coverage_sums(rules_cov)
                    cb_cov_sums = coverage_sums(cb_cov)
                    tot_weak_learners += rules_cov_sums["weak_kc_learners"]
                    tot_rules_cov_sum += rules_cov_sums["coverage_sum"]
                    tot_rules_ev_sum += rules_cov_sums["coverage_evidence_sum"]
                    tot_rules_ev_n += rules_cov_sums["weak_kc_learners_evidence"]
                    tot_cb_cov_sum += cb_cov_sums["coverage_sum"]

                    for policy_name, cov_dict in (("rules", rules_cov), ("content_based", cb_cov)):
                        for lid, c in cov_dict.items():
                            pair_learner_metrics.append(
                                {
                                    "estimator": "bkt",
                                    "cutoff": cutoff,
                                    "policy": policy_name,
                                    "learner_id": lid,
                                    "hit": None,
                                    "rr": None,
                                    "ndcg": None,
                                    "coverage": c["coverage"],
                                }
                            )

                    for policy_name, frame in (("rules", rules_frame), ("content_based", cb_frame)):
                        for lid, stats in learner_future_error_coverage(
                            frame, fut_err, targets, k=top_n
                        ).items():
                            pair_fe_rows.append(
                                {
                                    "estimator": "bkt",
                                    "cutoff": cutoff,
                                    "policy": policy_name,
                                    "learner_id": lid,
                                    **stats,
                                }
                            )

                    t_res = targeting_metrics(
                        rules_frame,
                        answers[answers["learner_id"].isin(learner_id_set)],
                        cutoff,
                        horizon_seconds=horizon,
                        per_learner=pair_targeting_rows,
                    )
                    tot_targeted_ans += t_res["targeted_answers"]
                    tot_targeted_cor += t_res["targeted_correct"]
                    tot_other_ans += t_res["other_answers"]
                    tot_other_cor += t_res["other_correct"]

                    pair_within_obs.append(
                        collect_within_kc_observations(
                            rules_frame, inputs, answers, cutoff, horizon, learner_ids
                        )
                    )

            cov_diffs = paired_differences(
                pd.DataFrame(pair_learner_metrics),
                reference="rules",
                reps=reps,
                seed=seed,
            )
            cov_row = cov_diffs[
                cov_diffs["policy"].eq("content_based") & cov_diffs["metric"].eq("coverage")
            ]
            cov_diff = float(cov_row["difference"].iloc[0]) if len(cov_row) else None
            cov_ci_lo = float(cov_row["ci_low"].iloc[0]) if len(cov_row) else None
            cov_ci_hi = float(cov_row["ci_high"].iloc[0]) if len(cov_row) else None

            fe_sum, fe_diff = summarize_future_error(
                pd.DataFrame(pair_fe_rows), reference="rules", reps=reps, seed=seed
            )
            fe_rules_val = (
                float(fe_sum.loc[fe_sum["policy"].eq("rules"), "future_error_coverage_at_5"].iloc[0])
                if not fe_sum.empty
                else None
            )
            fe_cb_val = (
                float(
                    fe_sum.loc[
                        fe_sum["policy"].eq("content_based"), "future_error_coverage_at_5"
                    ].iloc[0]
                )
                if not fe_sum.empty
                else None
            )
            fe_diff_row = fe_diff[
                fe_diff["policy"].eq("content_based")
                & fe_diff["metric"].eq("future_error_coverage")
            ]
            fe_diff_val = float(fe_diff_row["difference"].iloc[0]) if len(fe_diff_row) else None
            fe_ci_lo = float(fe_diff_row["ci_low"].iloc[0]) if len(fe_diff_row) else None
            fe_ci_hi = float(fe_diff_row["ci_high"].iloc[0]) if len(fe_diff_row) else None

            t_gap = targeting_difference(pair_targeting_rows, reps=reps, seed=seed)
            t_ci = t_gap["ci_95"] or [None, None]

            obs_concat = (
                pd.concat(pair_within_obs, ignore_index=True)
                if pair_within_obs
                else pd.DataFrame()
            )
            wkc = summarize_within_kc(obs_concat, "is_recommended", reps=reps, seed=seed)
            wkc_fw = wkc.get("within_kc_flagged_weighted", {})
            wkc_ci = wkc_fw.get("ci_95") or [None, None]

            sensitivity_rows.append(
                {
                    "weak_threshold": weak_thresh,
                    "min_answers": min_ans,
                    "is_default": (weak_thresh, min_ans) == default_pair,
                    "evidence_concern_pairs": int(tot_flagged_pairs),
                    "weak_kc_learner_cutoffs": int(tot_weak_learners),
                    "share_learners_personalised": _round_or_none(
                        tot_pers / tot_learners if tot_learners else None
                    ),
                    "rules_weak_kc_coverage_at_5": _round_or_none(
                        tot_rules_cov_sum / tot_weak_learners if tot_weak_learners else None
                    ),
                    "rules_weak_kc_coverage_evidence": _round_or_none(
                        tot_rules_ev_sum / tot_rules_ev_n if tot_rules_ev_n else None
                    ),
                    "content_based_weak_kc_coverage_at_5": _round_or_none(
                        tot_cb_cov_sum / tot_weak_learners if tot_weak_learners else None
                    ),
                    "rules_minus_cb_coverage": cov_diff,
                    "rules_minus_cb_coverage_ci_low": cov_ci_lo,
                    "rules_minus_cb_coverage_ci_high": cov_ci_hi,
                    "rules_future_error_coverage_at_5": fe_rules_val,
                    "content_based_future_error_coverage_at_5": fe_cb_val,
                    "rules_minus_cb_future_error": fe_diff_val,
                    "rules_minus_cb_future_error_ci_low": fe_ci_lo,
                    "rules_minus_cb_future_error_ci_high": fe_ci_hi,
                    "targeted_kc_later_accuracy": _round_or_none(
                        tot_targeted_cor / tot_targeted_ans if tot_targeted_ans else None
                    ),
                    "targeted_answers": int(tot_targeted_ans),
                    "other_kc_later_accuracy": _round_or_none(
                        tot_other_cor / tot_other_ans if tot_other_ans else None
                    ),
                    "other_answers": int(tot_other_ans),
                    "targeted_minus_other": t_gap["difference"],
                    "targeted_minus_other_ci_low": t_ci[0],
                    "targeted_minus_other_ci_high": t_ci[1],
                    "within_kc_diff_flagged_weighted": wkc_fw.get("difference"),
                    "within_kc_ci_low": wkc_ci[0],
                    "within_kc_ci_high": wkc_ci[1],
                    "within_kc_comparable_kcs": wkc.get("comparable_kcs", 0),
                    "rules_hit_at_5": _round_or_none(tot_hits / tot_active if tot_active else None),
                }
            )

    # ---- Finalize Check 1 JSON ---------------------------------------------
    within_kc_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cutoffs": cutoffs,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "bootstrap": {"reps": int(reps), "seed": int(seed), "unit": "learner"},
        "estimators": {},
    }
    for est_name, obs_list in within_kc_obs_by_est.items():
        obs_all = pd.concat(obs_list, ignore_index=True) if obs_list else pd.DataFrame()
        within_kc_payload["estimators"][est_name] = {
            "rules_recommended": summarize_within_kc(
                obs_all, "is_recommended", reps=reps, seed=seed
            ),
            "screened_weak_vs_all_taught": summarize_within_kc(
                obs_all, "is_screened_weak", reps=reps, seed=seed
            ),
            "screened_weak_vs_no_concern": summarize_within_kc(
                obs_all,
                "is_screened_weak",
                eligible_mask=(obs_all["is_screened_weak"] | obs_all["is_no_concern"])
                if not obs_all.empty
                else None,
                reps=reps,
                seed=seed,
            ),
        }

    # ---- Finalize Check 2 CSVs ---------------------------------------------
    fe_summary, fe_diffs = summarize_future_error(
        pd.DataFrame(future_error_rows), reference="rules", reps=reps, seed=seed
    )

    # ---- Finalize Check 3 CSV ----------------------------------------------
    sensitivity = pd.DataFrame(sensitivity_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "robustness_within_kc.json").write_text(
        json.dumps(within_kc_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    fe_summary.to_csv(output_dir / "robustness_future_error.csv", index=False)
    fe_diffs.to_csv(output_dir / "robustness_future_error_diff.csv", index=False)
    sensitivity.to_csv(output_dir / "robustness_sensitivity.csv", index=False)

    return within_kc_payload, fe_summary, fe_diffs, sensitivity


def _default_output_dir(site: str, course: str, workspace: CourseWorkspace) -> Path:
    if site == "ednet" and str(course) == "2001":
        return ROOT / "experiments" / "results" / "ednet_kt3"
    return workspace.evaluation / "robustness"


def _print_report(within_kc: dict, fe_summary: pd.DataFrame, fe_diffs: pd.DataFrame, sensitivity: pd.DataFrame):
    print("\n=== 1. WITHIN-KC SCREENING CHECK ===")
    for est_name, blocks in within_kc["estimators"].items():
        print(f"\n[Estimator: {est_name}]")
        for label, res in blocks.items():
            if res.get("empty"):
                print(f"  {label}: empty")
                continue
            raw = res["raw_pooled"]
            fw = res["within_kc_flagged_weighted"]
            unw = res["within_kc_unweighted"]
            lpm = res["kc_fixed_effects_lpm"]
            logit = res["kc_fixed_effects_logit"]
            print(
                f"  {label} (comparable KCs={res['comparable_kcs']}/{res['total_kcs_with_flagged']}, "
                f"flagged_ans={res['flagged_answers_comparable_kcs']}, "
                f"other_ans={res['other_answers_comparable_kcs']}, learners={res['learners']}):"
            )
            print(
                f"    Raw pooled:               {raw['flagged_accuracy']} vs {raw['other_accuracy']} "
                f"(diff {raw['difference']:+.4f}, 95% CI {raw['ci_95']})"
            )
            print(
                f"    Within-KC (flagged-wt):   {fw['flagged_accuracy']} vs {fw['counterfactual_other_accuracy']} "
                f"(diff {fw['difference']:+.4f}, 95% CI {fw['ci_95']})"
            )
            print(
                f"    Within-KC (unweighted):   {unw['flagged_accuracy']} vs {unw['other_accuracy']} "
                f"(diff {unw['difference']:+.4f}, 95% CI {unw['ci_95']})"
            )
            print(
                f"    KC-FE LPM (demeaned OLS): beta={lpm['beta']:+.4f}, 95% CI {lpm['ci_95']}"
            )
            print(
                f"    KC-FE Logit:              log-odds={logit['log_odds']:+.4f} {logit['log_odds_ci_95']}, "
                f"OR={logit['odds_ratio']:.4f} {logit['odds_ratio_ci_95']}, "
                f"AME={logit['avg_marginal_effect']:+.4f} {logit['avg_marginal_effect_ci_95']}"
            )

    print("\n=== 2. FUTURE-ERROR COVERAGE@5 ===")
    print(fe_summary.to_string(index=False))
    print("\n--- Paired differences (rules - baseline, future_error_coverage) ---")
    cov_d = fe_diffs[fe_diffs["metric"].eq("future_error_coverage")]
    print(cov_d.to_string(index=False))

    print("\n=== 3. THRESHOLD SENSITIVITY SWEEP (BKT, 6 CUTOFFS) ===")
    print(sensitivity.to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--site", default="ednet")
    parser.add_argument("--course", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cutoffs", type=int, default=6)
    parser.add_argument("--horizon-days", type=float, default=7.0)
    parser.add_argument("--top-n", type=int, default=rec_config.TOP_N)
    parser.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    workspace = CourseWorkspace.of(args.course, args.site)
    output_dir = args.output_dir or _default_output_dir(args.site, str(args.course), workspace)
    active_model_file = (
        workspace.active_model_file if workspace.active_model_file.is_file() else None
    )
    within_kc, fe_summary, fe_diffs, sensitivity = run_robustness(
        data_dir=workspace.data,
        output_dir=output_dir,
        n_cutoffs=args.cutoffs,
        horizon_days=args.horizon_days,
        top_n=args.top_n,
        active_model_file=active_model_file,
        reps=args.reps,
        seed=args.seed,
    )
    print(f"Wrote robustness results to {output_dir}")
    _print_report(within_kc, fe_summary, fe_diffs, sensitivity)


if __name__ == "__main__":
    main()
