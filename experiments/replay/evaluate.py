"""Offline replay: what would each policy have recommended at past moments?

    python -m recommender evaluate --cutoffs 6 --horizon-days 7

For each cutoff time T the whole pipeline is rebuilt as it would have looked
then (knowledge states up to T-1, learner model strictly before T), every
policy produces its top-N, and the lists are compared with what the learners
did in the following ``horizon``.

WHAT THE NUMBERS MEAN (and do not)

    precision / recall / ndcg @K the standard top-K ranking metrics over the
                                 same relevant set: the activities the learner
                                 opened in the horizon (binary relevance).
                                 Same caveat as hit / mrr.
    hit / mrr / first_next_hit   agreement with what learners did next. On
                                 simulated learners the simulator's own habits
                                 ("revise after failing") are baked in, so a
                                 rule that mirrors them agrees by construction.
                                 This is not evidence of benefit.
    weak-KC targeting            later accuracy on KCs recommended for
                                 remediation vs the learner's other KCs answered
                                 beyond a check-in before the cutoff (a KC seen
                                 only in a check-in is not yet taught, so it is
                                 not comparable; reported apart). Prediction-based
                                 flags are compared with the other not-yet-taught
                                 KCs. Shows whether flagged KCs really were weak.
                                 The strongest claim available offline.
    weak-KC coverage@K           share of a learner's weak KCs at the cutoff
                                 (evidence- or prediction-based concern) whose
                                 lesson or practice activity is in the top K,
                                 averaged over learners with a weak KC (report
                                 section 2.7). The rules use the same screening,
                                 so this shows they act on it, not that it is
                                 right; targeting checks that.
    rules - baseline intervals   paired differences on hit, reciprocal rank,
                                 NDCG and coverage per (cutoff, learner), with
                                 95 % intervals from a bootstrap over learners
                                 (policy_differences.csv).
    coverage / basis shares      how much of the output is personalised at all.
    stability                    overlap of a learner's list between cutoffs.

No learning gain is claimed: nobody followed these recommendations.

LEAKAGE CONTROLS

    estimator "bkt"     BKT has no trained weights, so states at T know nothing
                        after T. Scored on every learner.
    estimator "active"  the course's active trained estimator (fitted BKT or a
                        promoted deep model): fitted on the full period,
                        so its weights have seen the future of its training
                        learners. It is scored only on its held-out test
                        learners (split_assignments.csv).
"""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from knowledge_engine.phase import stage_name
from recommender import config, schemas
from recommender.generate import POLICIES, PERSONALISED_BASES, recommend_all
from recommender.inputs import load_inputs

DAY = 86_400
ACTIVITY_CATEGORIES = ("content_view", "quiz_attempt")
CHECKIN_ROLE = "checkin"  # collector quiz_role of a unit's check-in quiz
# Diagnostic quizzes taken before a unit's teaching: check-ins, and the unit
# placement quizzes of layout kc. Their answers are counted apart
# ("checkin_only") in the targeting check.
DIAGNOSTIC_ROLES = (CHECKIN_ROLE, "placement")


def _read(path, **kwargs):
    path = Path(path)
    return pd.read_csv(path, **kwargs) if path.is_file() else pd.DataFrame()


def load_activity_log(data_dir):
    """(learner_id, course_module_id, time): every lesson view and quiz attempt."""
    events = _read(Path(data_dir) / "learning_events.csv", dtype={"learner_id": str})
    if events.empty:
        return pd.DataFrame(columns=["learner_id", "course_module_id", "time"])
    if "event_category" in events.columns:
        events = events[events["event_category"].isin(ACTIVITY_CATEGORIES)]
    log = pd.DataFrame(
        {
            "learner_id": events["learner_id"].astype(str),
            "course_module_id": pd.to_numeric(events["course_module_id"], errors="coerce"),
            "time": pd.to_numeric(events["timestamp_unix"], errors="coerce"),
        }
    ).dropna()
    log["course_module_id"] = log["course_module_id"].astype(int)
    return log.sort_values(["learner_id", "time"], kind="mergesort").reset_index(drop=True)


def checkin_quiz_ids(data_dir):
    """Quiz activity ids of diagnostic quizzes (``DIAGNOSTIC_ROLES``: check-in
    or placement); empty for a course without roles."""
    catalog = _read(Path(data_dir) / "activity_catalog.csv")
    if catalog.empty or not {"activity_type", "activity_id", "quiz_role"} <= set(catalog.columns):
        return set()
    rows = catalog[catalog["activity_type"].eq("quiz") & catalog["quiz_role"].isin(DIAGNOSTIC_ROLES)]
    return set(pd.to_numeric(rows["activity_id"], errors="coerce").dropna().astype(int))


def load_answers(data_dir):
    """(learner_id, kc_id, time, correct, checkin); ``checkin`` = answered in a check-in quiz."""
    answers = _read(
        Path(data_dir) / "question_answer_events.csv",
        dtype={"learner_id": str, "kc_id": str},
    )
    if answers.empty:
        return pd.DataFrame(columns=["learner_id", "kc_id", "time", "correct", "checkin"])
    checkins = checkin_quiz_ids(data_dir)
    quiz = (
        pd.to_numeric(answers["quiz_id"], errors="coerce")
        if "quiz_id" in answers.columns
        else pd.Series(np.nan, index=answers.index)
    )
    return pd.DataFrame(
        {
            "learner_id": answers["learner_id"],
            "kc_id": answers["kc_id"],
            "time": pd.to_numeric(answers["timestamp"], errors="coerce"),
            "correct": pd.to_numeric(answers["correct"], errors="coerce"),
            "checkin": quiz.isin(checkins),
        }
    ).dropna(subset=["learner_id", "kc_id", "time", "correct"])


def choose_cutoffs(log, n_cutoffs):
    """Cutoff times spread evenly over the middle of the observed activity."""
    if log.empty or n_cutoffs < 1:
        return []
    quantiles = np.linspace(0.2, 0.8, n_cutoffs) if n_cutoffs > 1 else [0.5]
    return sorted({int(t) for t in np.quantile(log["time"].to_numpy(), quantiles)})


def next_activities(log, cutoff, horizon_seconds):
    """learner_id -> modules touched in [cutoff, cutoff + horizon), in order."""
    window = log[(log["time"] >= cutoff) & (log["time"] < cutoff + horizon_seconds)]
    result = {}
    for learner_id, group in window.groupby("learner_id", sort=False):
        result[learner_id] = list(dict.fromkeys(group["course_module_id"].tolist()))
    return result


def _top_lists(recommendations, k):
    return {
        learner_id: group.sort_values("rank")["course_module_id"].astype(int).tolist()[:k]
        for learner_id, group in recommendations.groupby("learner_id", sort=False)
    }


def learner_agreement(recommendations, upcoming, k=config.TOP_N):
    """One row per learner active in the horizon who has a list.

    Relevant items are the activities a learner opened in the horizon (binary
    relevance). Precision divides by k even when a list is shorter, recall by
    the number of relevant activities, and NDCG uses the ideal DCG of
    min(k, relevant) hits. Returns {learner_id: {hit, rr, first_next_hit,
    precision, recall, ndcg}}.
    """
    lists = _top_lists(recommendations, k)
    rows = {}
    for learner_id, done in upcoming.items():
        recommended = lists.get(learner_id)
        if not recommended:
            # An active learner with an empty list counts as a miss, as an
            # empty list counts as no coverage: no policy gains by staying silent.
            rows[learner_id] = {"hit": 0, "rr": 0.0, "first_next_hit": 0,
                                "precision": 0.0, "recall": 0.0, "ndcg": 0.0}
            continue
        done_set = set(done)
        ranks = [rank for rank, module in enumerate(recommended, 1) if module in done_set]
        ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(k, len(done_set)) + 1))
        rows[learner_id] = {
            "hit": int(bool(ranks)),
            "rr": 1.0 / ranks[0] if ranks else 0.0,
            "first_next_hit": int(done[0] in recommended),
            "precision": len(ranks) / k,
            "recall": len(ranks) / len(done_set),
            "ndcg": sum(1.0 / np.log2(rank + 1) for rank in ranks) / ideal,
        }
    return rows


def agreement_metrics(recommendations, upcoming, k=config.TOP_N):
    """Hit, MRR, first-next hit and P/R/NDCG@k summed over active learners.

    ``summarize`` divides the sums by the number of active learners.
    """
    rows = learner_agreement(recommendations, upcoming, k).values()
    return {
        "active_learners": len(rows),
        "hit": sum(r["hit"] for r in rows),
        "reciprocal_rank_sum": sum(r["rr"] for r in rows),
        "first_next_hit": sum(r["first_next_hit"] for r in rows),
        "precision_sum": sum(r["precision"] for r in rows),
        "recall_sum": sum(r["recall"] for r in rows),
        "ndcg_sum": sum(r["ndcg"] for r in rows),
    }


WEAK_BASES = {
    "evidence_based_concern": schemas.BASIS_EVIDENCE,
    "prediction_based_concern": schemas.BASIS_PREDICTION,
}


def weak_kcs(inputs, learner_ids):
    """learner_id -> {kc_id: basis} for KCs the learner model flags as weak."""
    result = {}
    for learner_id in learner_ids:
        learner = inputs.learners.get(learner_id)
        if learner is None:
            continue
        flagged = {
            kc_id: WEAK_BASES[state.concern]
            for kc_id, state in learner.kcs.items()
            if state.concern in WEAK_BASES
        }
        if flagged:
            result[learner_id] = flagged
    return result


def kc_target_activities(course):
    """kc_id -> modules that address the KC: its lesson and its practice activity.

    A course without practice quizzes (one check quiz per KC or per unit) uses
    the KC's check quiz as its practice activity.
    """
    targets = {}
    for kc_id in set(course.lesson_of_kc) | set(course.practice_of_kc) | set(course.quiz_of_kc):
        modules = {course.lesson_of_kc.get(kc_id)}
        modules.add(course.practice_of_kc.get(kc_id, course.quiz_of_kc.get(kc_id)))
        targets[kc_id] = {int(m) for m in modules if m is not None}
    return targets


def learner_coverage(recommendations, weak, targets, k=config.TOP_N):
    """Weak-KC coverage@k per learner with at least one weak KC.

    The share of the learner's weak KCs (``weak_kcs``) whose lesson or
    practice activity is in the learner's top k, overall and per basis.
    Returns {learner_id: {coverage, coverage_evidence, coverage_prediction}};
    a basis the learner has no weak KC of is None.
    """
    lists = _top_lists(recommendations, k)
    rows = {}
    for learner_id, flagged in weak.items():
        shown = set(lists.get(learner_id, []))
        covered = {kc: bool(targets.get(kc, set()) & shown) for kc in flagged}

        def share(kcs):
            return sum(covered[kc] for kc in kcs) / len(kcs) if kcs else None

        rows[learner_id] = {
            "coverage": share(list(flagged)),
            "coverage_evidence": share(
                [kc for kc, basis in flagged.items() if basis == schemas.BASIS_EVIDENCE]
            ),
            "coverage_prediction": share(
                [kc for kc, basis in flagged.items() if basis == schemas.BASIS_PREDICTION]
            ),
        }
    return rows


def coverage_sums(coverage_rows):
    """Sums of ``learner_coverage`` rows for the per-cutoff metrics table."""
    result = {}
    for key, count in (
        ("coverage", "weak_kc_learners"),
        ("coverage_evidence", "weak_kc_learners_evidence"),
        ("coverage_prediction", "weak_kc_learners_prediction"),
    ):
        values = [r[key] for r in coverage_rows.values() if r[key] is not None]
        result[count] = len(values)
        result[f"{key}_sum"] = float(sum(values))
    return result


PAIRED_METRICS = ("hit", "rr", "ndcg", "coverage")


def paired_differences(learner_metrics, reference="rules", reps=1000, seed=20261201):
    """Reference policy minus each other policy, with learner-bootstrap 95 % intervals.

    ``learner_metrics`` has one row per estimator, policy, cutoff and learner.
    For each metric the two policies are paired on (cutoff, learner) rows
    where both have a value; the difference is the mean over those rows.
    Learners, not rows, are resampled, because one learner's cutoffs are not
    independent. Percentile intervals.
    """
    rows = []
    if learner_metrics.empty:
        return pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    keys = ["cutoff", "learner_id"]
    for estimator, frame in learner_metrics.groupby("estimator", sort=False):
        ref = frame[frame["policy"].eq(reference)]
        if ref.empty:
            continue
        for policy in frame["policy"].unique():
            if policy == reference:
                continue
            other = frame[frame["policy"].eq(policy)]
            for metric in PAIRED_METRICS:
                pair = ref[keys + [metric]].merge(
                    other[keys + [metric]], on=keys, suffixes=("_ref", "_other")
                ).dropna()
                if pair.empty:
                    continue
                pair["diff"] = pair[f"{metric}_ref"] - pair[f"{metric}_other"]
                per_learner = pair.groupby("learner_id")["diff"].agg(["sum", "count"])
                sums, counts = per_learner["sum"].to_numpy(), per_learner["count"].to_numpy()
                draws = rng.integers(0, len(sums), size=(reps, len(sums)))
                boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
                low, high = np.percentile(boot, [2.5, 97.5])
                rows.append(
                    {
                        "estimator": estimator,
                        "reference": reference,
                        "policy": policy,
                        "metric": metric,
                        "reference_mean": round(float(pair[f"{metric}_ref"].mean()), 4),
                        "policy_mean": round(float(pair[f"{metric}_other"].mean()), 4),
                        "difference": round(float(pair["diff"].mean()), 4),
                        "ci_low": round(float(low), 4),
                        "ci_high": round(float(high), 4),
                        "paired_rows": int(len(pair)),
                        "learners": int(len(sums)),
                        "reps": reps,
                        "seed": seed,
                    }
                )
    return pd.DataFrame(rows)


def targeting_metrics(recommendations, answers, cutoff, horizon_seconds=None, per_learner=None):
    """Later answers on flagged KCs vs comparable KCs of the same learner.

    A KC is *taught* for a learner when it has an answer before the cutoff
    outside a check-in quiz (``answers["checkin"]``; a course without quiz
    roles has none, so every answered KC counts as taught). A KC answered
    only in a check-in was placed, not taught, and is easier to get wrong for
    everyone, so it is no fair comparison for a KC flagged on evidence.

    Per learner with a remediation item: the KCs named by those items are
    "targeted"; the learner's other taught KCs are "other". The learner's
    other KCs answered only in a check-in are counted apart ("checkin_only")
    so the report shows what was left out. If the flags carry information,
    accuracy on targeted KCs is lower than on "other".

    Prediction-based items name KCs the learner has not been taught yet; they
    are compared with the learner's other not-yet-taught KCs ("untaught",
    check-in-only or never answered). The answers counted are those in the
    horizon after the cutoff (``[cutoff, cutoff + horizon)``; None: every later
    answer), the window the other metrics use.

    Only KCs the learner had been taught count as "targeted": a prerequisite
    lesson for a KC never answered names no measured weakness. ``per_learner``
    (a list) receives one row per learner with a remediation item, for the
    learner-bootstrap interval of the difference (``targeting_difference``).
    """
    is_checkin = (
        answers["checkin"].astype(bool)
        if "checkin" in answers.columns
        else pd.Series(False, index=answers.index)
    )
    before = answers["time"] < cutoff
    window = ~before
    if horizon_seconds is not None:
        window &= answers["time"] < cutoff + horizon_seconds
    after = answers[window]
    taught = answers[before & ~is_checkin].groupby("learner_id")["kc_id"].agg(set).to_dict()
    answered = answers[before].groupby("learner_id")["kc_id"].agg(set).to_dict()
    result = {
        key: 0
        for key in (
            "targeted_answers", "targeted_correct", "other_answers", "other_correct",
            "checkin_only_answers", "checkin_only_correct",
            "predicted_answers", "predicted_correct", "untaught_answers", "untaught_correct",
        )
    }
    flagged = recommendations[recommendations["kc_id"].notna()]
    remediation = (
        # Weakness flags only: the absence refresher names the KC studied
        # last, not a weak one, so it is no flag of weakness.
        flagged[
            flagged["reason_code"].isin(schemas.REMEDIATION_CODES)
            & flagged["reason_code"].ne(schemas.REFRESH_AFTER_ABSENCE)
        ]
        .groupby("learner_id")["kc_id"].agg(set).to_dict()
    )
    predicted = (
        flagged[flagged["basis"].eq(schemas.BASIS_PREDICTION)]
        .groupby("learner_id")["kc_id"].agg(set).to_dict()
    )

    def add(prefix, group, mask):
        result[f"{prefix}_answers"] += int(mask.sum())
        result[f"{prefix}_correct"] += int(group.loc[mask, "correct"].sum())

    for learner_id, group in after.groupby("learner_id", sort=False):
        known = taught.get(learner_id, set())
        placed_only = answered.get(learner_id, set()) - known
        targets = remediation.get(learner_id)
        if targets:
            measured = targets & known
            targeted, other = group["kc_id"].isin(measured), group["kc_id"].isin(known - targets)
            add("targeted", group, targeted)
            add("other", group, other)
            add("checkin_only", group, group["kc_id"].isin(placed_only - targets))
            if per_learner is not None:
                per_learner.append({
                    "learner_id": learner_id, "cutoff": cutoff,
                    "targeted_answers": int(targeted.sum()),
                    "targeted_correct": int(group.loc[targeted, "correct"].sum()),
                    "other_answers": int(other.sum()),
                    "other_correct": int(group.loc[other, "correct"].sum()),
                })
        guesses = predicted.get(learner_id)
        if guesses:
            add("predicted", group, group["kc_id"].isin(guesses))
            add("untaught", group, ~group["kc_id"].isin(known | guesses))
    return result


def targeting_difference(rows, reps=1000, seed=20261201):
    """Later accuracy on targeted minus other KCs, pooled over cutoffs, with a
    95 % interval from resampling learners (a learner's cutoffs stay together,
    so overlapping windows of one learner are not counted as independent).
    """
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"difference": None, "ci_95": None, "learners": 0}
    per = frame.groupby("learner_id")[
        ["targeted_answers", "targeted_correct", "other_answers", "other_correct"]
    ].sum()
    values = per.to_numpy(dtype=float)

    def gap(sums):
        if sums[0] == 0 or sums[2] == 0:
            return np.nan
        return sums[1] / sums[0] - sums[3] / sums[2]

    point = gap(values.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(reps, len(values)))
    boot = np.array([gap(values[d].sum(axis=0)) for d in draws])
    boot = boot[~np.isnan(boot)]
    return {
        "difference": None if np.isnan(point) else round(float(point), 4),
        "ci_95": [round(float(np.percentile(boot, q)), 4) for q in (2.5, 97.5)] if len(boot) else None,
        "learners": int(len(values)),
    }


def coverage_metrics(recommendations, learner_ids):
    personalised = recommendations[recommendations["basis"].isin(PERSONALISED_BASES)]
    counts = recommendations["basis"].value_counts()
    return {
        "learners": len(learner_ids),
        "learners_with_list": int(recommendations["learner_id"].nunique()),
        "learners_with_personalised_item": int(personalised["learner_id"].nunique()),
        "rows": int(len(recommendations)),
        **{f"rows_{basis}": int(counts.get(basis, 0)) for basis in schemas.BASES},
    }


def stability(previous, current):
    """Mean Jaccard overlap of each learner's list with the previous cutoff's."""
    if previous is None:
        return None, 0
    earlier = previous.groupby("learner_id")["course_module_id"].agg(set).to_dict()
    overlaps = []
    for learner_id, modules in current.groupby("learner_id")["course_module_id"].agg(set).items():
        old = earlier.get(learner_id)
        if old:
            overlaps.append(len(old & modules) / len(old | modules))
    return (float(np.mean(overlaps)) if overlaps else None), len(overlaps)


def _held_out_learners(split_file):
    if split_file is None:
        return None
    split = _read(split_file, dtype={"learner_id": str})
    if split.empty or not {"learner_id", "split"} <= set(split.columns):
        return None
    return set(split.loc[split["split"].eq("test"), "learner_id"])


def _snapshot(data_dir, work_dir, cutoff, force_estimator, active_model_file):
    """Rebuild knowledge states and the learner model as of ``cutoff``."""
    from knowledge_engine.estimate import estimate
    from learner_model.builder import build_complete_learner_model

    states_dir, profile_dir = work_dir / "states", work_dir / "profiles"
    # The engine's cutoff is inclusive, the collector frames' strict: T-1 and T
    # describe the same instant.
    estimate(
        data_dir,
        states_dir,
        as_of=cutoff - 1,
        active_model_file=active_model_file,
        force_estimator=force_estimator,
    )
    build_complete_learner_model(
        data_dir=data_dir,
        output_dir=profile_dir,
        knowledge_state_file=states_dir / "learner_kc_state.csv",
        as_of=cutoff,
    )
    return load_inputs(profile_dir, data_dir)


def learner_population(data_dir):
    """'simulated', 'real' or 'mixed' from the roster's is_simulated flags."""
    roster = _read(Path(data_dir) / "learner_roster.csv")
    if roster.empty or "is_simulated" not in roster.columns:
        return "unknown"
    flags = set(pd.to_numeric(roster["is_simulated"], errors="coerce").dropna().astype(int))
    if flags == {1}:
        return "simulated"
    if flags == {0}:
        return "real"
    return "mixed" if flags else "unknown"


def _source(data_dir):
    path = Path(data_dir) / "collection_manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("source")


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def evaluate(
    data_dir,
    output_dir,
    n_cutoffs=6,
    horizon_days=7.0,
    top_n=config.TOP_N,
    estimators=("bkt", "active"),
    policies=POLICIES,
    work_dir=None,
    split_file=None,
    active_model_file=None,
):
    """Run the replay; write metrics.csv, report.md and manifest.json.

    ``active_model_file`` is the course's estimator decision (None: BKT only);
    ``split_file`` the deep model's learner split, which marks its held-out
    learners (default: the course's ``kt/processed/split_assignments.csv``).
    """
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

    notes, variants = [], []
    for estimator in estimators:
        if estimator == "bkt":
            variants.append(("bkt", "bkt", None))
            continue
        if active.get("estimator") == "bkt_fitted":
            # Fitted BKT is a trained estimator too: its per-KC parameters saw
            # the whole period, so it is scored on the held-out learners only.
            held_out = _held_out_learners(split_file)
            if held_out:
                variants.append(("bkt_fitted", None, held_out))
            else:
                notes.append(f"Estimator 'bkt_fitted' skipped: no held-out learners in {split_file}.")
            continue
        if active.get("phase") != 3:
            notes.append(
                "Estimator 'active' skipped: no deep model is promoted, so it "
                "would equal the BKT variant."
            )
            continue
        held_out = _held_out_learners(split_file)
        if not held_out:
            notes.append(
                f"Estimator 'active' skipped: no held-out learners found in {split_file}; "
                "scoring a trained model on its own training learners would leak the future."
            )
            continue
        variants.append(("active", None, held_out))

    temp = None
    if work_dir is None:
        temp = tempfile.TemporaryDirectory(prefix="recommender_eval_")
        work_dir = Path(temp.name)
    rows, per_learner, practice_fallback = [], [], False
    targeting_rows = {}
    try:
        for name, force_estimator, scope in variants:
            previous = {}
            for cutoff in cutoffs:
                inputs = _snapshot(
                    data_dir,
                    Path(work_dir) / name / str(cutoff),
                    cutoff,
                    force_estimator,
                    active_model_file,
                )
                upcoming = next_activities(log, cutoff, horizon)
                learner_ids = [
                    lid for lid in inputs.learners if scope is None or lid in scope
                ]
                weak = weak_kcs(inputs, learner_ids)
                targets = kc_target_activities(inputs.course)
                practice_fallback = practice_fallback or not inputs.course.practice_of_kc
                for policy in policies:
                    frame = recommend_all(inputs, policy, top_n, seed=cutoff)
                    frame = frame[frame["learner_id"].isin(learner_ids)]
                    scoped_upcoming = {
                        lid: done for lid, done in upcoming.items() if lid in set(learner_ids)
                    }
                    overlap, compared = stability(previous.get(policy), frame)
                    previous[policy] = frame
                    agreement = learner_agreement(frame, scoped_upcoming, top_n)
                    coverage = learner_coverage(frame, weak, targets, top_n)
                    for lid in sorted(set(agreement) | set(coverage)):
                        a, c = agreement.get(lid, {}), coverage.get(lid, {})
                        per_learner.append(
                            {
                                "estimator": name,
                                "cutoff": cutoff,
                                "policy": policy,
                                "learner_id": lid,
                                "hit": a.get("hit"),
                                "rr": a.get("rr"),
                                "ndcg": a.get("ndcg"),
                                "coverage": c.get("coverage"),
                                "coverage_evidence": c.get("coverage_evidence"),
                                "coverage_prediction": c.get("coverage_prediction"),
                            }
                        )
                    rows.append(
                        {
                            "estimator": name,
                            "cutoff": cutoff,
                            "cutoff_utc": pd.Timestamp(cutoff, unit="s", tz="UTC").isoformat(),
                            "policy": policy,
                            **coverage_metrics(frame, learner_ids),
                            **agreement_metrics(frame, scoped_upcoming, top_n),
                            **coverage_sums(coverage),
                            **targeting_metrics(
                                frame, answers[answers["learner_id"].isin(learner_ids)], cutoff,
                                horizon_seconds=horizon,
                                per_learner=targeting_rows.setdefault((name, policy), []),
                            ),
                            "stability_jaccard": overlap,
                            "stability_learners": compared,
                        }
                    )
    finally:
        if temp is not None:
            temp.cleanup()

    metrics = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    summary = summarize(metrics)
    gaps = {key: targeting_difference(value) for key, value in targeting_rows.items()}
    if not summary.empty:
        summary["targeted_minus_other"] = [
            gaps.get((e, p), {}).get("difference") for e, p in zip(summary["estimator"], summary["policy"])
        ]
        summary["targeted_minus_other_ci_95"] = [
            json.dumps(gaps.get((e, p), {}).get("ci_95"))
            for e, p in zip(summary["estimator"], summary["policy"])
        ]
    summary.to_csv(output_dir / "summary.csv", index=False)
    learner_metrics = pd.DataFrame(
        per_learner,
        columns=[
            "estimator", "cutoff", "policy", "learner_id", "hit", "rr", "ndcg",
            "coverage", "coverage_evidence", "coverage_prediction",
        ],
    )
    learner_metrics.to_csv(output_dir / "learner_metrics.csv", index=False)
    differences = paired_differences(learner_metrics)
    differences.to_csv(output_dir / "policy_differences.csv", index=False)
    if practice_fallback:
        notes.append(
            "Weak-KC coverage: the course has no practice quizzes, so a KC's check "
            "quiz counts as its practice activity."
        )
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "recommender_version": config.RECOMMENDER_VERSION,
        "cutoffs": cutoffs,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "policies": list(policies),
        "estimators": [name for name, _, _ in variants],
        "held_out_learners": {
            name: (None if scope is None else len(scope)) for name, _, scope in variants
        },
        "active_model": {
            key: active.get(key) for key in ("phase", "estimator", "training_population")
        },
        "notes": notes,
        "learner_population": learner_population(data_dir),
        "data_source": _source(data_dir) or "moodle",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = render_report(summary, manifest, differences)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def summarize(metrics):
    """Pool the per-cutoff counts into one row per estimator and policy."""
    if metrics.empty:
        return pd.DataFrame()
    rows = []
    for (estimator, policy), group in metrics.groupby(["estimator", "policy"], sort=False):
        total = group.sum(numeric_only=True)
        stable = group.dropna(subset=["stability_jaccard"])
        rows.append(
            {
                "estimator": estimator,
                "policy": policy,
                "cutoffs": int(group["cutoff"].nunique()),
                "learners": int(group["learners"].max()),
                "active_learner_cutoffs": int(total["active_learners"]),
                "hit_at_n": _rate(total["hit"], total["active_learners"]),
                "mrr": _rate(total["reciprocal_rank_sum"], total["active_learners"]),
                "first_next_hit": _rate(total["first_next_hit"], total["active_learners"]),
                "precision_at_n": _rate(total["precision_sum"], total["active_learners"]),
                "recall_at_n": _rate(total["recall_sum"], total["active_learners"]),
                "ndcg_at_n": _rate(total["ndcg_sum"], total["active_learners"]),
                "share_learners_personalised": _rate(
                    total["learners_with_personalised_item"], total["learners"]
                ),
                "share_rows_evidence": _rate(total["rows_evidence"], total["rows"]),
                "share_rows_prediction": _rate(total["rows_prediction"], total["rows"]),
                "share_rows_course_order": _rate(total["rows_course_order"], total["rows"]),
                "targeted_kc_later_accuracy": _rate(
                    total["targeted_correct"], total["targeted_answers"]
                ),
                "other_kc_later_accuracy": _rate(total["other_correct"], total["other_answers"]),
                "targeted_answers": int(total["targeted_answers"]),
                "other_answers": int(total["other_answers"]),
                "checkin_only_kc_later_accuracy": _rate(
                    total["checkin_only_correct"], total["checkin_only_answers"]
                ),
                "checkin_only_answers": int(total["checkin_only_answers"]),
                "predicted_kc_later_accuracy": _rate(
                    total["predicted_correct"], total["predicted_answers"]
                ),
                "untaught_kc_later_accuracy": _rate(
                    total["untaught_correct"], total["untaught_answers"]
                ),
                "predicted_answers": int(total["predicted_answers"]),
                "untaught_answers": int(total["untaught_answers"]),
                "weak_kc_coverage_at_n": _rate(total.get("coverage_sum", 0), total.get("weak_kc_learners", 0)),
                "weak_kc_learner_cutoffs": int(total.get("weak_kc_learners", 0)),
                "weak_kc_coverage_evidence": _rate(
                    total.get("coverage_evidence_sum", 0), total.get("weak_kc_learners_evidence", 0)
                ),
                "weak_kc_coverage_prediction": _rate(
                    total.get("coverage_prediction_sum", 0), total.get("weak_kc_learners_prediction", 0)
                ),
                "stability_jaccard": (
                    round(
                        float(
                            np.average(
                                stable["stability_jaccard"], weights=stable["stability_learners"]
                            )
                        ),
                        4,
                    )
                    if len(stable) and stable["stability_learners"].sum()
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def _table(frame, columns):
    def cell(value):
        return "–" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame[columns].itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return lines


def _differences_section(differences):
    if differences is None or differences.empty:
        return []
    frame = differences.copy()
    frame["interval"] = [
        f"[{low}, {high}]" for low, high in zip(frame["ci_low"], frame["ci_high"])
    ]
    reference = frame["reference"].iloc[0]
    return [
        f"## `{reference}` against each baseline, with 95 % intervals",
        "",
        f"Mean of `{reference}` minus the baseline over the same (cutoff, learner) rows;",
        "intervals from a bootstrap over learners (percentile, "
        f"{int(frame['reps'].iloc[0])} resamples, seed {int(frame['seed'].iloc[0])}). An",
        "interval that excludes 0 marks a difference larger than learner sampling noise",
        "in this data; it says nothing about learners outside it. `rr` is the",
        "reciprocal rank (its mean is the MRR).",
        "",
        *_table(
            frame,
            [
                "estimator", "metric", "policy", "reference_mean", "policy_mean",
                "difference", "interval", "learners",
            ],
        ),
        "",
    ]


def _population_caveat(manifest):
    population = manifest.get("learner_population")
    if population == "simulated" or population == "mixed":
        return [
            "Simulated learners describe the simulator: it makes learners revise after",
            "failing and move forward in course order, so policies built on the same",
            "habits agree by construction.",
        ]
    if population == "real" and manifest.get("data_source") not in (None, "moodle"):
        return [
            f"Real learners from a public log (`{manifest.get('data_source')}`), converted",
            "into an offline course workspace. They navigated with another system (its",
            "own recommender and menus), so agreement favours policies that copy the",
            "cohort's habits (popularity, item-CF). The course order of the workspace is",
            "synthetic: course-order results are not meaningful there.",
        ]
    return []


def render_report(summary, manifest, differences=None):
    lines = [
        "# Recommender offline replay",
        "",
        f"- Generated: `{manifest['generated_at']}`; recommender `{manifest['recommender_version']}`",
        f"- {len(manifest['cutoffs'])} cutoffs, horizon {manifest['horizon_days']} days, "
        f"top {manifest['top_n']}",
        f"- Active estimator: {stage_name(manifest['active_model'].get('phase'))} "
        f"({manifest['active_model'].get('estimator')}), trained on "
        f"`{manifest['active_model'].get('training_population')}` learners",
        *[f"- Note: {note}" for note in manifest["notes"]],
        "",
        f"- Learners: {manifest.get('learner_population', 'unknown')}; data source "
        f"`{manifest.get('data_source', 'moodle')}`",
        "",
        "Learners in this replay did not see any recommendation. Nothing below is",
        "evidence that recommendations help.",
        *_population_caveat(manifest),
        "",
    ]
    if summary.empty:
        return "\n".join(lines + ["No estimator variant could be evaluated.", ""])
    lines += [
        "## Agreement with what learners did next",
        "",
        "Share of active learner-cutoffs where a recommended activity was among the",
        "learner's next activities (`hit_at_n`), its reciprocal rank (`mrr`), and where",
        "the learner's very next activity was in the list (`first_next_hit`). It",
        "measures agreement with what learners did, not whether it helped them.",
        "",
        *_table(summary, ["estimator", "policy", "active_learner_cutoffs", "hit_at_n", "mrr", "first_next_hit"]),
        "",
        "Standard top-N ranking metrics over the same relevant set (the activities",
        "opened in the horizon, binary relevance): precision, recall and NDCG at N.",
        "Same caveat: they measure agreement with the learners' navigation.",
        "",
        *_table(summary, ["estimator", "policy", "precision_at_n", "recall_at_n", "ndcg_at_n"]),
        "",
        "## Were the flagged KCs really weak?",
        "",
        "Later accuracy on KCs named by remediation items against the learner's other",
        "KCs answered beyond a check-in before the cutoff (`other`). KCs answered only",
        "in a check-in are placed, not taught, so they are not comparable and are shown",
        "apart (`checkin_only`). KCs named by prediction-based items are compared with",
        "the learner's other not-yet-taught KCs (`untaught`). Lower on the flagged side",
        "means the flags carry information. Baselines flag no KC. Answers in the",
        "horizon after each cutoff; flagged KCs the learner had not been taught are",
        "left out. The interval of the difference resamples learners (1,000 times).",
        "",
        *_table(
            summary[summary["policy"].eq("rules")],
            [
                "estimator", "targeted_kc_later_accuracy", "targeted_answers",
                "other_kc_later_accuracy", "other_answers", "targeted_minus_other",
                "targeted_minus_other_ci_95",
                "checkin_only_kc_later_accuracy", "checkin_only_answers",
            ],
        ),
        "",
        *_table(
            summary[summary["policy"].eq("rules")],
            [
                "estimator", "predicted_kc_later_accuracy", "predicted_answers",
                "untaught_kc_later_accuracy", "untaught_answers",
            ],
        ),
        "",
        "## Do the lists reach the learners' weak KCs?",
        "",
        "Weak-KC coverage@N: the share of a learner's weak KCs at the cutoff (evidence-",
        "or prediction-based concern in the learner model) whose lesson or practice",
        "activity is in the top N, averaged over learner-cutoffs with at least one weak",
        "KC. The rules use the same screening, so this shows that they act on it, not",
        "that the screening is right; the table above checks that.",
        "",
        *_table(
            summary,
            [
                "estimator", "policy", "weak_kc_learner_cutoffs", "weak_kc_coverage_at_n",
                "weak_kc_coverage_evidence", "weak_kc_coverage_prediction",
            ],
        ),
        "",
        *_differences_section(differences),
        "## How much is personalised, and how stable",
        "",
        *_table(
            summary,
            [
                "estimator", "policy", "share_learners_personalised", "share_rows_evidence",
                "share_rows_prediction", "share_rows_course_order", "stability_jaccard",
            ],
        ),
        "",
        "## Limits",
        "",
        "- Rules, thresholds and slot sizes are design choices, not calibrated.",
        "- The 'active' estimator is scored on its held-out learners only; BKT on all.",
        "- Flagged KCs are chosen for low past accuracy, so part of their lower later",
        "  accuracy is the KC simply being harder for everyone, not this learner's gap.",
        "- Any effect of lessons on simulated answers is a generator assumption.",
        "- content_based and item_cf are reference implementations of their families",
        "  (KC dimension/unit similarity; item-item cosine within one population),",
        "  untuned, with explicit fallbacks (course order / popularity) for learners",
        "  without answers or history.",
        "",
    ]
    return "\n".join(lines)
