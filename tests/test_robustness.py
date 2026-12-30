"""Unit tests for experiments.replay.robustness."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from experiments.replay.robustness import (
    collect_within_kc_observations,
    fit_kc_fixed_effects_logit,
    future_error_kcs,
    learner_future_error_coverage,
    override_weak_thresholds,
    reclassify_inputs_for_thresholds,
    summarize_future_error,
    summarize_within_kc,
)
from recommender import config as rec_config
from recommender import schemas


def _recs(rows):
    frame = pd.DataFrame(
        rows, columns=["learner_id", "rank", "course_module_id", "kc_id", "reason_code"]
    )
    frame["basis"] = frame["reason_code"].map(schemas.REASON_CODES)
    return frame


def test_kc_fixed_effects_logit_matches_sklearn():
    """Exact profile-MLE KC-fixed-effects logit matches unpenalized sklearn LogisticRegression."""
    # 3 comparable KCs with different baseline difficulties and a true negative flag effect.
    n1 = np.array([20.0, 30.0, 15.0, 10.0])
    c1 = np.array([6.0, 18.0, 4.0, 10.0])  # last KC all 1s -> uninformative
    n0 = np.array([40.0, 25.0, 35.0, 10.0])
    c0 = np.array([22.0, 20.0, 21.0, 10.0])

    ours = fit_kc_fixed_effects_logit(n1, c1, n0, c0)
    assert ours["kcs_used"] == 3
    assert ours["answers_used"] == int((n1[:3] + n0[:3]).sum())

    # Build expanded design matrix [flagged, kc0, kc1, kc2] on informative KCs.
    X_rows, y_rows = [], []
    for k in range(3):
        for flag, n, c in ((1, int(n1[k]), int(c1[k])), (0, int(n0[k]), int(c0[k]))):
            kc_vec = [1.0 if j == k else 0.0 for j in range(3)]
            for _ in range(c):
                X_rows.append([float(flag), *kc_vec])
                y_rows.append(1)
            for _ in range(n - c):
                X_rows.append([float(flag), *kc_vec])
                y_rows.append(0)
    clf = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=5000, tol=1e-10)
    clf.fit(np.array(X_rows), np.array(y_rows))
    beta_sklearn = float(clf.coef_[0, 0])

    assert ours["log_odds"] == pytest.approx(beta_sklearn, abs=1e-4)
    assert ours["odds_ratio"] == pytest.approx(np.exp(beta_sklearn), abs=1e-4)
    assert ours["log_odds"] < 0
    assert ours["avg_marginal_effect"] < 0


def test_within_kc_separates_kc_difficulty_confounding_from_true_weakness():
    """Pure KC-difficulty confounding gives ~0 within-KC gap despite a large raw pooled gap."""
    # Confounded case: K_hard has 0.40 accuracy for everyone; K_easy has 0.80 for everyone.
    # Flagged learners mostly appear on K_hard, non-flagged mostly on K_easy.
    rows_conf = []
    for i in range(20):
        lid = f"u{i}"
        # Every learner on K_hard gets 2/5 correct whether flagged or not;
        # every learner on K_easy gets 4/5 correct whether flagged or not.
        is_hard_flag = i < 15
        is_easy_flag = i < 2
        for c in [1, 1, 0, 0, 0]:
            rows_conf.append(
                {"cutoff": 1, "learner_id": lid, "kc_id": "K_hard", "correct": c, "flag": is_hard_flag}
            )
        for c in [1, 1, 1, 1, 0]:
            rows_conf.append(
                {"cutoff": 1, "learner_id": lid, "kc_id": "K_easy", "correct": c, "flag": is_easy_flag}
            )
    res_conf = summarize_within_kc(pd.DataFrame(rows_conf), "flag", reps=200, seed=7)
    # Raw pooled looks strongly negative (~0.45 vs ~0.71) due to KC difficulty mix.
    assert res_conf["raw_pooled"]["difference"] < -0.20
    # Within-KC estimators are identically 0.0!
    assert res_conf["within_kc_flagged_weighted"]["difference"] == pytest.approx(0.0, abs=1e-4)
    assert res_conf["within_kc_unweighted"]["difference"] == pytest.approx(0.0, abs=1e-4)
    assert res_conf["kc_fixed_effects_lpm"]["beta"] == pytest.approx(0.0, abs=1e-4)
    assert res_conf["kc_fixed_effects_logit"]["log_odds"] == pytest.approx(0.0, abs=1e-4)

    # True within-KC weakness: on both KCs, flagged learners score 0.30 lower than non-flagged.
    rows_true = []
    for i in range(30):
        lid = f"v{i}"
        flagged = i < 15
        for kc, base_c in (("K1", 8), ("K2", 6)):
            c_count = base_c - (3 if flagged else 0)
            for idx in range(10):
                rows_true.append(
                    {
                        "cutoff": 1,
                        "learner_id": lid,
                        "kc_id": kc,
                        "correct": int(idx < c_count),
                        "flag": flagged,
                    }
                )
    res_true = summarize_within_kc(pd.DataFrame(rows_true), "flag", reps=300, seed=7)
    assert res_true["comparable_kcs"] == 2
    assert res_true["within_kc_flagged_weighted"]["difference"] == pytest.approx(-0.30, abs=1e-4)
    assert res_true["within_kc_unweighted"]["difference"] == pytest.approx(-0.30, abs=1e-4)
    assert res_true["kc_fixed_effects_lpm"]["beta"] == pytest.approx(-0.30, abs=1e-4)
    assert res_true["within_kc_flagged_weighted"]["ci_95"][1] < 0
    assert res_true["kc_fixed_effects_logit"]["log_odds_ci_95"][1] < 0
    assert res_true["kc_fixed_effects_logit"]["odds_ratio"] < 1.0


def test_collect_within_kc_respects_cutoff_horizon_and_taught_filter():
    """Only taught KCs answered in [cutoff, cutoff + horizon) are collected; absence refresher ignored."""
    answers = pd.DataFrame(
        {
            "learner_id": ["a"] * 7,
            "kc_id": ["K1", "K2", "K3", "K1", "K2", "K3", "K1"],
            # K1 taught (t=10), K2 taught (t=20), K3 checkin-only (t=30)
            # Future window [100, 200): K1 at 120, K2 at 130, K3 at 140; K1 at 250 is past horizon.
            "time": [10, 20, 30, 120, 130, 140, 250],
            "correct": [0, 1, 0, 0, 1, 0, 1],
            "checkin": [False, False, True, False, False, False, False],
        }
    )
    recs = _recs(
        [
            ("a", 1, 10, "K1", schemas.REVIEW_WEAK_KC),
            ("a", 2, 20, "K2", schemas.REFRESH_AFTER_ABSENCE),  # must NOT count as flagged weak
        ]
    )
    inputs = SimpleNamespace(
        learners={
            "a": SimpleNamespace(
                kcs={
                    "K1": SimpleNamespace(concern="evidence_based_concern"),
                    "K2": SimpleNamespace(concern="no_current_concern"),
                    "K3": SimpleNamespace(concern="insufficient_evidence"),
                }
            )
        }
    )
    obs = collect_within_kc_observations(recs, inputs, answers, cutoff=100, horizon_seconds=100, learner_ids=["a"])
    assert len(obs) == 2
    by_kc = obs.set_index("kc_id")
    assert set(by_kc.index) == {"K1", "K2"}  # K3 excluded (checkin-only), t=250 excluded (past horizon)
    assert bool(by_kc.loc["K1", "is_recommended"]) is True
    assert bool(by_kc.loc["K1", "is_screened_weak"]) is True
    assert bool(by_kc.loc["K2", "is_recommended"]) is False
    assert bool(by_kc.loc["K2", "is_no_concern"]) is True


def test_future_error_coverage_and_paired_bootstrap():
    """Future-error target uses strictly future incorrect answers and pairs policies per (cutoff, learner)."""
    answers = pd.DataFrame(
        {
            "learner_id": ["a", "a", "a", "b", "b", "c"],
            "kc_id": ["K1", "K2", "K3", "K1", "K2", "K1"],
            # a: K1 wrong before cutoff (ignored), K2 wrong in window, K3 right in window
            # b: K1 wrong in window, K2 wrong in window
            # c: K1 wrong after horizon (ignored)
            "time": [50, 110, 120, 130, 140, 500],
            "correct": [0, 0, 1, 0, 0, 0],
            "checkin": [False] * 6,
        }
    )
    fut = future_error_kcs(answers, cutoff=100, horizon_seconds=100, learner_ids=["a", "b", "c"])
    assert fut == {"a": {"K2"}, "b": {"K1", "K2"}}

    targets = {"K1": {10, 11}, "K2": {20, 21}, "K3": {30, 31}}
    recs_rules = _recs(
        [
            ("a", 1, 20, "K2", schemas.REVIEW_WEAK_KC),
            ("b", 1, 11, "K1", schemas.PRACTICE_WEAK_KC),
            ("b", 2, 30, "K3", schemas.CONTINUE_COURSE),
        ]
    )
    recs_base = _recs(
        [
            ("a", 1, 30, "K3", schemas.BASELINE_COURSE_ORDER),
            ("b", 1, 30, "K3", schemas.BASELINE_COURSE_ORDER),
        ]
    )
    cov_rules = learner_future_error_coverage(recs_rules, fut, targets, k=2)
    cov_base = learner_future_error_coverage(recs_base, fut, targets, k=2)
    assert cov_rules["a"] == {"future_error_coverage": 1.0, "future_error_hit": 1, "n_future_error_kcs": 1}
    assert cov_rules["b"] == {"future_error_coverage": 0.5, "future_error_hit": 1, "n_future_error_kcs": 2}
    assert cov_base["a"]["future_error_coverage"] == 0.0
    assert cov_base["b"]["future_error_coverage"] == 0.0

    rows = []
    for pol, cov in (("rules", cov_rules), ("course_order", cov_base)):
        for lid, stats in cov.items():
            rows.append({"estimator": "bkt", "cutoff": 100, "policy": pol, "learner_id": lid, **stats})
    summary, diffs = summarize_future_error(pd.DataFrame(rows), reps=200, seed=42)
    rules_row = summary[summary["policy"].eq("rules")].iloc[0]
    assert rules_row["future_error_coverage_at_5"] == pytest.approx(0.75)
    assert rules_row["future_error_hit_at_5"] == pytest.approx(1.0)
    cov_diff = diffs[diffs["metric"].eq("future_error_coverage")].iloc[0]
    assert cov_diff["difference"] == pytest.approx(0.75)
    assert cov_diff["ci_low"] >= 0.5 and cov_diff["ci_high"] <= 1.0


def test_override_weak_thresholds_applies_and_restores():
    """Threshold override updates weak-area screening and knowledge levels, then restores originals."""
    from learner_model import config as lm_config
    from learner_model import knowledge_levels as lm_levels
    from learner_model import weak_areas as lm_weak

    orig_pred = lm_config.LOW_PREDICTED_CORRECTNESS
    orig_obs = lm_config.LOW_OBSERVED_ACCURACY
    orig_min = lm_config.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN
    orig_rec = rec_config.LOW_OBSERVED_ACCURACY

    states = pd.DataFrame(
        [
            {
                "learner_id": "1",
                "kc_id": "K1",
                "attempt_count": 2,
                "evidence_count": 2,
                "observed_accuracy": 0.55,
                "predicted_correctness": 0.55,
                "estimator_phase": 1,
            },
            {
                "learner_id": "1",
                "kc_id": "K2",
                "attempt_count": 3,
                "evidence_count": 3,
                "observed_accuracy": 0.65,
                "predicted_correctness": 0.65,
                "estimator_phase": 1,
            },
        ]
    )

    # Default (0.60, 3): K1 has 2 attempts -> prediction_based_concern; K2 is 0.65 -> no_current_concern.
    default_out = lm_weak.identify_weak_areas(states, "2026-01-01T00:00:00Z").set_index("entity_id")
    assert default_out.loc["K1", "concern_status"] == "prediction_based_concern"
    assert default_out.loc["K2", "concern_status"] == "no_current_concern"

    # Override (0.60, 2): K1 now has >= 2 attempts -> evidence_based_concern and knowledge_level == weak.
    with override_weak_thresholds(0.60, 2):
        out_m2 = lm_weak.identify_weak_areas(states, "2026-01-01T00:00:00Z").set_index("entity_id")
        assert out_m2.loc["K1", "concern_status"] == "evidence_based_concern"
        assert out_m2.loc["K1", "knowledge_level"] == lm_levels.LEVEL_WEAK
        assert rec_config.LOW_OBSERVED_ACCURACY == 0.60

    # Override (0.70, 3): K2 (0.65 < 0.70) becomes evidence_based_concern.
    with override_weak_thresholds(0.70, 3):
        out_t70 = lm_weak.identify_weak_areas(states, "2026-01-01T00:00:00Z").set_index("entity_id")
        assert out_t70.loc["K2", "concern_status"] == "evidence_based_concern"
        assert out_t70.loc["K2", "knowledge_level"] == lm_levels.LEVEL_WEAK
        assert rec_config.LOW_OBSERVED_ACCURACY == 0.70

    # Restoration even after an error inside the block.
    with pytest.raises(RuntimeError, match="boom"):
        with override_weak_thresholds(0.50, 5):
            assert lm_weak.LOW_PREDICTED_CORRECTNESS == 0.50
            assert lm_weak.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN == 5
            raise RuntimeError("boom")

    assert lm_config.LOW_PREDICTED_CORRECTNESS == orig_pred
    assert lm_config.LOW_OBSERVED_ACCURACY == orig_obs
    assert lm_config.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN == orig_min
    assert lm_weak.LOW_PREDICTED_CORRECTNESS == orig_pred
    assert lm_weak.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN == orig_min
    assert lm_levels.LOW_PREDICTED_CORRECTNESS == orig_pred
    assert lm_levels.MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN == orig_min
    assert rec_config.LOW_OBSERVED_ACCURACY == orig_rec


def test_override_weak_thresholds_restores_all_bindings_on_exception():
    """Every patched module binding (including learner_model.builder) is restored on error."""
    from learner_model import builder as lm_builder
    from learner_model import config as lm_config
    from learner_model import knowledge_levels as lm_levels
    from learner_model import weak_areas as lm_weak

    bindings = [
        (lm_config, "LOW_PREDICTED_CORRECTNESS", 0.42),
        (lm_config, "LOW_OBSERVED_ACCURACY", 0.42),
        (lm_config, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", 7),
        (lm_weak, "LOW_PREDICTED_CORRECTNESS", 0.42),
        (lm_weak, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", 7),
        (lm_levels, "LOW_PREDICTED_CORRECTNESS", 0.42),
        (lm_levels, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", 7),
        (lm_builder, "LOW_PREDICTED_CORRECTNESS", 0.42),
        (lm_builder, "LOW_OBSERVED_ACCURACY", 0.42),
        (lm_builder, "MIN_ATTEMPTS_FOR_EVIDENCE_CONCERN", 7),
        (rec_config, "LOW_OBSERVED_ACCURACY", 0.42),
    ]
    originals = [(mod, attr, getattr(mod, attr)) for mod, attr, _ in bindings]

    with pytest.raises(ValueError, match="forced failure"):
        with override_weak_thresholds(0.42, 7):
            for mod, attr, expected in bindings:
                assert getattr(mod, attr) == expected, f"{mod.__name__}.{attr} was not patched"
            raise ValueError("forced failure")

    for mod, attr, orig in originals:
        assert getattr(mod, attr) == orig, f"{mod.__name__}.{attr} was not restored"


def test_reclassify_inputs_matches_full_reclassification(tmp_path):
    """In-memory threshold reclassification matches weak_areas + rules identically."""
    from experiments.replay.evaluate import weak_kcs
    from recommender.generate import recommend_all
    from recommender.inputs import load_inputs
    from tests.test_recommender import _write_snapshot

    profile_dir, data_dir = _write_snapshot(tmp_path)
    base_inputs = load_inputs(profile_dir, data_dir)
    kc_states = pd.read_csv(
        profile_dir / "learner_kc_state.csv", dtype={"learner_id": "string", "kc_id": "string"}
    )
    # Tight threshold 0.30 should clear concerns on a KC with predicted_correctness > 0.30.
    reclassified = reclassify_inputs_for_thresholds(base_inputs, kc_states, 0.30, 3)
    assert reclassified.low_accuracy == 0.30
    assert base_inputs.low_accuracy == 0.60  # original inputs untouched
    # Under (0.75, 1) even a single-attempt KC below 0.75 becomes evidence_based_concern.
    strict = reclassify_inputs_for_thresholds(base_inputs, kc_states, 0.75, 1)
    assert strict.low_accuracy == 0.75
    recs_re = recommend_all(reclassified, "rules", top_n=5, seed=1)
    recs_st = recommend_all(strict, "rules", top_n=5, seed=1)
    assert not recs_re.empty and not recs_st.empty
    assert set(weak_kcs(reclassified, list(reclassified.learners))) <= set(
        weak_kcs(strict, list(strict.learners))
    )

