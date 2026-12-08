"""The gate's opponents (knowledge_engine.opponents) and fitted BKT in estimation."""

import json

import numpy as np
import pandas as pd
import pytest

from knowledge_engine import bkt, opponents


def _rows(sequences, fold=0, start=0):
    """pyKT-style windows: one per (learner, questions, concepts, responses)."""
    rows = []
    for i, (q, c, r) in enumerate(sequences):
        pad = 6 - len(r)
        rows.append({
            "fold": fold, "uid": f"L{start + i}",
            "questions": ",".join(map(str, list(q) + [-1] * pad)),
            "concepts": ",".join(map(str, list(c) + [-1] * pad)),
            "responses": ",".join(map(str, list(r) + [-1] * pad)),
            "selectmasks": ",".join(["1"] * len(r) + ["-1"] * pad),
        })
    return pd.DataFrame(rows)


def _synthetic(n, seed, start=0):
    """Two KCs; item 0/2 easy, item 1/3 hard; learners of mixed ability."""
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n):
        ability = rng.normal()
        q = rng.integers(0, 4, size=6)
        c = q // 2
        p = 1 / (1 + np.exp(-(ability + np.where(q % 2 == 0, 1.0, -1.0))))
        seqs.append((q, c, (rng.random(6) < p).astype(int)))
    return seqs


def test_crossfit_logistic_uses_only_training_learners_and_beats_chance():
    from sklearn.metrics import roc_auc_score

    train = _rows(_synthetic(200, 1))
    test = _rows(_synthetic(80, 2), fold=-1, start=1000)
    p, model = opponents.crossfit_logistic(train, test, np.array([0, 0, 1, 1]), 4, 2, folds=4)
    _, y = opponents.feature_table(test, opponents.train_statistics(train, np.array([0, 0, 1, 1]), 4, 2))
    assert len(p) == len(y) == 80 * 5
    assert roc_auc_score(y, p) > 0.6
    assert model.coef_[0][0] > 0  # easier item -> more likely correct


def test_fitted_bkt_and_target_alignment():
    train = _rows(_synthetic(150, 3))
    test = _rows(_synthetic(40, 4), fold=-1, start=500)
    fitted = opponents.fit_bkt_on_train(train, min_answers=10)
    assert set(fitted) == {0, 1}
    p = opponents.bkt_predictions(test, fitted)
    learners = opponents.target_learners(test)
    assert len(p) == len(learners) == 40 * 5


def test_paired_intervals_and_temperature():
    rng = np.random.default_rng(0)
    learners = np.repeat(np.arange(60), 10)
    y = rng.integers(0, 2, size=600)
    good = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, 600), 0.01, 0.99)
    noise = rng.random(600)
    result = opponents.paired_auc_intervals(
        y, learners, {"good": good, "noise": noise}, [("good", "noise")], reps=200, seed=1
    )
    low, high = result["differences"]["good - noise"]["ci_95"]
    assert 0 < low < high
    # Calibrated probabilities made over-confident: the fitted temperature undoes it.
    true_p = rng.uniform(0.2, 0.8, 5000)
    y = (rng.random(5000) < true_p).astype(int)
    overconfident = opponents.apply_temperature(true_p, 0.3)
    t = opponents.fit_temperature(y, overconfident)
    assert t > 1.5
    assert opponents.expected_calibration_error(y, opponents.apply_temperature(overconfident, t)) < \
        opponents.expected_calibration_error(y, overconfident)


def test_estimate_states_uses_fitted_params_per_kc():
    events = pd.DataFrame({
        "learner_id": ["a", "a"], "kc_id": ["K1", "K1"], "event_index": [1, 2],
        "correct": [1, 1], "timestamp": [100, 200],
    })
    catalog = pd.DataFrame({"kc_id": ["K1", "K2"], "kc_dimension": ["g", "g"]})
    fitted = {"K2": bkt.BKTParams(p_init=0.9, p_learn=0.1, p_slip=0.1, p_guess=0.2)}
    states = bkt.estimate_states(events, catalog, ["a"], "now", params_by_kc=fitted).set_index("kc_id")
    default_prior = bkt.predicted_correct(bkt.DEFAULT_PARAMS.p_init)
    assert states.loc["K2", "predicted_correctness"] == pytest.approx(
        bkt.predicted_correct(0.9, fitted["K2"]), abs=1e-6
    )
    assert states.loc["K2", "predicted_correctness"] != pytest.approx(default_prior)
    assert states.loc["K1", "model_version"] == bkt.FITTED_MODEL_VERSION


def test_fitted_params_are_used_only_for_their_population(tmp_path):
    from knowledge_engine.estimate import resolve_estimator

    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "bkt_fitted.json").write_text(json.dumps({
        "params_by_kc": {"K1": {"p_init": 0.5, "p_learn": 0.1, "p_slip": 0.1,
                                "p_guess": 0.2, "p_forget": 0.0}}
    }))
    active = {"phase": 2, "estimator": "bkt_fitted", "training_population": "simulated",
              "mapping_version": "m1", "bkt_parameters_file": "artifacts/bkt_fitted.json"}
    fitted = resolve_estimator(active, "simulated", "m1", tmp_path)
    assert (fitted.estimator, fitted.phase) == ("bkt_fitted", 2)
    assert fitted.bkt_params["K1"].p_init == 0.5
    for decision in (
        resolve_estimator(active, "moodle_collector", "m1", tmp_path),
        resolve_estimator(active, "simulated", "m2", tmp_path),
    ):
        assert (decision.estimator, decision.phase, decision.bkt_params) == ("bkt", 1, None)
    # Training kept default BKT (fitting did not help): still stage 2.
    kept = resolve_estimator({**active, "estimator": "bkt"}, "simulated", "m1", tmp_path)
    assert (kept.estimator, kept.phase, kept.bkt_params) == ("bkt", 2, None)
    # Fitted BKT in charge without a kt/ folder fails instead of reporting stage 2.
    with pytest.raises(ValueError, match="fitted BKT"):
        resolve_estimator(active, "simulated", "m1", None)
