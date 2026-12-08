"""The simple models a deep model has to beat, scored on the gate's own targets.

Report section 5.1.2: default BKT is used only for cold start; once a course has enough
answers, BKT is fitted per KC on the course's training learners; a deep model
is promoted only if it beats **both** fitted BKT and a logistic baseline on
the held-out learners, with the lower bound of the paired learner-bootstrap
95 % interval of each AUC difference above zero.

Everything here reads the pyKT files the deep model was trained and tested on
(``train_valid_sequences.csv`` with folds, ``test_sequences.csv``), so every
predictor is scored on exactly the deep model's targets: each window's answers
except the first.

    fit_bkt_on_train      per-KC BKT by grid MLE on the training fold
    crossfit_logistic     4-feature logistic baseline, cross-fitted on the
                          training learners (difficulty statistics come from
                          the other folds; no validation learner is used)
    paired_auc_intervals  learner-bootstrap intervals of AUC differences
    fit_temperature       temperature scaling on validation predictions
    expected_calibration_error

The same logistic features are used by the Chapter 4 benchmark
(experiments/kt_benchmark/hardening.py imports them from here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bkt import (
    DEFAULT_PARAMS,
    BKTParams,
    fit_bkt_params,
    next_answer_predictions_by_kc,
)

M_SMOOTH = 5.0  # pseudo-answers that shrink item/KC means towards their parent mean
LOGREG_INPUTS = [
    "question difficulty (logit of item mean)",
    "skill difficulty (logit of KC mean)",
    "learner so far (logit of running accuracy)",
    "position (log 1 + answers so far)",
]


# ------------------------------------------------------------------ sequences


def _ints(value):
    return [int(v) for v in str(value).split(",")]


def unpadded(row):
    """(questions, concepts, responses) of one pyKT window, padding removed."""
    mask = _ints(row["selectmasks"])
    n = sum(1 for v in mask if v != -1)
    return (
        np.array(_ints(row["questions"])[:n]),
        np.array(_ints(row["concepts"])[:n]),
        np.array(_ints(row["responses"])[:n]),
    )


def learner_of(row):
    return str(row["learner_id"]) if "learner_id" in row.index else str(row["uid"])


# ------------------------------------------------------------------ logistic


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def train_statistics(train_rows, item_kc, num_q: int, num_c: int):
    """Correct rates: global, per KC and per item (shrunk towards the KC)."""
    item_sum, item_cnt = np.zeros(num_q), np.zeros(num_q)
    kc_sum, kc_cnt = np.zeros(num_c), np.zeros(num_c)
    kc_sequences: dict[int, list] = {}
    for _, row in train_rows.iterrows():
        q, c, r = unpadded(row)
        np.add.at(item_sum, q, r)
        np.add.at(item_cnt, q, 1)
        np.add.at(kc_sum, c, r)
        np.add.at(kc_cnt, c, 1)
        for kc in np.unique(c):
            kc_sequences.setdefault(int(kc), []).append(r[c == kc].tolist())
    global_mean = kc_sum.sum() / max(kc_cnt.sum(), 1)
    kc_mean = (kc_sum + M_SMOOTH * global_mean) / (kc_cnt + M_SMOOTH)
    item_mean = (item_sum + M_SMOOTH * kc_mean[item_kc]) / (item_cnt + M_SMOOTH)
    return global_mean, kc_mean, item_mean, kc_sequences


def logreg_features(q, c, r, t: int, item_mean, kc_mean, global_mean, csum=None):
    """The logistic baseline's four inputs for answer t (uses answers before t only)."""
    csum = np.cumsum(r) if csum is None else csum
    running = (csum[t - 1] + 2 * global_mean) / (t + 2)
    return [
        _logit(item_mean[q[t]]),
        _logit(kc_mean[c[t]]),
        _logit(running),
        np.log1p(t),
    ]


def feature_table(rows, stats):
    """Features and outcomes of every target (each window's answers except the first)."""
    global_mean, kc_mean, item_mean, _ = stats
    X, y = [], []
    for _, row in rows.iterrows():
        q, c, r = unpadded(row)
        csum = np.cumsum(r)
        for t in range(1, len(r)):
            X.append(logreg_features(q, c, r, t, item_mean, kc_mean, global_mean, csum))
            y.append(int(r[t]))
    return np.array(X, dtype=float).reshape(-1, len(LOGREG_INPUTS)), np.array(y)


def crossfit_logistic(train_rows, test_rows, item_kc, num_q, num_c, folds=5, seed=20261201):
    """Logistic baseline fitted on the training learners by cross-fitting.

    The training learners are split into ``folds`` groups. For each group the
    difficulty statistics are computed from the other groups and the group's
    targets get features from them, so no feature contains the answer it
    predicts. The weights are fitted on all these out-of-fold features. The
    test targets get features from statistics of all training learners.
    Returns (test probabilities, fitted model).
    """
    from sklearn.linear_model import LogisticRegression

    learners = np.array([learner_of(row) for _, row in train_rows.iterrows()])
    unique = np.unique(learners)
    rng = np.random.default_rng(seed)
    group_of = dict(zip(unique, rng.permutation(len(unique)) % folds))
    groups = np.array([group_of[learner] for learner in learners])
    X_parts, y_parts = [], []
    for g in range(folds):
        held = train_rows[groups == g]
        rest = train_rows[groups != g]
        if held.empty or rest.empty:
            continue
        X, y = feature_table(held, train_statistics(rest, item_kc, num_q, num_c))
        X_parts.append(X)
        y_parts.append(y)
    X_test, _ = feature_table(test_rows, train_statistics(train_rows, item_kc, num_q, num_c))
    y_train = np.concatenate(y_parts) if y_parts else np.array([])
    if len(np.unique(y_train)) < 2:
        # Fewer than two learners, or one outcome only: nothing to fit. The
        # baseline predicts the training rate (0.5 without targets), so it
        # still takes part in the gate, at AUC 0.5.
        rate = float(y_train.mean()) if len(y_train) else 0.5
        return np.full(len(X_test), rate), None
    model = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack(X_parts), y_train)
    return model.predict_proba(X_test)[:, 1], model


# ------------------------------------------------------------------ BKT


def kc_sequences(rows):
    """{kc: [outcome sequence per window]} of the given pyKT rows."""
    sequences: dict[int, list] = {}
    for _, row in rows.iterrows():
        _, c, r = unpadded(row)
        for kc in np.unique(c):
            sequences.setdefault(int(kc), []).append(r[c == kc].tolist())
    return sequences


def fit_bkt_on_train(train_rows, min_answers=30):
    """Per-KC BKT parameters on the training fold; sparse KCs keep the defaults."""
    return fit_bkt_params(kc_sequences(train_rows), min_answers=min_answers)


def bkt_predictions(test_rows, params_by_kc, fallback: BKTParams = DEFAULT_PARAMS):
    """BKT predictions on the targets, in target order (window by window)."""
    out = []
    for _, row in test_rows.iterrows():
        _, c, r = unpadded(row)
        predictions = next_answer_predictions_by_kc(c.tolist(), r.tolist(), params_by_kc, fallback)
        out.extend(predictions[1:])
    return np.array(out)


def target_learners(test_rows):
    out = []
    for _, row in test_rows.iterrows():
        _, _, r = unpadded(row)
        out.extend([learner_of(row)] * max(len(r) - 1, 0))
    return np.array(out)


# ------------------------------------------------------------------ statistics


def paired_auc_intervals(y, learners, predictors, pairs, reps=1000, seed=20261201):
    """AUC per predictor and paired differences with learner-bootstrap intervals.

    ``predictors``: {name: probabilities aligned with ``y``}; ``pairs``: list of
    (a, b) names, difference = AUC(a) - AUC(b) on the same resampled learners.
    Returns {"auc": {...}, "auc_ci_95": {...}, "differences": {"a - b": {...}}}.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    learners = np.asarray(learners)
    if len(np.unique(y)) < 2:
        raise ValueError("the test targets hold one outcome only: AUC is undefined")
    index_of = pd.Series(np.arange(len(y))).groupby(learners).apply(np.array).to_dict()
    unique = np.array(list(index_of))
    rng = np.random.default_rng(seed)
    point = {name: float(roc_auc_score(y, p)) for name, p in predictors.items()}
    boot = {name: [] for name in predictors}
    for _ in range(reps):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_of[u] for u in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        for name, p in predictors.items():
            boot[name].append(roc_auc_score(y[idx], np.asarray(p)[idx]))
    boot = {name: np.array(values) for name, values in boot.items()}
    valid = len(next(iter(boot.values()))) if boot else 0

    def interval(values):
        # No resample with both outcomes (very few learners): no interval.
        if len(values) == 0:
            return None
        return [round(float(np.percentile(values, 2.5)), 4),
                round(float(np.percentile(values, 97.5)), 4)]

    result = {
        "auc": {k: round(v, 4) for k, v in point.items()},
        # Unrounded, for decisions (a rounded tie is not a tie).
        "auc_exact": dict(point),
        "auc_ci_95": {k: interval(v) for k, v in boot.items()},
        "differences": {},
        "bootstrap": {"unit": "held-out learner", "reps": reps, "seed": seed,
                      "valid_resamples": int(valid),
                      "learners": int(len(unique)), "targets": int(len(y))},
    }
    for a, b in pairs:
        diff = boot[a] - boot[b]
        result["differences"][f"{a} - {b}"] = {
            "difference": round(point[a] - point[b], 4),
            "ci_95": interval(diff),
        }
    return result


def expected_calibration_error(y, p, bins=10):
    """10-bin ECE, the measure of Chapter 4."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def apply_temperature(p, temperature):
    """sigmoid(logit(p) / T): T > 1 softens over-confident probabilities."""
    return 1.0 / (1.0 + np.exp(-_logit(np.asarray(p, float)) / float(temperature)))


def fit_temperature(y_valid, p_valid):
    """The temperature that minimises log loss on validation predictions.

    One parameter; it keeps the order of the predictions, so the AUC is
    unchanged and only the probabilities move.
    """
    from scipy.optimize import minimize_scalar

    y = np.asarray(y_valid, float)
    z = _logit(np.asarray(p_valid, float))

    def loss(log_t):
        q = np.clip(1.0 / (1.0 + np.exp(-z / np.exp(log_t))), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    best = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(best.x))
