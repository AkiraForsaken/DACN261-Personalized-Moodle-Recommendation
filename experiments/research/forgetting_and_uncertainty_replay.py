#!/usr/bin/env python3
"""E3: Time-decay forgetting BKT & Beta-posterior uncertainty screening.

Evaluated on ``courses/ednet/2001/`` (1,000 real EdNet-KT3 learners, read-only):

  (a) Time-decay forgetting BKT (``e3_forgetting_bkt.*``):
      Before each answer with inter-answer gap ``dt_days > 0`` on the same KC,
      decays latent mastery toward ``p_init``:
          p_eff = p_init + (p - p_init) * exp(-ln(2) * dt_days / half_life_days)
      Sweeps ``half_life_days in {14, 30, 60, 90, inf}`` for BOTH default BKT
      and fitted per-KC BKT strictly on the held-out test split.
      Reports overall AUC, Brier, 10-bin ECE, log loss, bias (pred - obs), and
      stratified metrics for ``<7d``, ``7-30d``, and ``>30d`` gaps.

  (b) Beta-posterior uncertainty screening (``e3_beta_screening.*``):
      Compares the finalized fixed rule ``(n >= 3, p < 0.60)`` against
      Beta-posterior rules ``P(theta < 0.60 | alpha0 + c, beta0 + w) > gamma``
      for uniform ``Beta(1, 1)`` and prior-centered ``Beta(2*p0, 2*(1-p0))``
      (with strictly causal global pre-cutoff mean ``p0``) across
      ``gamma in {0.70, 0.80, 0.85, 0.90}``.
      Uses the exact 6 temporal cutoffs and 7-day horizon from
      ``experiments.replay.evaluate``. Reports # flagged, flag precision
      (future 7-day error rate), overall and within-KC future 7-day accuracy
      gap with 95% learner-bootstrap CIs, and KC-level ``future_error_coverage@5``.

Outputs (under ``experiments/results/afk_2026_12_27/``):
  - ``e3_forgetting_bkt.csv`` / ``e3_forgetting_bkt.json``
  - ``e3_beta_screening.csv`` / ``e3_beta_screening.json``
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.replay.evaluate import DAY, choose_cutoffs, load_activity_log, load_answers
from knowledge_engine.bkt import DEFAULT_PARAMS, BKTParams, bkt_step
from knowledge_engine.opponents import expected_calibration_error, unpadded

COURSE_DIR = ROOT / "courses" / "ednet" / "2001"
DATA_DIR = COURSE_DIR / "data"
KT_DIR = COURSE_DIR / "kt"
OUT_DIR = ROOT / "experiments" / "results" / "afk_2026_12_27"

HALF_LIVES = [14, 30, 60, 90, None]  # None = inf (standard BKT, no decay)
WEAK_THRESHOLD = 0.60
GAMMAS = [0.70, 0.80, 0.85, 0.90]
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261201
HORIZON_DAYS = 7


def _load_fitted_bkt_by_concept_idx() -> dict[int, BKTParams]:
    concept_map = pd.read_csv(KT_DIR / "processed" / "concept_map.csv")
    kc_to_idx = dict(zip(concept_map["kc_id"].astype(str), concept_map["concepts"].astype(int)))
    raw = json.loads((KT_DIR / "artifacts" / "bkt_fitted.json").read_text(encoding="utf-8"))
    by_idx = {}
    for kc_id, params in raw["params_by_kc"].items():
        if kc_id in kc_to_idx:
            by_idx[kc_to_idx[kc_id]] = BKTParams(
                p_init=float(params["p_init"]),
                p_learn=float(params["p_learn"]),
                p_slip=float(params["p_slip"]),
                p_guess=float(params["p_guess"]),
                p_forget=float(params.get("p_forget", 0.0)),
            )
    return by_idx


def _parse_test_windows(test_csv: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    df = pd.read_csv(test_csv, dtype={"learner_id": str})
    windows = []
    for _, row in df.iterrows():
        q, c, r = unpadded(row)
        ts_raw = [int(v) for v in str(row["timestamps"]).split(",")][: len(r)]
        ts = np.asarray(ts_raw, dtype=np.int64)
        lid = str(row["learner_id"]) if "learner_id" in row.index else str(row["uid"])
        windows.append((lid, c, r, ts))
    return windows


def _predict_with_forgetting(
    windows,
    params_by_kc: dict[int, BKTParams] | None,
    fallback: BKTParams,
    half_life_days: float | None,
    gap_mode: str = "same_kc",
):
    y_all, p_all, gap_all, any_gap_all = [], [], [], []
    decay_rate = (math.log(2.0) / float(half_life_days)) if half_life_days is not None else 0.0

    for _, concepts, responses, timestamps in windows:
        known: dict[int, float] = {}
        last_kc_ts: dict[int, int] = {}
        last_any_ts: int | None = None
        for t in range(len(responses)):
            c = int(concepts[t])
            r = int(responses[t])
            ts = int(timestamps[t])
            params = params_by_kc.get(c, fallback) if params_by_kc is not None else fallback
            p = known.get(c, params.p_init)

            kc_gap_days = (max(0, ts - last_kc_ts[c]) / DAY) if c in last_kc_ts else -1.0
            any_gap_days = (max(0, ts - last_any_ts) / DAY) if last_any_ts is not None else -1.0
            used_gap = kc_gap_days if gap_mode == "same_kc" else any_gap_days

            if decay_rate > 0.0 and used_gap > 0.0 and c in known:
                p = params.p_init + (p - params.p_init) * math.exp(-decay_rate * used_gap)

            pred, _, nxt = bkt_step(p, bool(r), params)
            known[c] = nxt
            last_kc_ts[c] = ts
            last_any_ts = ts

            # Match promotion gate target set: exclude each window's first answer (t == 0).
            if t >= 1:
                y_all.append(r)
                p_all.append(pred)
                gap_all.append(kc_gap_days)
                any_gap_all.append(any_gap_days)

    return (
        np.asarray(y_all, dtype=int),
        np.asarray(p_all, dtype=float),
        np.asarray(gap_all, dtype=float),
        np.asarray(any_gap_all, dtype=float),
    )


def _metrics_slice(y: np.ndarray, p: np.ndarray) -> dict:
    n = int(len(y))
    if n == 0:
        return {"n": 0, "obs_rate": None, "pred_mean": None, "bias": None, "auc": None, "brier": None, "ece": None, "log_loss": None}
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p_clip)) if len(np.unique(y)) >= 2 else None
    return {
        "n": n,
        "obs_rate": round(float(y.mean()), 4),
        "pred_mean": round(float(p.mean()), 4),
        "bias": round(float((p - y).mean()), 4),
        "auc": round(auc, 4) if auc is not None else None,
        "brier": round(float(brier_score_loss(y, p_clip)), 4),
        "ece": round(float(expected_calibration_error(y, p_clip, bins=10)), 4),
        "log_loss": round(float(log_loss(y, p_clip)), 4),
    }


def run_part_a() -> tuple[pd.DataFrame, dict]:
    print("=== E3(a): Time-Decay Forgetting BKT (EdNet-2001 held-out test split) ===")
    windows = _parse_test_windows(KT_DIR / "pykt" / "test_sequences.csv")
    fitted_params = _load_fitted_bkt_by_concept_idx()
    print(f"Loaded {len(windows)} test windows, {len(fitted_params)} fitted KC parameter sets.")

    rows = []
    details = {}
    for model_name, params_map in [("bkt_default", None), ("bkt_fitted", fitted_params)]:
        for hl in HALF_LIVES:
            hl_label = "inf" if hl is None else str(hl)
            y, p, kc_gap, any_gap = _predict_with_forgetting(
                windows, params_map, DEFAULT_PARAMS, hl, gap_mode="same_kc"
            )
            overall = _metrics_slice(y, p)
            m_first = kc_gap < 0
            m_lt7 = (kc_gap >= 0) & (kc_gap < 7)
            m_7_30 = (kc_gap >= 7) & (kc_gap <= 30)
            m_gt30 = kc_gap > 30
            s_first = _metrics_slice(y[m_first], p[m_first])
            s_lt7 = _metrics_slice(y[m_lt7], p[m_lt7])
            s_7_30 = _metrics_slice(y[m_7_30], p[m_7_30])
            s_gt30 = _metrics_slice(y[m_gt30], p[m_gt30])

            # Also check any-KC inactivity gap buckets for transparency (mirrors Final_report.pdf break stats).
            a_7_30 = _metrics_slice(y[(any_gap >= 7) & (any_gap <= 30)], p[(any_gap >= 7) & (any_gap <= 30)])
            a_gt30 = _metrics_slice(y[any_gap > 30], p[any_gap > 30])

            row = {
                "model": model_name,
                "half_life_days": hl_label,
                "n_targets": overall["n"],
                "overall_auc": overall["auc"],
                "overall_brier": overall["brier"],
                "overall_ece": overall["ece"],
                "overall_log_loss": overall["log_loss"],
                "overall_bias": overall["bias"],
                "kc_lt7d_n": s_lt7["n"],
                "kc_lt7d_auc": s_lt7["auc"],
                "kc_lt7d_brier": s_lt7["brier"],
                "kc_lt7d_bias": s_lt7["bias"],
                "kc_7_30d_n": s_7_30["n"],
                "kc_7_30d_auc": s_7_30["auc"],
                "kc_7_30d_brier": s_7_30["brier"],
                "kc_7_30d_bias": s_7_30["bias"],
                "kc_gt30d_n": s_gt30["n"],
                "kc_gt30d_auc": s_gt30["auc"],
                "kc_gt30d_brier": s_gt30["brier"],
                "kc_gt30d_bias": s_gt30["bias"],
                "any_7_30d_n": a_7_30["n"],
                "any_7_30d_auc": a_7_30["auc"],
                "any_7_30d_bias": a_7_30["bias"],
                "any_gt30d_n": a_gt30["n"],
                "any_gt30d_auc": a_gt30["auc"],
                "any_gt30d_bias": a_gt30["bias"],
            }
            rows.append(row)
            details[f"{model_name}_hl_{hl_label}"] = {
                "overall": overall,
                "same_kc_first": s_first,
                "same_kc_lt7d": s_lt7,
                "same_kc_7_30d": s_7_30,
                "same_kc_gt30d": s_gt30,
                "any_kc_7_30d": a_7_30,
                "any_kc_gt30d": a_gt30,
            }
            print(
                f"  {model_name:11s} hl={hl_label:>3s}: AUC={overall['auc']:.4f} Brier={overall['brier']:.4f} "
                f"ECE={overall['ece']:.4f} | 7-30d bias={s_7_30['bias']:+.4f} (n={s_7_30['n']}) | "
                f">30d bias={s_gt30['bias']:+.4f} (n={s_gt30['n']})"
            )

    df = pd.DataFrame(rows)
    return df, {
        "experiment": "E3a_forgetting_bkt",
        "course": "courses/ednet/2001",
        "split": "held-out test_sequences.csv (t >= 1 targets)",
        "decay_formula": "p_eff = p_init + (p - p_init) * exp(-ln(2) * dt_days / half_life_days)",
        "gap_mode": "same_kc (time since learner's previous answer on the same KC); any_kc break buckets also reported",
        "results": rows,
        "details": details,
    }


def _bootstrap_gap_ci(
    df: pd.DataFrame,
    flagged_col: str,
    learners_all: np.ndarray,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, list[float] | None, dict]:
    """Overall future 7-day accuracy gap (flagged - nonflagged) with learner-bootstrap 95% CI."""
    # Pre-aggregate per learner: (n_flag, c_flag, n_non, c_non)
    is_f = df[flagged_col].to_numpy(dtype=bool)
    n_tot = df["fut_n"].to_numpy(dtype=float)
    c_tot = df["fut_c"].to_numpy(dtype=float)
    lids = df["learner_id"].to_numpy()

    tmp = pd.DataFrame({
        "learner_id": lids,
        "nf": np.where(is_f, n_tot, 0.0),
        "cf": np.where(is_f, c_tot, 0.0),
        "nn": np.where(~is_f, n_tot, 0.0),
        "cn": np.where(~is_f, c_tot, 0.0),
    })
    agg = tmp.groupby("learner_id", sort=False).sum()
    nf, cf, nn, cn = agg["nf"].to_numpy(), agg["cf"].to_numpy(), agg["nn"].to_numpy(), agg["cn"].to_numpy()
    NF, CF, NN, CN = nf.sum(), cf.sum(), nn.sum(), cn.sum()
    if NF == 0 or NN == 0:
        return None, None, {"n_flagged_answers": int(NF), "n_nonflagged_answers": int(NN)}
    point_gap = float((CF / NF) - (CN / NN))

    rng = np.random.default_rng(seed)
    n_l = len(agg)
    boot = []
    # Fast vectorized bootstrap using multinomial weights
    for _ in range(reps):
        w = rng.multinomial(n_l, np.full(n_l, 1.0 / n_l))
        snf, scf, snn, scn = (w @ nf), (w @ cf), (w @ nn), (w @ cn)
        if snf > 0 and snn > 0:
            boot.append((scf / snf) - (scn / snn))
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)] if boot else None
    return round(point_gap, 4), ci, {
        "n_flagged_answers": int(NF),
        "n_nonflagged_answers": int(NN),
        "flagged_acc": round(float(CF / NF), 4),
        "nonflagged_acc": round(float(CN / NN), 4),
    }


def _bootstrap_within_kc_gap_ci(
    df: pd.DataFrame,
    flagged_col: str,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, list[float] | None, int]:
    """Flagged-answer-weighted within-KC accuracy gap (flagged - nonflagged) with learner-bootstrap CI."""
    is_f = df[flagged_col].to_numpy(dtype=bool)
    tmp = pd.DataFrame({
        "learner_id": df["learner_id"].to_numpy(),
        "kc_id": df["kc_id"].to_numpy(),
        "nf": np.where(is_f, df["fut_n"].to_numpy(dtype=float), 0.0),
        "cf": np.where(is_f, df["fut_c"].to_numpy(dtype=float), 0.0),
        "nn": np.where(~is_f, df["fut_n"].to_numpy(dtype=float), 0.0),
        "cn": np.where(~is_f, df["fut_c"].to_numpy(dtype=float), 0.0),
    })
    # Aggregate to (learner, kc) to make sparse resampling fast and exact.
    lk = tmp.groupby(["learner_id", "kc_id"], sort=False).sum().reset_index()
    kc_codes, kc_uniques = pd.factorize(lk["kc_id"], sort=False)
    n_kcs = len(kc_uniques)
    l_codes, l_uniques = pd.factorize(lk["learner_id"], sort=False)
    n_l = len(l_uniques)

    # Exact point estimate
    nf_k = np.bincount(kc_codes, weights=lk["nf"].to_numpy(), minlength=n_kcs)
    cf_k = np.bincount(kc_codes, weights=lk["cf"].to_numpy(), minlength=n_kcs)
    nn_k = np.bincount(kc_codes, weights=lk["nn"].to_numpy(), minlength=n_kcs)
    cn_k = np.bincount(kc_codes, weights=lk["cn"].to_numpy(), minlength=n_kcs)
    comp = (nf_k > 0) & (nn_k > 0)
    n_comp = int(comp.sum())
    if n_comp == 0:
        return None, None, 0
    point = float(np.sum(nf_k[comp] * ((cf_k[comp] / nf_k[comp]) - (cn_k[comp] / nn_k[comp]))) / np.sum(nf_k[comp]))

    nf_v = lk["nf"].to_numpy()
    cf_v = lk["cf"].to_numpy()
    nn_v = lk["nn"].to_numpy()
    cn_v = lk["cn"].to_numpy()

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        w_l = rng.multinomial(n_l, np.full(n_l, 1.0 / n_l))
        w = w_l[l_codes]
        bnf = np.bincount(kc_codes, weights=w * nf_v, minlength=n_kcs)
        bcf = np.bincount(kc_codes, weights=w * cf_v, minlength=n_kcs)
        bnn = np.bincount(kc_codes, weights=w * nn_v, minlength=n_kcs)
        bcn = np.bincount(kc_codes, weights=w * cn_v, minlength=n_kcs)
        bc = (bnf > 0) & (bnn > 0)
        if bc.any():
            num = np.sum(bnf[bc] * ((bcf[bc] / bnf[bc]) - (bcn[bc] / bnn[bc])))
            den = np.sum(bnf[bc])
            if den > 0:
                boot.append(num / den)
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)] if boot else None
    return round(point, 4), ci, n_comp


def run_part_b() -> tuple[pd.DataFrame, dict]:
    print("\n=== E3(b): Beta-Posterior Uncertainty Screening (EdNet-2001, 6 cutoffs, 7-day horizon) ===")
    log = load_activity_log(DATA_DIR)
    answers = load_answers(DATA_DIR)
    cutoffs = choose_cutoffs(log, n_cutoffs=6)
    horizon_s = HORIZON_DAYS * DAY
    print(f"Cutoffs: {cutoffs}")

    # Build table of all previously-answered (cutoff, learner_id, kc_id) pairs with future 7-day outcomes.
    # Also track future-error KCs per (cutoff, learner_id) across ALL KCs (even unseen before cutoff).
    frames = []
    fut_err_sets: dict[tuple[int, str], set[str]] = {}
    prior_means = {}
    for idx, cutoff in enumerate(cutoffs, start=1):
        hist = answers[answers["time"] < cutoff]
        fut = answers[(answers["time"] >= cutoff) & (answers["time"] < cutoff + horizon_s)]
        p0 = float(hist["correct"].mean()) if len(hist) else 0.5
        prior_means[int(cutoff)] = round(p0, 4)

        h_agg = hist.groupby(["learner_id", "kc_id"], sort=False)["correct"].agg(n="size", c="sum").reset_index()
        h_agg["w"] = h_agg["n"] - h_agg["c"]
        h_agg["acc"] = h_agg["c"] / h_agg["n"]
        h_agg["cutoff"] = int(cutoff)
        h_agg["p0"] = p0
        # Beta posterior probabilities P(theta < 0.60 | alpha, beta)
        h_agg["p_below_unif"] = beta_dist.cdf(WEAK_THRESHOLD, 1.0 + h_agg["c"], 1.0 + h_agg["w"])
        h_agg["p_below_prior"] = beta_dist.cdf(
            WEAK_THRESHOLD, 2.0 * p0 + h_agg["c"], 2.0 * (1.0 - p0) + h_agg["w"]
        )

        f_agg = fut.groupby(["learner_id", "kc_id"], sort=False)["correct"].agg(fut_n="size", fut_c="sum").reset_index()
        merged = h_agg.merge(f_agg, on=["learner_id", "kc_id"], how="left")
        merged["fut_n"] = merged["fut_n"].fillna(0).astype(int)
        merged["fut_c"] = merged["fut_c"].fillna(0).astype(int)
        merged["fut_err_kc"] = (merged["fut_n"] - merged["fut_c"]) > 0
        frames.append(merged)

        f_err = f_agg[(f_agg["fut_n"] - f_agg["fut_c"]) > 0]
        for lid, grp in f_err.groupby("learner_id", sort=False):
            fut_err_sets[(int(cutoff), lid)] = set(grp["kc_id"].tolist())

    panel = pd.concat(frames, ignore_index=True)
    panel_fut = panel[panel["fut_n"] > 0].copy()
    print(
        f"Total (cutoff, learner, kc) with n>=1: {len(panel):,}; "
        f"with future 7-day answers: {len(panel_fut):,}; "
        f"(cutoff, learner) with >=1 future error KC: {len(fut_err_sets):,}"
    )

    rules: list[tuple[str, pd.Series, pd.Series]] = [
        ("fixed_n3_p060", (panel["n"] >= 3) & (panel["acc"] < WEAK_THRESHOLD), 1.0 - panel["acc"]),
    ]
    for g in GAMMAS:
        rules.append((f"beta_uniform_g{g:.2f}", panel["p_below_unif"] > g, panel["p_below_unif"]))
    for g in GAMMAS:
        rules.append((f"beta_prior_g{g:.2f}", panel["p_below_prior"] > g, panel["p_below_prior"]))

    # Pre-index panel rows by (cutoff, learner_id) for fast future_error_coverage@5.
    cutoff_lids = panel["cutoff"].to_numpy()
    lids_arr = panel["learner_id"].to_numpy()
    kcs_arr = panel["kc_id"].to_numpy()
    err_keys = list(fut_err_sets.keys())
    all_learners = panel_fut["learner_id"].unique()

    rows = []
    for name, flag_mask, score_series in rules:
        flag_arr = flag_mask.to_numpy(dtype=bool)
        score_arr = score_series.to_numpy(dtype=float)

        n_flagged_pairs = int(flag_arr.sum())
        sub_fut = panel_fut.copy()
        sub_fut["_flag"] = flag_arr[panel["fut_n"].to_numpy() > 0]
        n_flagged_with_fut = int(sub_fut["_flag"].sum())

        gap, gap_ci, gap_meta = _bootstrap_gap_ci(sub_fut, "_flag", all_learners)
        wkc_gap, wkc_ci, n_comp = _bootstrap_within_kc_gap_ci(sub_fut, "_flag")
        flagged_acc = gap_meta.get("flagged_acc")
        flag_precision = round(1.0 - flagged_acc, 4) if flagged_acc is not None else None

        # KC-level future_error_coverage@5: top-5 flagged KCs per (cutoff, learner_id)
        # ranked by score descending (tie-break: n descending).
        flagged_df = pd.DataFrame({
            "cutoff": cutoff_lids[flag_arr],
            "learner_id": lids_arr[flag_arr],
            "kc_id": kcs_arr[flag_arr],
            "score": score_arr[flag_arr],
            "n": panel["n"].to_numpy()[flag_arr],
        })
        if not flagged_df.empty:
            flagged_df = flagged_df.sort_values(
                ["cutoff", "learner_id", "score", "n"],
                ascending=[True, True, False, False],
                kind="mergesort",
            )
            top5 = flagged_df.groupby(["cutoff", "learner_id"], sort=False).head(5)
            top5_sets = top5.groupby(["cutoff", "learner_id"], sort=False)["kc_id"].apply(set).to_dict()
        else:
            top5_sets = {}

        cov_vals = []
        for key in err_keys:
            err_set = fut_err_sets[key]
            picked = top5_sets.get(key, ())
            cov_vals.append(len(err_set.intersection(picked)) / len(err_set))
        cov5 = round(float(np.mean(cov_vals)), 4) if cov_vals else 0.0

        row = {
            "rule": name,
            "n_flagged_pairs": n_flagged_pairs,
            "n_flagged_with_fut_7d": n_flagged_with_fut,
            "n_flagged_fut_answers": gap_meta.get("n_flagged_answers", 0),
            "flagged_fut_acc": flagged_acc,
            "nonflagged_fut_acc": gap_meta.get("nonflagged_acc"),
            "flag_precision_err_rate": flag_precision,
            "overall_acc_gap": gap,
            "overall_gap_ci95_lo": gap_ci[0] if gap_ci else None,
            "overall_gap_ci95_hi": gap_ci[1] if gap_ci else None,
            "within_kc_acc_gap": wkc_gap,
            "within_kc_gap_ci95_lo": wkc_ci[0] if wkc_ci else None,
            "within_kc_gap_ci95_hi": wkc_ci[1] if wkc_ci else None,
            "within_kc_comparable_kcs": n_comp,
            "future_error_coverage_at_5": cov5,
        }
        rows.append(row)
        print(
            f"  {name:20s}: flagged={n_flagged_pairs:6d} (fut={n_flagged_with_fut:5d}) | "
            f"prec(err)={flag_precision:.4f} | gap={gap:+.4f} {gap_ci} | "
            f"within-KC={wkc_gap:+.4f} {wkc_ci} | fe_cov@5={cov5:.4f}"
        )

    df = pd.DataFrame(rows)
    return df, {
        "experiment": "E3b_beta_screening",
        "course": "courses/ednet/2001",
        "weak_threshold": WEAK_THRESHOLD,
        "cutoffs_unix": [int(c) for c in cutoffs],
        "causal_global_prior_p0_by_cutoff": prior_means,
        "horizon_days": HORIZON_DAYS,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "learner_id",
        "coverage_definition": (
            "KC-level future_error_coverage@5: among (cutoff, learner) pairs with >=1 incorrect answer "
            "in [T, T+7d), mean fraction of those future-error KCs appearing in the rule's top-5 flagged KCs "
            "(ranked by P(theta < 0.60) desc for Beta rules, or 1-acc desc then n desc for fixed rule)."
        ),
        "results": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_a, payload_a = run_part_a()
    df_b, payload_b = run_part_b()

    df_a.to_csv(OUT_DIR / "e3_forgetting_bkt.csv", index=False)
    (OUT_DIR / "e3_forgetting_bkt.json").write_text(
        json.dumps(payload_a, indent=2) + "\n", encoding="utf-8"
    )
    df_b.to_csv(OUT_DIR / "e3_beta_screening.csv", index=False)
    (OUT_DIR / "e3_beta_screening.json").write_text(
        json.dumps(payload_b, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved E3 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
