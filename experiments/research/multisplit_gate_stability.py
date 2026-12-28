#!/usr/bin/env python3
"""E2: Multi-split stability of KT models & promotion gate on courses/ednet/2001/.

Runs 5 independent learner-level splits (seeds 101, 102, 103, 104, 105) using
the repository's exact split ratio (70/10/20 train/valid/test from
``knowledge_tracing/prepare_data.py`` — note the prompt wrote 60/20/20) and the
exact promotion gate logic from ``knowledge_engine/phase.py`` and
``knowledge_engine/opponents.py``:
  - Default BKT
  - Fitted per-KC BKT (grid MLE on training fold)
  - Cross-fitted 4-feature logistic baseline (5-fold cross-fitting on train learners)
  - AKT (1 seed=42, selected by validation AUC, temperature-scaled on validation)

All temporary pyKT files and checkpoints live under ``/tmp/afk_exp_e2/`` and are
removed on exit. Strictly read-only on ``courses/ednet/2001/``.

Outputs (under ``experiments/results/afk_2026_12_27/``):
  - ``e2_multisplit_stability.csv``
  - ``e2_multisplit_stability.json``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge_engine import config as ke_config
from knowledge_engine import opponents
from knowledge_engine.bkt import DEFAULT_PARAMS
from knowledge_engine.phase import deep_test_targets
from knowledge_tracing.kt_common import load_data_config, use_course_kt_dir

COURSE_DIR = ROOT / "courses" / "ednet" / "2001"
DATA_DIR = COURSE_DIR / "data"
KT_DIR_ORIG = COURSE_DIR / "kt"
OUT_DIR = ROOT / "experiments" / "results" / "afk_2026_12_27"
TMP_ROOT = Path("/tmp/afk_exp_e2")
TRITON_CACHE = Path("/tmp/afk_exp_triton")
KT_SCRIPTS = ROOT / "knowledge_tracing"
DEFAULT_SEEDS = [101, 102, 103, 104, 105]
AKT_SEED = 42
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261201


def _run_kt_script(script: str, args: list[str], kt_dir: Path) -> float:
    TRITON_CACHE.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "KT_COURSE_DIR": str(kt_dir.resolve()),
        "TRITON_CACHE_DIR": str(TRITON_CACHE),
    }
    cmd = [sys.executable, str(KT_SCRIPTS / script), *args]
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return time.perf_counter() - t0


def _evaluate_cpu_models(kt_dir: Path, bootstrap_reps: int = BOOTSTRAP_REPS) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run Default BKT, Fitted BKT, and Cross-fitted Logistic on one prepared kt_dir."""
    with use_course_kt_dir(kt_dir):
        data_cfg = load_data_config(ke_config.DEEP_DATASET_NAME)
        dpath = Path(data_cfg["dpath"])
        train_valid = pd.read_csv(dpath / data_cfg["train_valid_file"])
        train_rows = train_valid[train_valid["fold"].eq(0)].reset_index(drop=True)
        test_rows = pd.read_csv(dpath / data_cfg["test_file"])
        qmap = pd.read_csv(Path(data_cfg["mapping_dir"]) / "question_map.csv").sort_values("questions")
        item_kc = qmap["concepts"].to_numpy(dtype=int)
        num_q = int(data_cfg["num_q"])
        num_c = int(data_cfg["num_c"])

        targets = deep_test_targets(data_cfg, DEFAULT_PARAMS)
        y = targets["response"].to_numpy(dtype=int)
        learners = targets["learner_id"].to_numpy()
        p_default = targets["bkt"].to_numpy(dtype=float)

        fitted = opponents.fit_bkt_on_train(train_rows)
        p_fitted = opponents.bkt_predictions(test_rows, fitted)
        p_logistic, _ = opponents.crossfit_logistic(
            train_rows, test_rows, item_kc, num_q, num_c, folds=5, seed=BOOTSTRAP_SEED
        )

    return (
        {
            "n_test_learners": int(len(np.unique(learners))),
            "n_targets": int(len(y)),
            "n_train_windows": int(len(train_rows)),
            "n_test_windows": int(len(test_rows)),
        },
        targets,
        train_rows,
        test_rows,
        p_default,
        p_fitted,
        p_logistic,
    )


def _load_akt_predictions(kt_dir: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict]:
    sys.path.insert(0, str(KT_SCRIPTS))
    from evaluate import parse_predictions

    pred_dir = kt_dir / "artifacts" / "evaluation" / "predictions"
    test_txt = pred_dir / f"akt_seed{seed}_test_predictions.txt"
    valid_txt = pred_dir / f"akt_seed{seed}_valid_predictions.txt"
    run_summary = json.loads(
        (kt_dir / "artifacts" / "akt" / f"seed{seed}" / "run_summary.json").read_text(encoding="utf-8")
    )
    if not test_txt.is_file():
        raise FileNotFoundError(f"No AKT test predictions found: {test_txt}")
    y_deep, p_akt = parse_predictions(test_txt)
    y_valid, p_valid = None, None
    if valid_txt.is_file():
        y_valid, p_valid = parse_predictions(valid_txt)
    return y_deep, p_akt, y_valid, p_valid, run_summary


def _eval_one_split(split_seed: int, run_akt: bool = True) -> dict:
    kt_dir = TMP_ROOT / f"split_{split_seed}"
    if kt_dir.exists():
        shutil.rmtree(kt_dir)
    prepared_dir = kt_dir / "processed"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    t_split0 = time.perf_counter()
    t_prep = _run_kt_script(
        "prepare_data.py",
        [
            "--dataset-name", ke_config.DEEP_DATASET_NAME,
            "--input", str(DATA_DIR / "question_answer_events.csv"),
            "--question-mapping", str(DATA_DIR / "moodle_question_kc_map.csv"),
            "--output-dir", str(prepared_dir),
            "--seed", str(split_seed),
        ],
        kt_dir=kt_dir,
    )
    t_init = _run_kt_script(
        "init_pykt_dataset.py",
        [
            "--dataset-name", ke_config.DEEP_DATASET_NAME,
            "--input", str(prepared_dir / "pykt_formatted_sequences.csv"),
        ],
        kt_dir=kt_dir,
    )

    t_train = 0.0
    t_eval = 0.0
    akt_info = None
    if run_akt:
        t_train = _run_kt_script(
            "train.py",
            [
                "--dataset-name", ke_config.DEEP_DATASET_NAME,
                "--models", "akt",
                "--seeds", str(AKT_SEED),
            ],
            kt_dir=kt_dir,
        )
        t_eval = _run_kt_script(
            "evaluate.py",
            [
                "--dataset-name", ke_config.DEEP_DATASET_NAME,
                "--models", "akt",
                "--valid-dumps",
            ],
            kt_dir=kt_dir,
        )

    t_cpu0 = time.perf_counter()
    meta, targets, _, _, p_default, p_fitted, p_logistic = _evaluate_cpu_models(kt_dir)
    y = targets["response"].to_numpy(dtype=int)
    learners = targets["learner_id"].to_numpy()

    predictors = {
        "bkt_default": p_default,
        "bkt_fitted": p_fitted,
        "logistic": p_logistic,
    }
    pairs = [
        ("bkt_fitted", "bkt_default"),
        ("logistic", "bkt_fitted"),
        ("logistic", "bkt_default"),
    ]

    temperature = None
    p_akt_cal = None
    if run_akt:
        y_deep, p_akt, y_valid, p_valid, run_summary = _load_akt_predictions(kt_dir, AKT_SEED)
        if len(p_akt) != len(y) or not (np.asarray(y_deep, dtype=int) == y).all():
            raise ValueError(f"AKT prediction targets mismatch gate targets ({len(p_akt)} vs {len(y)})")
        predictors["akt"] = p_akt
        pairs += [("akt", "bkt_fitted"), ("akt", "logistic"), ("akt", "bkt_default")]
        if y_valid is not None and p_valid is not None:
            temperature = float(opponents.fit_temperature(y_valid, p_valid))
            p_akt_cal = opponents.apply_temperature(p_akt, temperature)
        akt_info = {
            "best_epoch": run_summary.get("best_epoch"),
            "valid_auc": round(float(run_summary.get("valid_auc", 0.0)), 4),
            "train_seconds": run_summary.get("train_seconds"),
            "temperature": round(temperature, 4) if temperature is not None else None,
        }

    gate = opponents.paired_auc_intervals(
        y, learners, predictors, pairs, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED
    )
    t_cpu = time.perf_counter() - t_cpu0

    def _ece(p):
        return round(opponents.expected_calibration_error(y, p), 4)

    def _ll(p):
        return round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4)

    diffs = gate["differences"]
    fitted_beats_default = diffs["bkt_fitted - bkt_default"]["ci_95"][0] > 0
    logistic_beats_fitted = diffs["logistic - bkt_fitted"]["ci_95"][0] > 0
    akt_beats_fitted = (diffs["akt - bkt_fitted"]["ci_95"][0] > 0) if run_akt else None
    akt_beats_logistic = (diffs["akt - logistic"]["ci_95"][0] > 0) if run_akt else None
    akt_promoted = bool(akt_beats_fitted and akt_beats_logistic) if run_akt else None

    row = {
        "split_seed": split_seed,
        "n_test_learners": meta["n_test_learners"],
        "n_targets": meta["n_targets"],
        "auc_bkt_default": gate["auc"]["bkt_default"],
        "auc_bkt_fitted": gate["auc"]["bkt_fitted"],
        "auc_logistic": gate["auc"]["logistic"],
        "auc_akt": gate["auc"].get("akt") if run_akt else None,
        "ece_bkt_default": _ece(p_default),
        "ece_bkt_fitted": _ece(p_fitted),
        "ece_logistic": _ece(p_logistic),
        "ece_akt": _ece(predictors["akt"]) if run_akt else None,
        "ece_akt_cal": _ece(p_akt_cal) if p_akt_cal is not None else None,
        "logloss_bkt_default": _ll(p_default),
        "logloss_bkt_fitted": _ll(p_fitted),
        "logloss_logistic": _ll(p_logistic),
        "logloss_akt": _ll(predictors["akt"]) if run_akt else None,
        "diff_fitted_minus_default": diffs["bkt_fitted - bkt_default"]["difference"],
        "ci_fitted_minus_default_lo": diffs["bkt_fitted - bkt_default"]["ci_95"][0],
        "ci_fitted_minus_default_hi": diffs["bkt_fitted - bkt_default"]["ci_95"][1],
        "diff_logistic_minus_fitted": diffs["logistic - bkt_fitted"]["difference"],
        "ci_logistic_minus_fitted_lo": diffs["logistic - bkt_fitted"]["ci_95"][0],
        "ci_logistic_minus_fitted_hi": diffs["logistic - bkt_fitted"]["ci_95"][1],
        "diff_akt_minus_fitted": diffs["akt - bkt_fitted"]["difference"] if run_akt else None,
        "ci_akt_minus_fitted_lo": diffs["akt - bkt_fitted"]["ci_95"][0] if run_akt else None,
        "ci_akt_minus_fitted_hi": diffs["akt - bkt_fitted"]["ci_95"][1] if run_akt else None,
        "diff_akt_minus_logistic": diffs["akt - logistic"]["difference"] if run_akt else None,
        "ci_akt_minus_logistic_lo": diffs["akt - logistic"]["ci_95"][0] if run_akt else None,
        "ci_akt_minus_logistic_hi": diffs["akt - logistic"]["ci_95"][1] if run_akt else None,
        "fitted_beats_default": bool(fitted_beats_default),
        "logistic_beats_fitted": bool(logistic_beats_fitted),
        "akt_beats_fitted": akt_beats_fitted,
        "akt_beats_logistic": akt_beats_logistic,
        "akt_promoted": akt_promoted,
        "akt_best_epoch": akt_info["best_epoch"] if akt_info else None,
        "akt_temperature": akt_info["temperature"] if akt_info else None,
        "prep_init_s": round(t_prep + t_init, 2),
        "akt_train_s": round(t_train, 2),
        "akt_eval_s": round(t_eval, 2),
        "cpu_eval_s": round(t_cpu, 2),
        "total_split_s": round(time.perf_counter() - t_split0, 2),
    }
    # Clean split artifacts immediately to keep /tmp lean.
    shutil.rmtree(kt_dir, ignore_errors=True)
    return row


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--skip-akt", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    run_akt = not args.skip_akt

    try:
        # 1) CPU sanity check against original split (seed 20240116)
        print("Sanity check on original split (courses/ednet/2001, seed 20240116, CPU models only)...")
        orig_meta, orig_targets, _, _, op_def, op_fit, op_log = _evaluate_cpu_models(KT_DIR_ORIG)
        orig_y = orig_targets["response"].to_numpy(dtype=int)
        orig_check = {
            "seed": 20240116,
            "n_targets": orig_meta["n_targets"],
            "auc_bkt_default": round(float(roc_auc_score(orig_y, op_def)), 4),
            "auc_bkt_fitted": round(float(roc_auc_score(orig_y, op_fit)), 4),
            "auc_logistic": round(float(roc_auc_score(orig_y, op_log)), 4),
        }
        print(f"  original split reproduced: {orig_check}")

        # 2) Multi-split evaluation
        rows = []
        for idx, seed in enumerate(args.seeds, start=1):
            print(f"\n[{idx}/{len(args.seeds)}] Split seed={seed} (run_akt={run_akt})...", flush=True)
            row = _eval_one_split(seed, run_akt=run_akt)
            rows.append(row)
            msg = (
                f"  seed={seed}: targets={row['n_targets']} | "
                f"default={row['auc_bkt_default']:.4f}, fitted={row['auc_bkt_fitted']:.4f}, "
                f"logistic={row['auc_logistic']:.4f}"
            )
            if run_akt:
                msg += (
                    f", akt={row['auc_akt']:.4f} "
                    f"(akt-log={row['diff_akt_minus_logistic']:+.4f} "
                    f"[{row['ci_akt_minus_logistic_lo']:+.4f}, {row['ci_akt_minus_logistic_hi']:+.4f}], "
                    f"promoted={row['akt_promoted']})"
                )
            msg += f" | time={row['total_split_s']:.1f}s"
            print(msg, flush=True)

        df_out = pd.DataFrame(rows)
        csv_out = OUT_DIR / "e2_multisplit_stability.csv"
        json_out = OUT_DIR / "e2_multisplit_stability.json"
        df_out.to_csv(csv_out, index=False)

        summary = {
            "n_splits": len(rows),
            "auc_bkt_default": _stats([r["auc_bkt_default"] for r in rows]),
            "auc_bkt_fitted": _stats([r["auc_bkt_fitted"] for r in rows]),
            "auc_logistic": _stats([r["auc_logistic"] for r in rows]),
            "diff_fitted_minus_default": _stats([r["diff_fitted_minus_default"] for r in rows]),
            "diff_logistic_minus_fitted": _stats([r["diff_logistic_minus_fitted"] for r in rows]),
            "fitted_bkt_beats_default_count": sum(1 for r in rows if r["fitted_beats_default"]),
            "fitted_bkt_beats_default_rate": round(sum(1 for r in rows if r["fitted_beats_default"]) / len(rows), 4),
            "logistic_beats_fitted_count": sum(1 for r in rows if r["logistic_beats_fitted"]),
            "logistic_beats_fitted_rate": round(sum(1 for r in rows if r["logistic_beats_fitted"]) / len(rows), 4),
        }
        if run_akt:
            summary.update(
                {
                    "auc_akt": _stats([r["auc_akt"] for r in rows]),
                    "diff_akt_minus_fitted": _stats([r["diff_akt_minus_fitted"] for r in rows]),
                    "diff_akt_minus_logistic": _stats([r["diff_akt_minus_logistic"] for r in rows]),
                    "akt_beats_fitted_count": sum(1 for r in rows if r["akt_beats_fitted"]),
                    "akt_beats_fitted_rate": round(sum(1 for r in rows if r["akt_beats_fitted"]) / len(rows), 4),
                    "akt_beats_logistic_count": sum(1 for r in rows if r["akt_beats_logistic"]),
                    "akt_beats_logistic_rate": round(sum(1 for r in rows if r["akt_beats_logistic"]) / len(rows), 4),
                    "akt_promoted_count": sum(1 for r in rows if r["akt_promoted"]),
                    "akt_promoted_rate": round(sum(1 for r in rows if r["akt_promoted"]) / len(rows), 4),
                }
            )

        payload = {
            "experiment": "E2_multisplit_gate_stability",
            "course": "courses/ednet/2001",
            "split_ratios": {"train": 0.70, "valid": 0.10, "test": 0.20},
            "split_ratio_note": "Matches repository knowledge_tracing/prepare_data.py SPLIT_RATIOS (70/10/20).",
            "seeds": args.seeds,
            "run_akt": run_akt,
            "akt_seed": AKT_SEED if run_akt else None,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "original_split_sanity_check": orig_check,
            "summary": summary,
            "per_split": rows,
        }
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        print("\n=== E2 Summary ===")
        print(json.dumps(summary, indent=2))
        print(f"\nSaved {csv_out} and {json_out}")
    finally:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)


if __name__ == "__main__":
    main()
