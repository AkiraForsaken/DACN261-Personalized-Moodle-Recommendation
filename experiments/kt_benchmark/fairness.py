"""Chapter 4 fairness checks: is the model comparison fair?

    # 1. logistic baseline cross-fitted on the training learners (CPU), all cohorts
    .venv-kt/bin/python experiments/kt_benchmark/fairness.py crossfit
    # 2. AKT without question ids (ablation), plus an AKT rerun with validation
    #    predictions for temperature scaling (GPU)
    .venv-kt/bin/python experiments/kt_benchmark/fairness.py ablation --sizes 1000 5000
    # 3. tables from what 1 and 2 wrote
    .venv-kt/bin/python experiments/kt_benchmark/fairness.py report

1. **Cross-fitting.** In the main benchmark the logistic baseline's four weights are fitted on
   the validation learners (its difficulty features come from the training
   learners, so fitting on them would leak). Cross-fitting removes that
   exception: the training learners are split into 5 groups, each group's
   features come from the other groups' statistics, and the weights are fitted
   on all training learners (knowledge_engine.opponents.crossfit_logistic, the
   same code as the course's promotion gate).
2. **AKT without question ids.** AKT sees which question was asked; DKT, SAKT
   and DKVMN see only the KC. To separate sequence modelling from item
   difficulty, AKT is retrained with every question id replaced by its KC id
   (``num_q = num_c``), same cohort, split, seeds 42-44 and configuration.
   An unchanged AKT is retrained next to it, because the main benchmark's
   checkpoints were not kept and its validation predictions are needed for (3).
3. **Calibration.** A temperature is fitted on each rerun seed's validation
   predictions and applied to that seed's test predictions; ECE before and
   after on the test targets.

Outputs: ``data/benchmarks/ednet_kt1_<N>/evaluation_fairness/`` and
``data/benchmarks/ednet_kt1_<N>_ablation/``. The main benchmark's
outputs (``kt/artifacts/evaluation/``) are not touched. Benchmark only: nothing here reaches a
course (knowledge_tracing/configs and artifacts are untouched).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "knowledge_tracing")]

from knowledge_engine import opponents  # noqa: E402

BENCH = ROOT / "data" / "benchmarks"
DATASET = "ednet_kt1"
SEEDS = (42, 43, 44)
ALL_SIZES = (300, 1000, 2000, 5000, 10000, 20000)
# The project's training environment when present (local), else this interpreter (Colab).
PY = ROOT / ".venv-kt" / "bin" / "python"
if not PY.is_file():
    PY = Path(sys.executable)


def parse_predictions(path):
    from evaluate import parse_predictions as parse  # knowledge_tracing/evaluate.py

    return parse(path)


# ---------------------------------------------------------------- data


def cohort_dir(n):
    return BENCH / f"{DATASET}_{n}" / "kt"


def data_config(kt_dir):
    cfg = json.loads((kt_dir / "data_config.json").read_text())[DATASET]
    cfg = dict(cfg)
    cfg["dpath"] = str(kt_dir / cfg["dpath"])
    cfg["mapping_dir"] = str(kt_dir / cfg.get("mapping_dir", "processed"))
    return cfg


def rows(kt_dir):
    cfg = data_config(kt_dir)
    tv = pd.read_csv(Path(cfg["dpath"]) / cfg["train_valid_file"])
    test = pd.read_csv(Path(cfg["dpath"]) / cfg["test_file"])
    item_kc = (
        pd.read_csv(Path(cfg["mapping_dir"]) / "question_map.csv")
        .sort_values("questions")["concepts"].to_numpy()
    )
    return cfg, tv[tv["fold"] == 0], tv[tv["fold"] == 1], test, item_kc


def seed_mean(pred_dir, model, kind="test", y=None):
    files = sorted(Path(pred_dir).glob(f"{model}_seed*_{kind}_predictions.txt"))
    probs = []
    for f in files:
        ys, ps = parse_predictions(f)
        if y is not None and not np.array_equal(ys, y):
            raise RuntimeError(f"{f}: targets differ from the test targets")
        probs.append(ps)
    return (np.mean(probs, axis=0) if probs else None), len(files)


# ---------------------------------------------------------------- 1. crossfit


def logistic_on_validation(train, valid, test, item_kc, num_q, num_c):
    """The main benchmark's baseline: weights fitted on the validation learners."""
    from sklearn.linear_model import LogisticRegression

    stats = opponents.train_statistics(train, item_kc, num_q, num_c)
    X_valid, y_valid = opponents.feature_table(valid, stats)
    X_test, _ = opponents.feature_table(test, stats)
    model = LogisticRegression(C=1.0, max_iter=1000).fit(X_valid, y_valid)
    return model.predict_proba(X_test)[:, 1]


def crossfit(sizes):
    for n in sizes:
        kt = cohort_dir(n)
        cfg, train, valid, test, item_kc = rows(kt)
        y = np.array([int(r) for _, row in test.iterrows()
                      for r in opponents.unpadded(row)[2][1:]])
        learners = opponents.target_learners(test)
        p_cross, model = opponents.crossfit_logistic(train, test, item_kc, cfg["num_q"], cfg["num_c"])
        p_valid = logistic_on_validation(train, valid, test, item_kc, cfg["num_q"], cfg["num_c"])
        pred_dir = kt / "artifacts" / "evaluation" / "predictions"
        predictors = {"logistic_crossfit": p_cross, "logistic_validation": p_valid}
        for model_name in ("akt", "dkt"):
            mean, _ = seed_mean(pred_dir, model_name, y=y)
            if mean is not None:
                predictors[model_name] = mean
        pairs = [("logistic_crossfit", "logistic_validation")]
        pairs += [(m, "logistic_crossfit") for m in ("akt", "dkt") if m in predictors]
        result = opponents.paired_auc_intervals(y, learners, predictors, pairs)
        result["ece"] = {k: round(opponents.expected_calibration_error(y, v), 4)
                         for k, v in predictors.items()}
        result["crossfit_weights"] = dict(zip(
            opponents.LOGREG_INPUTS + ["intercept"],
            [round(float(w), 4) for w in list(model.coef_[0]) + [model.intercept_[0]]],
        ))
        out = kt.parent / "evaluation_fairness"
        out.mkdir(exist_ok=True)
        (out / "crossfit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"cohort {n}: AUC {result['auc']}  diffs {result['differences']}", flush=True)


# ---------------------------------------------------------------- 2. ablation


def make_workspace(n, variant):
    """Copy the cohort's prepared pyKT files; ``noqid`` replaces question ids by KC ids."""
    source = cohort_dir(n)
    target = BENCH / f"{DATASET}_{n}_ablation" / variant / "kt"
    if (target / "data_config.json").is_file():
        return target
    (target / "pykt").mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "processed", target / "processed", dirs_exist_ok=True)
    cfg_all = json.loads((source / "data_config.json").read_text())
    for name in ("train_valid_sequences.csv", "test_sequences.csv"):
        frame = pd.read_csv(source / "pykt" / name)
        if variant == "noqid":
            frame["questions"] = frame["concepts"]
        frame.to_csv(target / "pykt" / name, index=False)
    if variant == "noqid":
        cfg_all[DATASET]["num_q"] = cfg_all[DATASET]["num_c"]
    (target / "data_config.json").write_text(json.dumps(cfg_all, indent=2) + "\n")
    return target


def run(script, kt_dir, *args):
    env = {**os.environ, "KT_COURSE_DIR": str(kt_dir)}
    command = [str(PY), str(ROOT / "knowledge_tracing" / script), "--dataset-name", DATASET, *map(str, args)]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def ablation(sizes, epochs=None, seeds=SEEDS):
    for n in sizes:
        for variant in ("rerun", "noqid"):
            kt = make_workspace(n, variant)
            extra = ["--epochs", epochs] if epochs else []
            run("train.py", kt, "--models", "akt", "--seeds", *seeds, "--skip-existing", *extra)
            run("evaluate.py", kt, "--models", "akt", "--valid-dumps")


# ---------------------------------------------------------------- 3. report


def report(sizes):
    lines = ["# Chapter 4 fairness checks (EdNet-KT1)", ""]
    for n in sizes:
        kt = cohort_dir(n)
        out = kt.parent / "evaluation_fairness"
        crossfit_file = out / "crossfit.json"
        if crossfit_file.is_file():
            c = json.loads(crossfit_file.read_text())
            lines += [f"## Cohort {n}: logistic baseline, cross-fitted vs validation-fitted", ""]
            lines += [f"- AUC: {c['auc']}", f"- differences: {json.dumps(c['differences'])}",
                      f"- ECE: {c['ece']}", ""]
        ablation_dir = BENCH / f"{DATASET}_{n}_ablation"
        if not (ablation_dir / "noqid" / "kt" / "artifacts").is_dir():
            continue
        cfg, train, valid, test, item_kc = rows(kt)
        y = np.array([int(r) for _, row in test.iterrows()
                      for r in opponents.unpadded(row)[2][1:]])
        learners = opponents.target_learners(test)
        predictors = {}
        main, _ = seed_mean(kt / "artifacts" / "evaluation" / "predictions", "akt", y=y)
        if main is not None:
            predictors["akt_benchmark"] = main
        seeds_used = {}
        for variant in ("rerun", "noqid"):
            mean, count = seed_mean(ablation_dir / variant / "kt" / "artifacts" / "evaluation" / "predictions",
                                    "akt", y=y)
            if mean is not None:
                predictors[f"akt_{variant}"] = mean
                seeds_used[variant] = count
        dkt, _ = seed_mean(kt / "artifacts" / "evaluation" / "predictions", "dkt", y=y)
        if dkt is not None:
            predictors["dkt"] = dkt
        p_cross, _ = opponents.crossfit_logistic(train, test, item_kc, cfg["num_q"], cfg["num_c"])
        predictors["logistic_crossfit"] = p_cross
        pairs = [(a, b) for a, b in [
            ("akt_rerun", "akt_noqid"), ("akt_noqid", "dkt"), ("akt_noqid", "logistic_crossfit"),
            ("akt_rerun", "logistic_crossfit"), ("akt_rerun", "akt_benchmark"),
        ] if a in predictors and b in predictors]
        result = opponents.paired_auc_intervals(y, learners, predictors, pairs)

        # temperature per rerun seed, fitted on that seed's validation predictions
        pred_dir = ablation_dir / "rerun" / "kt" / "artifacts" / "evaluation" / "predictions"
        raw, calibrated, temperatures = [], [], []
        for seed in SEEDS:
            test_file = pred_dir / f"akt_seed{seed}_test_predictions.txt"
            valid_file = pred_dir / f"akt_seed{seed}_valid_predictions.txt"
            if not (test_file.is_file() and valid_file.is_file()):
                continue
            _, p_test = parse_predictions(test_file)
            yv, pv = parse_predictions(valid_file)
            t = opponents.fit_temperature(yv, pv)
            temperatures.append(round(t, 4))
            raw.append(p_test)
            calibrated.append(opponents.apply_temperature(p_test, t))
        calibration = None
        if raw:
            calibration = {
                "temperatures": temperatures,
                "ece_before": round(opponents.expected_calibration_error(y, np.mean(raw, 0)), 4),
                "ece_after": round(opponents.expected_calibration_error(y, np.mean(calibrated, 0)), 4),
                "ece_logistic_crossfit": round(opponents.expected_calibration_error(y, p_cross), 4),
            }
        result.update(seeds=seeds_used, calibration=calibration)
        (out).mkdir(exist_ok=True)
        (out / "ablation.json").write_text(json.dumps(result, indent=2) + "\n")
        lines += [f"## Cohort {n}: AKT without question ids", "",
                  f"- AUC: {result['auc']}", f"- differences: {json.dumps(result['differences'])}",
                  f"- calibration: {calibration}", ""]
    text = "\n".join(lines) + "\n"
    (BENCH / "fairness_report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["crossfit", "ablation", "report"])
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="ablation seeds (the 5,000 cohort was run with 42 only, for GPU time)")
    args = parser.parse_args()
    if args.command == "crossfit":
        crossfit(args.sizes or ALL_SIZES)
    elif args.command == "ablation":
        ablation(args.sizes or (1000, 5000), args.epochs, tuple(args.seeds))
    else:
        report(args.sizes or ALL_SIZES)


if __name__ == "__main__":
    main()
