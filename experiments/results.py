"""Shared helpers for the experiment notebooks.

Each experiment notebook runs the same commands a person would type (shown
before they run) and shows every result in its outputs; the executed notebook
is the published record. It also writes **aggregate** tables into
``experiments/results/<experiment>/``, a local copy for quoting numbers that is
not in git. Raw data, course workspaces and per-learner files stay in ``data/``
and ``courses/``.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY_KT = ROOT / ".venv-kt" / "bin" / "python"

# The knowledge engine stores its stage as a number (``phase`` in
# active_model.json); these are the names used in the report.
STAGE_NAMES = {
    1: "cold start: default BKT",
    2: "trained: deep model not promoted",
    3: "promoted deep model",
}
ESTIMATOR_NAMES = {
    "bkt_item_level": "default BKT",
    "bkt_fitted": "fitted BKT",
    "akt": "AKT (deep model)",
}


def run(*args, check=True):
    """Run a repository command with the KT environment's Python; print it first.

    Where that environment does not exist (Google Colab), the notebook's own
    Python runs the command.
    """
    python = PY_KT if PY_KT.is_file() else Path(sys.executable)
    command = [str(python), *map(str, args)]
    shown = ".venv-kt/bin/python" if python == PY_KT else "python"
    print("$", " ".join(shlex.quote(c) for c in [shown, *map(str, args)]), flush=True)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0 and check:
        print(result.stdout[-3000:], result.stderr[-3000:])
        raise RuntimeError(f"command failed ({result.returncode})")
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def export_gate(active_model_file, target):
    """The promotion decision without machine-specific paths."""
    model = read_json(active_model_file)
    gate = model.get("gate") or {}
    summary = {
        "decided_at": model.get("decided_at"),
        "stage": model.get("phase"),
        "stage_name": STAGE_NAMES.get(model.get("phase")),
        "estimator_in_charge": ESTIMATOR_NAMES.get(model.get("estimator"), model.get("estimator")),
        "reason": model.get("reason"),
        "rule": gate.get("rule") or model.get("gate_rule"),
        "readiness": (model.get("readiness") or {}).get("counts"),
        "held_out_learners": gate.get("n_test_learners"),
        "held_out_targets": gate.get("n_targets"),
        "auc": gate.get("auc"),
        "auc_ci_95": gate.get("auc_ci_95"),
        "differences": gate.get("differences"),
        "ece": gate.get("ece"),
        "calibration": model.get("calibration"),
        "bootstrap": gate.get("bootstrap"),
    }
    write_json(target, summary)
    return summary


def export_replay(evaluation_dir, target_dir):
    """Aggregate replay outputs (no per-learner rows, no local paths)."""
    evaluation_dir, target_dir = Path(evaluation_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, new in (
        ("summary.csv", "replay_summary.csv"),
        ("metrics.csv", "replay_per_cutoff.csv"),
        ("policy_differences.csv", "replay_rules_vs_baselines.csv"),
        ("report.md", "replay_report.md"),
    ):
        shutil.copyfile(evaluation_dir / name, target_dir / new)
    manifest = read_json(evaluation_dir / "manifest.json")
    manifest.pop("data_dir", None)
    write_json(target_dir / "replay_manifest.json", manifest)


def rescore_gate(workspace):
    """Recompute the promotion gate of a trained course without training (CPU).

    Uses what training left in ``<workspace>/kt/``: the learner split, the
    sequences and the deep model's saved test and validation predictions. Fits
    BKT and the cross-fitted logistic baseline again, rescores default BKT,
    redoes the paired learner bootstrap and the temperature, and applies the
    promotion rule. The workspace is not changed (fitted BKT parameters are
    written to a temporary folder). Returns the same fields as ``export_gate``.
    """
    from knowledge_engine import config, phase
    from knowledge_tracing.kt_common import (
        dataset_artifacts_dir,
        load_data_config,
        selected_model_path,
        use_course_kt_dir,
    )

    kt_dir = Path(workspace) / "kt"
    with use_course_kt_dir(kt_dir), tempfile.TemporaryDirectory() as scratch:
        selection = read_json(selected_model_path(config.DEEP_DATASET_NAME))
        gate = phase.run_gate(
            load_data_config(config.DEEP_DATASET_NAME),
            dataset_artifacts_dir(config.DEEP_DATASET_NAME),
            selection,
            scratch,
        )
    promoted, reason = phase.decide_promotion(gate["differences"])
    if promoted:
        estimator = phase.DEEP_MODEL
    elif gate["auc"]["bkt_fitted"] >= gate["auc"]["bkt_default"]:
        estimator = "bkt_fitted"
    else:
        estimator = "bkt_item_level"
    return {
        "estimator_in_charge": ESTIMATOR_NAMES.get(estimator, estimator),
        "reason": reason,
        "auc": gate["auc"],
        "auc_ci_95": gate["auc_ci_95"],
        "differences": gate["differences"],
        "ece": gate["ece"],
        "calibration": gate["calibration"],
        "bootstrap": gate["bootstrap"],
    }


def compare_gates(saved, recomputed):
    """Saved and recomputed gate numbers side by side, with the largest gap."""
    rows = []
    for name, auc in saved["auc"].items():
        rows.append({"number": f"AUC {name}", "saved": auc, "recomputed": recomputed["auc"].get(name)})
    for name, d in saved["differences"].items():
        rows.append({"number": f"{name} (difference)", "saved": d["difference"],
                     "recomputed": recomputed["differences"][name]["difference"]})
        for i, bound in enumerate(("lower", "upper")):
            rows.append({"number": f"{name} (95% CI {bound})", "saved": d["ci_95"][i],
                         "recomputed": recomputed["differences"][name]["ci_95"][i]})
    table = pd.DataFrame(rows)
    table["gap"] = (table["recomputed"] - table["saved"]).abs()
    return table


def gate_table(gate):
    """AUC per predictor with its 95 % interval."""
    rows = [
        {"predictor": name, "AUC": auc, "95% CI": gate["auc_ci_95"].get(name), "ECE": (gate.get("ece") or {}).get(name)}
        for name, auc in gate["auc"].items()
    ]
    return pd.DataFrame(rows)


def differences_table(differences):
    return pd.DataFrame(
        [{"comparison": k, "difference": v["difference"], "95% CI": v["ci_95"]} for k, v in differences.items()]
    )
