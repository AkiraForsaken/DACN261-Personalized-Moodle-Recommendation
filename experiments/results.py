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
    """Run a repository command with the KT environment's Python; print it first."""
    command = [str(PY_KT), *map(str, args)]
    print("$", " ".join(shlex.quote(c) for c in [".venv-kt/bin/python", *map(str, args)]), flush=True)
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
