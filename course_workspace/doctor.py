"""Read-only diagnostic checks for one course workspace."""

import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .snapshot import ROSTER_FILE, roster_populations, sha256_file

OK = "ok"
WARN = "warn"
FAIL = "fail"

REQUIRED_SUBDIRS = ("data",)
OPTIONAL_SUBDIRS = ("learner_model", "recommendations", "kt")


def _check(name, status, detail):
    return {"name": name, "status": status, "detail": detail}


def _read_json(path):
    """Return ``(data, error)`` where ``data`` is a dict on success."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, str(error)
    if not isinstance(payload, dict):
        return None, f"expected JSON object, got {type(payload).__name__}"
    return payload, None


def _current_mapping_version(data_dir):
    """Return ``(version, source_name, warning)`` from the exported mapping files."""
    report_path = data_dir / "question_answer_mapping_report.csv"
    if report_path.is_file():
        try:
            with report_path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            versions = sorted(
                {str(row.get("mapping_version", "")).strip() for row in rows if row.get("mapping_version")}
            )
            if len(versions) == 1:
                return versions[0], report_path.name, None
            if len(versions) > 1:
                return None, report_path.name, f"multiple mapping_version values: {versions}"
        except (OSError, csv.Error) as error:
            return None, report_path.name, f"unreadable: {error}"

    topic_map_path = data_dir / "kc_topic_map.csv"
    if topic_map_path.is_file():
        try:
            with topic_map_path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            versions = sorted(
                {str(row.get("mapping_version", "")).strip() for row in rows if row.get("mapping_version")}
            )
            if len(versions) == 1:
                return versions[0], topic_map_path.name, None
            if len(versions) > 1:
                return None, topic_map_path.name, f"multiple mapping_version values: {versions}"
        except (OSError, csv.Error) as error:
            return None, topic_map_path.name, f"unreadable: {error}"

    return None, None, None


def _resolve_under(base_dir, relative_path):
    """Resolve ``relative_path`` under ``base_dir``, rejecting escapes."""
    base = Path(base_dir).resolve()
    target = (base / relative_path).resolve()
    if target != base and base not in target.parents:
        return None
    return target


def _check_workspace(workspace):
    if not workspace.base.is_dir():
        return [_check("workspace", FAIL, f"directory not found: {workspace.base}")]
    missing_req = [name for name in REQUIRED_SUBDIRS if not (workspace.base / name).is_dir()]
    if missing_req:
        return [_check("workspace", FAIL, f"missing required subdir(s): {', '.join(missing_req)}")]
    missing_opt = [name for name in OPTIONAL_SUBDIRS if not (workspace.base / name).is_dir()]
    if missing_opt:
        return [
            _check(
                "workspace",
                WARN,
                f"present; missing optional subdir(s): {', '.join(missing_opt)}",
            )
        ]
    return [_check("workspace", OK, f"all key subdirs present under {workspace.base}")]


def _check_collection_manifest(workspace):
    path = workspace.data / "collection_manifest.json"
    if not path.is_file():
        return _check("collection_manifest", WARN, f"missing: {path.name}")
    data, error = _read_json(path)
    if error:
        return _check("collection_manifest", FAIL, f"corrupt JSON: {error}")
    course_id = data.get("course_id")
    if data.get("offline_only"):
        source = data.get("source")
        src_note = f", source={source}" if source else ""
        return _check(
            "collection_manifest",
            WARN,
            f"offline_only=true{src_note}, course_id={course_id} (cannot be published to Moodle)",
        )
    parts = [f"course_id={course_id}"]
    if data.get("collected_at") is not None:
        parts.append(f"collected_at={data['collected_at']}")
    return _check("collection_manifest", OK, ", ".join(parts))


def _check_roster(workspace):
    path = workspace.data / ROSTER_FILE
    if not path.is_file():
        return _check("learner_roster", FAIL, f"missing: {path.name}"), None
    try:
        frame = pd.read_csv(path, dtype={"learner_id": "string"})
        populations = roster_populations(frame, source=str(path))
    except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        return _check("learner_roster", FAIL, str(error)), None
    if not populations:
        if frame.empty:
            return _check("learner_roster", WARN, "empty roster (0 learners)"), {}
        return _check("learner_roster", WARN, "missing is_simulated column"), {}
    counts = dict(sorted(Counter(populations.values()).items()))
    summary = ", ".join(f"{name}={count}" for name, count in counts.items())
    return _check("learner_roster", OK, f"{len(populations)} learners ({summary})"), counts


def _check_active_model(workspace, roster_counts):
    path = workspace.active_model_file
    if not path.is_file():
        return [
            _check("active_model", OK, "not present (cold-start default BKT)"),
            _check("model_artifacts", OK, "no trained model artifacts required for cold start"),
        ]
    model, error = _read_json(path)
    if error:
        return [_check("active_model", FAIL, f"corrupt JSON: {error}")]

    phase = model.get("phase")
    estimator = model.get("estimator")
    training_pop = model.get("training_population")
    mapping_version = model.get("mapping_version")

    issues = []
    status = OK
    if phase not in (1, 2, 3):
        status = FAIL
        issues.append(f"invalid phase={phase!r} (expected 1, 2, or 3)")

    if training_pop and roster_counts:
        if training_pop not in roster_counts:
            if status != FAIL:
                status = WARN
            issues.append(
                f"training_population={training_pop} not present in roster "
                f"({', '.join(sorted(roster_counts))})"
            )

    current_ver, ver_source, ver_warn = _current_mapping_version(workspace.data)
    if ver_warn:
        if status != FAIL:
            status = WARN
        issues.append(f"{ver_source}: {ver_warn}")
    elif mapping_version and current_ver and mapping_version != current_ver:
        if status != FAIL:
            status = WARN
        issues.append(
            f"stale mapping_version={mapping_version} (current {ver_source}={current_ver})"
        )

    base_detail = f"stage={phase}, estimator={estimator}, training_population={training_pop}"
    if mapping_version:
        base_detail += f", mapping_version={mapping_version}"
    detail = base_detail if not issues else f"{base_detail}; {'; '.join(issues)}"
    checks = [_check("active_model", status, detail)]

    artifact_issues = []
    artifact_notes = []
    if estimator == "bkt_fitted":
        rel_params = model.get("bkt_parameters_file")
        if not rel_params or not isinstance(rel_params, str):
            artifact_issues.append("missing bkt_parameters_file in active_model.json")
        else:
            target = _resolve_under(workspace.kt, rel_params)
            if target is None:
                artifact_issues.append(f"bkt_parameters_file escapes kt/: {rel_params}")
            elif not target.is_file():
                artifact_issues.append(f"missing bkt_parameters_file: {workspace.kt / rel_params}")
            else:
                artifact_notes.append(f"bkt_parameters_file={rel_params}")

    if phase == 3:
        selected_path = workspace.kt / "artifacts" / "selected_model.json"
        if not selected_path.is_file():
            artifact_issues.append(f"missing selected_model.json: {selected_path}")
        else:
            selected, sel_error = _read_json(selected_path)
            if sel_error:
                artifact_issues.append(f"corrupt selected_model.json: {sel_error}")
            else:
                artifact_notes.append("selected_model.json=ok")
                checkpoint = (model.get("deep_model") or {}).get("checkpoint")
                if checkpoint:
                    ckpt_path = _resolve_under(workspace.kt, checkpoint)
                    if ckpt_path is None:
                        artifact_issues.append(f"checkpoint escapes kt/: {checkpoint}")
                    elif not ckpt_path.is_file():
                        artifact_issues.append(f"missing checkpoint: {workspace.kt / checkpoint}")
                    else:
                        artifact_notes.append(f"checkpoint={checkpoint}")

    if artifact_issues:
        checks.append(_check("model_artifacts", FAIL, "; ".join(artifact_issues)))
    else:
        note = ", ".join(artifact_notes) if artifact_notes else "no additional artifacts required"
        checks.append(_check("model_artifacts", OK, note))
    return checks


def _check_learner_model_manifest(workspace):
    path = workspace.learner_model / "build_manifest.json"
    if not path.is_file():
        return _check("learner_model_manifest", WARN, "not built yet (missing build_manifest.json)")
    data, error = _read_json(path)
    if error:
        return _check("learner_model_manifest", FAIL, f"corrupt JSON: {error}")
    parts = [
        f"learners={data.get('learner_count')}",
        f"population={data.get('source_population')}",
    ]
    lm_mapping = (data.get("mapping") or {}).get("version")
    if lm_mapping:
        parts.append(f"mapping_version={lm_mapping}")
    current_ver, ver_source, _ = _current_mapping_version(workspace.data)
    if lm_mapping and current_ver and lm_mapping != current_ver:
        return _check(
            "learner_model_manifest",
            WARN,
            f"{', '.join(parts)}; stale vs {ver_source}={current_ver}",
        )
    return _check("learner_model_manifest", OK, ", ".join(parts))


def _check_recommendation_manifest(workspace):
    path = workspace.recommendations / "recommendation_manifest.json"
    if not path.is_file():
        return _check(
            "recommendation_manifest",
            WARN,
            "not generated yet (missing recommendation_manifest.json)",
        )
    data, error = _read_json(path)
    if error:
        return _check("recommendation_manifest", FAIL, f"corrupt JSON: {error}")
    config = data.get("configuration") or {}
    summary = data.get("summary") or {}
    prereq = (
        config.get("prerequisite_relation")
        or config.get("prerequisite_source")
        or data.get("prerequisite_source")
    )
    learners = summary.get("learners", data.get("learner_count"))
    parts = [
        f"learners={learners}",
        f"prerequisite_source={prereq}",
        f"version={data.get('recommender_version')}",
    ]
    build_path = workspace.learner_model / "build_manifest.json"
    recorded_sha = ((data.get("inputs") or {}).get("build_manifest") or {}).get("sha256")
    if recorded_sha and build_path.is_file():
        try:
            actual_sha = sha256_file(build_path)
        except OSError:
            actual_sha = None
        if actual_sha and actual_sha != recorded_sha:
            return _check(
                "recommendation_manifest",
                WARN,
                f"{', '.join(parts)}; build_manifest sha256 mismatch (stale recommendations)",
            )
    return _check("recommendation_manifest", OK, ", ".join(parts))


def _check_worker(workspace):
    lock_path = workspace.worker / "lock"
    state_path = workspace.worker / "state.json"
    lock_note = "lock=present" if lock_path.exists() else "lock=absent"
    if not state_path.is_file():
        return _check("worker", OK, f"{lock_note}, state.json=absent")
    state, error = _read_json(state_path)
    if error:
        return _check("worker", WARN, f"{lock_note}, corrupt state.json: {error}")
    parts = [lock_note]
    for key in ("last_refresh", "last_full_run"):
        if key in state:
            value = state[key]
            if isinstance(value, dict):
                stamp = value.get("completed_at") or value.get("finished_at") or value.get("at")
                parts.append(f"{key}={stamp or 'recorded'}")
            else:
                parts.append(f"{key}=recorded")
    if "last_error" in state and state["last_error"]:
        err = state["last_error"]
        err_msg = err.get("error", str(err)) if isinstance(err, dict) else str(err)
        err_at = err.get("at", "") if isinstance(err, dict) else ""
        snippet = err_msg.splitlines()[0][:120] if err_msg else "error"
        at_note = f" at {err_at}" if err_at else ""
        parts.append(f"last_error={snippet}{at_note}")
        return _check("worker", WARN, ", ".join(parts))
    return _check("worker", OK, ", ".join(parts))


def inspect_workspace(workspace):
    """Run all read-only diagnostic checks on ``workspace`` and return a report dict."""
    checks = _check_workspace(workspace)
    if checks[0]["status"] == FAIL:
        return _build_report(workspace, checks)

    checks.append(_check_collection_manifest(workspace))
    roster_check, roster_counts = _check_roster(workspace)
    checks.append(roster_check)
    checks.extend(_check_active_model(workspace, roster_counts))
    checks.append(_check_learner_model_manifest(workspace))
    checks.append(_check_recommendation_manifest(workspace))
    checks.append(_check_worker(workspace))
    return _build_report(workspace, checks)


def _build_report(workspace, checks):
    counts = Counter(check["status"] for check in checks)
    summary = {
        OK: counts.get(OK, 0),
        WARN: counts.get(WARN, 0),
        FAIL: counts.get(FAIL, 0),
    }
    return {
        "course_id": workspace.course_id,
        "site": workspace.site,
        "base": str(workspace.base),
        "ok": summary[FAIL] == 0,
        "summary": summary,
        "checks": checks,
    }


def format_report(report):
    """Format a doctor report dict as a concise human-readable table."""
    lines = [
        f"Workspace: {report['base']} (site={report['site']}, course={report['course_id']})",
        f"{'CHECK':24} {'STATUS':6} DETAIL",
    ]
    for check in report["checks"]:
        lines.append(f"{check['name']:24} {check['status']:6} {check['detail']}")
    s = report["summary"]
    lines.append(f"Summary: {s[OK]} ok, {s[WARN]} warn, {s[FAIL]} fail")
    return "\n".join(lines)
