"""Export scored Moodle question attempts in the knowledge-tracing event format."""

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from .config import t
from .db import output_dir, question_kc_mapping_file, write_csv

ANSWER_EVENT_COLUMNS = [
    "learner_id",
    "event_index",
    "item_id",
    "question_bank_entry_id",
    "kc_id",
    "kc_dimension",
    "event_type",
    "timestamp",
    "response_time_s",
    "correct",
    "raw_fraction",
    "max_mark",
    "quiz_attempt_id",
    "question_attempt_id",
    "quiz_id",
    "attempt_number",
    "mapping_version",
    "mapping_source",
]
ROSTER_COLUMNS = [
    "learner_id",
    "course_id",
    "enrol_start_unix",
    "enrol_end_unix",
    "is_simulated",
]
# Accounts created by `python -m moodle_setup simulate-learners` carry this
# ID-number prefix. Each roster row says whether its learner is one of them
# (`is_simulated`), so a real learner enrolled next to simulated ones keeps the
# `moodle_collector` population downstream.
SIMULATED_IDNUMBER_PREFIX = "SIM-"
SIMULATION_MANIFEST_NAME = "simulation_manifest.json"
# Written by `moodle_setup simulate-learners`: the attempt plan's manifest,
# including the generator's ceiling AUC that `knowledge_engine train` reports.
PLAN_MANIFEST_NAME = "simulation_plan_manifest.json"
MAPPING_REPORT_COLUMNS = [
    "status",
    "total_scored_question_attempts",
    "mapped_question_attempts",
    "unmapped_question_attempts",
    "mapping_version",
]
MAPPING_COLUMNS = {
    "question_bank_entry_id",
    "kc_id",
    "kc_dimension",
    "mapping_version",
    "mapping_source",
}


def load_question_kc_mapping(path=None):
    """Load a curated, versioned Moodle question-bank-item to KC crosswalk."""
    path = Path(path) if path is not None else question_kc_mapping_file()
    if not path.is_file():
        return None

    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Question-to-KC mapping is empty: {path}")
        missing = MAPPING_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Question-to-KC mapping {path} is missing columns: {sorted(missing)}"
            )
        rows = list(reader)

    if not rows:
        # A course without KC-tagged question categories yet: no answer can
        # be mapped, so the answer export is skipped (as without a mapping).
        print(f"WARNING: question-to-KC mapping has no rows: {path}")
        return None
    mapping = {}
    versions = set()
    for row in rows:
        question_id = row["question_bank_entry_id"].strip()
        kc_id = row["kc_id"].strip()
        dimension = row["kc_dimension"].strip().lower()
        version = row["mapping_version"].strip()
        source = row["mapping_source"].strip()
        if not all((question_id, kc_id, dimension, version, source)):
            raise ValueError(
                f"Question-to-KC mapping {path} contains an empty required value"
            )
        if question_id in mapping:
            raise ValueError(
                f"Question-to-KC mapping contains duplicate item {question_id}"
            )
        mapping[question_id] = {
            "kc_id": kc_id,
            "kc_dimension": dimension,
            "mapping_version": version,
            "mapping_source": source,
        }
        versions.add(version)
    if len(versions) != 1:
        raise ValueError(
            f"Question-to-KC mapping {path} must use exactly one mapping_version"
        )
    return mapping


def collect_learner_roster(cursor, course_id, user_filter, subset=False):
    """Write the active enrolled users, including learners without activity yet.

    Returns their Moodle user ids as a set of ints, the filter for every other
    learner table.

    The population is recorded per learner: ``is_simulated`` is 1 for an
    account with a ``SIM-`` ID number and 0 otherwise. Downstream stages label
    and estimate each learner by that flag, so a real learner in a mixed
    cohort is never treated as simulated, nor scored by a model trained on
    simulated learners.

    ``simulation_manifest.json`` is still written next to the CSVs when any
    learner is simulated (and a stale one is removed otherwise). It marks the
    export as containing simulated learners and says whether the cohort is
    ``simulated`` or ``mixed``.
    """
    # One row per learner, however many enrolment methods (manual and cohort
    # sync, say): the earliest start, and no end if any active enrolment is
    # open-ended, else the latest end. Keeping just one of the enrolments could
    # pick an expired one and drop a learner who is still enrolled.
    cursor.execute(
        f"""
        SELECT ue.userid,
               MIN(ue.timestart),
               CASE WHEN MIN(ue.timeend) = 0 THEN 0 ELSE MAX(ue.timeend) END,
               u.idnumber
        FROM {t('user_enrolments')} ue
        JOIN {t('enrol')} e ON e.id = ue.enrolid
        JOIN {t('user')} u ON u.id = ue.userid
        WHERE e.courseid = ?
          AND e.status = 0
          AND ue.status = 0
          AND u.deleted = 0
          AND u.suspended = 0
        GROUP BY ue.userid, u.idnumber
        ORDER BY ue.userid
        """,
        (course_id,),
    )
    rows, simulated = [], 0
    for user_id, start_time, end_time, idnumber in cursor.fetchall():
        if user_filter is not None and user_id not in user_filter:
            continue
        is_simulated = str(idnumber or "").startswith(SIMULATED_IDNUMBER_PREFIX)
        simulated += is_simulated
        rows.append(
            {
                "learner_id": str(user_id),
                "course_id": course_id,
                "enrol_start_unix": int(start_time or 0),
                "enrol_end_unix": int(end_time or 0),
                "is_simulated": int(is_simulated),
            }
        )
    write_csv("learner_roster.csv", rows, ROSTER_COLUMNS)
    _label_simulated_export(simulated, len(rows), subset=subset)
    return {int(row["learner_id"]) for row in rows}


def _label_simulated_export(simulated_learners, total_learners, subset=False):
    directory = output_dir()
    marker = directory / SIMULATION_MANIFEST_NAME
    if not simulated_learners and subset:
        # A learner subset says nothing about the cohort's simulated learners.
        marker.unlink(missing_ok=True)
        return
    if not simulated_learners:
        marker.unlink(missing_ok=True)
        # The simulated learners were removed: their plan no longer describes the data.
        (directory / PLAN_MANIFEST_NAME).unlink(missing_ok=True)
        return
    directory.mkdir(parents=True, exist_ok=True)
    real_learners = total_learners - simulated_learners
    cohort = "mixed" if real_learners else "simulated"
    marker.write_text(
        json.dumps(
            {
                "simulated": True,
                "cohort": cohort,
                "source": "Moodle accounts with a SIM- ID number (moodle_setup simulate-learners)",
                "simulated_learners": simulated_learners,
                "real_learners": real_learners,
                "labelling": (
                    "Each learner's population is the is_simulated column of "
                    "learner_roster.csv."
                ),
                "warning": (
                    "This export contains simulated learners. Results for them describe "
                    "the simulator, not real learners, and are not validity evidence."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"NOTE: {simulated_learners} of {total_learners} enrolled learners are simulated "
        f"({cohort} cohort); each roster row carries is_simulated."
    )


def _read_scored_question_attempts(cursor, course_id, user_ids=None):
    """Read the final graded step and response bounds for completed attempts.

    The step statistics are aggregated over this course's attempts only (and
    ``user_ids`` when given), not over the site's whole step table. The
    answer's time is its graded step's, but never later than the attempt's
    finish: a teacher's regrade days later adds a graded step and must not
    move the original answer forward in time.
    """
    if user_ids is not None and not user_ids:
        return []
    users_sql, users_args = "", []
    if user_ids is not None:
        ids = sorted(int(u) for u in user_ids)
        users_sql = f" AND {{alias}}.userid IN ({', '.join('?' for _ in ids)})"
        users_args = ids
    cursor.execute(
        f"""
        SELECT
            qa.userid,
            qa.id,
            qa.quiz,
            qa.attempt,
            qat.id,
            qbe.id,
            steps.first_time,
            CASE
                WHEN qa.timefinish > 0 AND qa.timefinish < graded_step.timecreated
                THEN qa.timefinish
                ELSE graded_step.timecreated
            END AS answered_time,
            graded_step.fraction,
            qat.maxmark
        FROM {t('quiz_attempts')} qa
        JOIN {t('quiz')} q ON q.id = qa.quiz
        JOIN {t('question_attempts')} qat
          ON qat.questionusageid = qa.uniqueid
        JOIN {t('question_versions')} qv ON qv.questionid = qat.questionid
        JOIN {t('question_bank_entries')} qbe
          ON qbe.id = qv.questionbankentryid
        JOIN (
            SELECT qas.questionattemptid,
                   MIN(qas.timecreated) AS first_time,
                   MAX(CASE WHEN qas.fraction IS NOT NULL THEN qas.sequencenumber END)
                       AS graded_sequence
            FROM {t('question_attempt_steps')} qas
            JOIN {t('question_attempts')} qat2 ON qat2.id = qas.questionattemptid
            JOIN {t('quiz_attempts')} qa2 ON qa2.uniqueid = qat2.questionusageid
            JOIN {t('quiz')} q2 ON q2.id = qa2.quiz
            WHERE q2.course = ? AND qa2.preview = 0 AND qa2.state = 'finished'
                  {users_sql.format(alias="qa2")}
            GROUP BY qas.questionattemptid
        ) steps ON steps.questionattemptid = qat.id
        JOIN {t('question_attempt_steps')} graded_step
          ON graded_step.questionattemptid = qat.id
         AND graded_step.sequencenumber = steps.graded_sequence
        WHERE q.course = ?
          AND qa.preview = 0
          AND qa.state = 'finished'
          {users_sql.format(alias="qa")}
        ORDER BY qa.userid, answered_time, qa.id, qat.slot, qat.id
        """,
        (course_id, *users_args, course_id, *users_args),
    )
    return cursor.fetchall()


def _write_mapping_report(path, total, mapped, version, status):
    row = {
        "status": status,
        "total_scored_question_attempts": total,
        "mapped_question_attempts": mapped,
        "unmapped_question_attempts": total - mapped,
        "mapping_version": version or "",
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target, then swapped in: a reader never sees half a file.
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=MAPPING_REPORT_COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    os.replace(temporary, path)


def collect_question_answer_events(
    cursor,
    course_id,
    user_filter,
    mapping_file=None,
):
    """Write one canonical answer event for each completed, graded item attempt.

    Moodle can award partial credit. ``correct`` is 1 only for full credit;
    ``raw_fraction`` preserves the graded fraction for other analyses.
    Responses without a graded fraction and items absent from the curated
    crosswalk are excluded from the KT event CSV and counted in its report.
    """
    mapping_file = mapping_file if mapping_file is not None else question_kc_mapping_file()
    mapping = load_question_kc_mapping(mapping_file)
    if mapping is None:
        write_csv("question_answer_events.csv", [], ANSWER_EVENT_COLUMNS)
        _write_mapping_report(
            output_dir() / "question_answer_mapping_report.csv",
            0,
            0,
            None,
            "skipped_missing_mapping",
        )
        print(
            "WARNING: question-answer KT export skipped; configure "
            f"MOODLE_QUESTION_KC_MAPPING with a reviewed crosswalk ({mapping_file})."
        )
        return []

    db_rows = _read_scored_question_attempts(cursor, course_id, user_filter)
    eligible = [row for row in db_rows if user_filter is None or row[0] in user_filter]
    mapped_by_learner = defaultdict(list)
    unmapped_count = 0
    for row in eligible:
        (
            learner_id,
            quiz_attempt_id,
            quiz_id,
            attempt_number,
            question_attempt_id,
            bank_entry_id,
            first_time,
            graded_time,
            fraction,
            max_mark,
        ) = row
        link = mapping.get(str(bank_entry_id))
        if link is None:
            unmapped_count += 1
            continue
        score_fraction = float(fraction)
        if not math.isfinite(score_fraction):
            raise ValueError(
                f"Moodle returned a non-finite score fraction for question attempt "
                f"{question_attempt_id}"
            )
        event_time = int(graded_time)
        # Moodle stores -1 as the first-step time of a question that was never
        # shown on screen; that is not a time, so no response time is derived.
        response_time = (
            max(0, event_time - int(first_time))
            if first_time is not None and int(first_time) > 0
            else None
        )
        mapped_by_learner[str(learner_id)].append(
            {
                "learner_id": str(learner_id),
                "item_id": f"moodle-qbe:{bank_entry_id}",
                "question_bank_entry_id": str(bank_entry_id),
                "kc_id": link["kc_id"],
                "kc_dimension": link["kc_dimension"],
                "event_type": "answer",
                "timestamp": event_time,
                "response_time_s": response_time,
                "correct": int(score_fraction >= 1.0),
                "raw_fraction": score_fraction,
                "max_mark": float(max_mark) if max_mark is not None else None,
                "quiz_attempt_id": quiz_attempt_id,
                "question_attempt_id": question_attempt_id,
                "quiz_id": quiz_id,
                "attempt_number": attempt_number,
                "mapping_version": link["mapping_version"],
                "mapping_source": link["mapping_source"],
            }
        )

    rows = []
    for learner_id in sorted(mapped_by_learner):
        events = sorted(
            mapped_by_learner[learner_id],
            key=lambda event: (
                event["timestamp"],
                event["quiz_attempt_id"],
                event["question_attempt_id"],
            ),
        )
        for event_index, event in enumerate(events, start=1):
            event["event_index"] = event_index
            event["timestamp"] = int(event["timestamp"])
            rows.append(event)

    write_csv("question_answer_events.csv", rows, ANSWER_EVENT_COLUMNS)
    version = next(iter(mapping.values()))["mapping_version"]
    _write_mapping_report(
        output_dir() / "question_answer_mapping_report.csv",
        len(eligible),
        len(rows),
        version,
        "complete" if not unmapped_count else "partial_mapping",
    )
    if unmapped_count:
        print(
            f"WARNING: excluded {unmapped_count:,} graded question attempts with no "
            "question-to-KC mapping; see question_answer_mapping_report.csv."
        )
    return rows
