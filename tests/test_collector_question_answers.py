import csv
import sqlite3
from contextvars import ContextVar

from collector import collect_question_answers as question_events
from collector import db as collector_db


class FakeCursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.query = None
        self.params = None

    def execute(self, query, params=()):
        self.query = query
        self.params = params

    def fetchall(self):
        return self.rows


def _mapping(path):
    path.write_text(
        "question_bank_entry_id,kc_id,kc_dimension,mapping_version,mapping_source\n"
        "10,KC001,Grammar,1.0,reviewed crosswalk\n"
        "20,KC002,Reading,1.0,reviewed crosswalk\n",
        encoding="utf-8",
    )
    return path


def _graded_attempt(user, attempt_id, question_attempt_id, bank_entry_id, time, fraction):
    return (
        user,
        attempt_id,
        5,
        1,
        question_attempt_id,
        bank_entry_id,
        time - 30,
        time,
        fraction,
        1.0,
    )


def test_collect_question_answer_events_maps_ids_and_preserves_partial_credit(
    tmp_path, monkeypatch
):
    mapping_file = _mapping(tmp_path / "question_kc_map.csv")
    cursor = FakeCursor(
        [
            _graded_attempt(7, 100, 1000, 20, 200, 0.5),
            _graded_attempt(7, 100, 1001, 10, 100, 1.0),
            _graded_attempt(7, 101, 1002, 99, 300, 1.0),
        ]
    )
    written = {}
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(
        question_events,
        "write_csv",
        lambda name, rows, columns: written.update(
            {name: (list(rows), list(columns))}
        ),
    )

    rows = question_events.collect_question_answer_events(
        cursor, 5, {7}, mapping_file
    )

    assert [row["event_index"] for row in rows] == [1, 2]
    assert [row["item_id"] for row in rows] == ["moodle-qbe:10", "moodle-qbe:20"]
    assert [row["correct"] for row in rows] == [1, 0]
    assert rows[1]["raw_fraction"] == 0.5
    assert rows[0]["kc_dimension"] == "grammar"
    assert rows[0]["response_time_s"] == 30
    assert rows[0]["mapping_version"] == "1.0"
    report = list(csv.DictReader((tmp_path / "question_answer_mapping_report.csv").open()))
    assert report[0]["status"] == "partial_mapping"
    assert report[0]["unmapped_question_attempts"] == "1"


def test_missing_crosswalk_is_reported_without_breaking_other_exports(
    tmp_path, monkeypatch, capsys
):
    written = {}
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(
        question_events,
        "write_csv",
        lambda name, rows, columns: written.update({name: list(rows)}),
    )

    assert question_events.collect_question_answer_events(
        FakeCursor(), 5, None, tmp_path / "missing.csv"
    ) == []
    assert written["question_answer_events.csv"] == []
    assert "skipped_missing_mapping" in (
        tmp_path / "question_answer_mapping_report.csv"
    ).read_text()
    assert "export skipped" in capsys.readouterr().out


def test_roster_includes_active_enrolments_and_applies_role_filter(tmp_path, monkeypatch):
    cursor = FakeCursor([(7, 100, 0, ""), (8, 100, 0, None), (9, 100, 0, "S-9")])
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(question_events, "write_csv", lambda *_: None)
    stale = tmp_path / "simulation_manifest.json"
    stale.write_text("{}", encoding="utf-8")
    stale_plan = tmp_path / "simulation_plan_manifest.json"
    stale_plan.write_text("{}", encoding="utf-8")

    learner_ids = question_events.collect_learner_roster(cursor, 5, {7, 9})

    assert learner_ids == {7, 9}
    assert cursor.params == (5,)
    assert "user_enrolments" in cursor.query
    # Only real learners: a manifest left by an earlier simulated export is removed.
    assert not stale.exists()
    assert not stale_plan.exists()


def test_mixed_cohort_labels_each_learner_not_the_whole_export(tmp_path, monkeypatch, capsys):
    """A real account enrolled next to SIM- accounts must stay a real learner."""
    cursor = FakeCursor([(7, 100, 0, ""), (8, 100, 0, "SIM-0001"), (9, 100, 0, "SIM-0002")])
    written = {}
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(
        question_events,
        "write_csv",
        lambda name, rows, columns: written.update({name: (rows, columns)}),
    )

    question_events.collect_learner_roster(cursor, 5, None)

    import json

    rows, columns = written["learner_roster.csv"]
    assert columns == question_events.ROSTER_COLUMNS
    assert {row["learner_id"]: row["is_simulated"] for row in rows} == {
        "7": 0,
        "8": 1,
        "9": 1,
    }
    manifest = json.loads((tmp_path / "simulation_manifest.json").read_text())
    assert manifest["simulated"] is True
    assert manifest["cohort"] == "mixed"
    assert manifest["simulated_learners"] == 2
    assert manifest["real_learners"] == 1
    assert "mixed cohort" in capsys.readouterr().out


def test_cohort_of_only_simulated_accounts_is_labelled_simulated(tmp_path, monkeypatch):
    cursor = FakeCursor([(8, 100, 0, "SIM-0001"), (9, 100, 0, "SIM-0002")])
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(question_events, "write_csv", lambda *_: None)

    question_events.collect_learner_roster(cursor, 5, None)

    import json

    manifest = json.loads((tmp_path / "simulation_manifest.json").read_text())
    assert manifest["cohort"] == "simulated"
    assert manifest["real_learners"] == 0


def test_taking_a_quiz_is_not_counted_as_reviewing_it():
    from collector.events import classify_event

    assert classify_event(r"\mod_quiz\event\attempt_viewed", "attempt", "viewed") == "quiz_attempt"
    assert classify_event(r"\mod_quiz\event\attempt_reviewed", "attempt", "reviewed") == "quiz_review"


def test_no_matching_role_exports_no_learners_instead_of_every_participant(monkeypatch):
    monkeypatch.setattr(collector_db, "INCLUDE_ROLES", "student")
    cursor = FakeCursor([(3, "editingteacher"), (4, "manager")])
    keep, role_map = collector_db.resolve_participants(cursor, 5)
    assert keep == set() and set(role_map) == {3, 4}


def _enrolment_db(enrolments):
    """An in-memory database with Moodle's enrolment tables."""
    from collector.config import t

    db = sqlite3.connect(":memory:")
    db.executescript(
        f"""
        CREATE TABLE {t('user')} (id INTEGER, idnumber TEXT, deleted INTEGER, suspended INTEGER);
        CREATE TABLE {t('enrol')} (id INTEGER, courseid INTEGER, status INTEGER);
        CREATE TABLE {t('user_enrolments')} (
            userid INTEGER, enrolid INTEGER, status INTEGER, timestart INTEGER, timeend INTEGER);
        INSERT INTO {t('user')} VALUES (7, '', 0, 0), (8, 'SIM-0001', 0, 0);
        INSERT INTO {t('enrol')} VALUES (1, 5, 0), (2, 5, 0);
        """
    )
    db.executemany(f"INSERT INTO {t('user_enrolments')} VALUES (?, ?, 0, ?, ?)", enrolments)
    return db.cursor()


def test_a_learner_enrolled_by_two_methods_is_one_roster_row(tmp_path, monkeypatch):
    # Learner 7: an expired enrolment that started first, and an open-ended one.
    cursor = _enrolment_db([(7, 1, 100, 200), (7, 2, 150, 0), (8, 1, 100, 500), (8, 2, 300, 900)])
    written = {}
    monkeypatch.setattr(collector_db, "_OUTPUT_DIR", ContextVar("test_dir", default=tmp_path))
    monkeypatch.setattr(
        question_events, "write_csv", lambda name, rows, columns: written.update({name: rows})
    )
    assert question_events.collect_learner_roster(cursor, 5, None) == {7, 8}
    rows = {row["learner_id"]: row for row in written["learner_roster.csv"]}
    assert (rows["7"]["enrol_start_unix"], rows["7"]["enrol_end_unix"]) == (100, 0)
    assert (rows["8"]["enrol_start_unix"], rows["8"]["enrol_end_unix"]) == (100, 900)


def test_each_thread_has_its_own_collection_directory(tmp_path):
    import threading

    seen = {}

    def other():
        with collector_db.writing_to(tmp_path / "other"):
            seen["inside"] = collector_db.output_dir()

    with collector_db.writing_to(tmp_path / "main"):
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        assert collector_db.output_dir() == tmp_path / "main"
    assert seen == {"inside": tmp_path / "other"}
    # Nothing leaks once the run is over.
    assert collector_db._OUTPUT_DIR.get() is None
