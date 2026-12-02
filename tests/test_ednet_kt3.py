"""EdNet-KT3 -> offline course workspace (experiments.ednet_kt3), on a tiny synthetic fixture."""

import json
import zipfile

import pandas as pd
import pytest

from experiments.ednet_kt3 import ednet_kt3

DAY_MS = 86_400_000
T0 = 1_550_000_000_000  # ms


def _contents(path):
    path.mkdir()
    pd.DataFrame(
        {
            "question_id": ["q1", "q2", "q3", "q4"],
            "bundle_id": ["b1", "b1", "b2", "b3"],
            "explanation_id": ["e1", "e2", "e3", "e4"],
            "correct_answer": ["a", "b", "c", "d"],
            "part": ["1", "1", "5", "5"],
            "tags": ["10;11", "10", "20", "-1"],
            "deployed_at": ["0"] * 4,
        }
    ).to_csv(path / "questions.csv", index=False)
    pd.DataFrame(
        {
            "lecture_id": ["l1", "l2", "l3"],
            "part": ["1", "5", "5"],
            "tags": ["10", "-1", "99"],
            "video_length": ["1"] * 3,
            "deployed_at": ["0"] * 3,
        }
    ).to_csv(path / "lectures.csv", index=False)


def _user_rows(day_offsets, wrong_first=False):
    """Per day: lecture l1, bundle b1 (q1, q2), bundle b2 (q3), untagged lecture l2."""
    rows = []
    for i, day in enumerate(day_offsets):
        t = T0 + day * DAY_MS
        first = "z" if (wrong_first and i == 0) else "a"
        rows += [
            (t, "enter", "l1", "archive", ""),
            (t + 1000, "quit", "l1", "archive", ""),
            (t + 2000, "enter", "b1", "sprint", ""),
            (t + 3000, "respond", "q1", "sprint", "c"),
            (t + 4000, "respond", "q1", "sprint", first),  # last response counts
            (t + 5000, "respond", "q2", "sprint", "b"),
            (t + 6000, "submit", "b1", "sprint", ""),
            (t + 7000, "enter", "b2", "adaptive_offer", ""),
            (t + 8000, "respond", "q3", "adaptive_offer", "x"),
            (t + 9000, "submit", "b2", "adaptive_offer", ""),
            (t + 10000, "enter", "l2", "archive", ""),
            (t + 11000, "enter", "b3", "sprint", ""),
            (t + 12000, "respond", "q4", "sprint", "d"),  # never submitted
        ]
    return pd.DataFrame(
        rows, columns=["timestamp", "action_type", "item_id", "source", "user_answer"]
    ).assign(platform="mobile")


def _zip(path, users):
    with zipfile.ZipFile(path, "w") as archive:
        for uid, frame in users.items():
            archive.writestr(f"KT3/{uid}.csv", frame.to_csv(index=False))


def test_parse_user_takes_the_last_response_before_submit(tmp_path):
    _contents(tmp_path / "c")
    questions = ednet_kt3.load_questions(tmp_path / "c" / "questions.csv")
    lectures = ednet_kt3.load_lectures(tmp_path / "c" / "lectures.csv")
    assert lectures == {"l1": "tag10", "l3": "tag99"}  # l2 untagged: no KC
    parsed = ednet_kt3.parse_user(_user_rows([0], wrong_first=True), questions, lectures)
    answers = pd.DataFrame(parsed["answers"])
    assert answers["question_id"].tolist() == ["q1", "q2", "q3"]
    assert answers["correct"].tolist() == [0, 1, 0]  # q1: last response "z" is wrong
    assert answers["kc_id"].tolist() == ["tag10", "tag10", "tag20"]  # first tag
    assert answers["source"].tolist() == ["sprint", "sprint", "adaptive_offer"]
    assert parsed["counts"]["responses_without_submit"] == 1
    assert parsed["counts"]["untagged_lecture_views"] == 1
    assert [v["kc_id"] for v in parsed["views"]] == ["tag10"]


def test_convert_writes_an_offline_course_workspace(tmp_path):
    _contents(tmp_path / "c")
    _zip(
        tmp_path / "kt3.zip",
        {
            "u1": _user_rows([0, 3, 8], wrong_first=True),  # 9 answers over 8 days
            "u2": _user_rows([0, 1]),  # 6 answers over 1 day: too short a span
            "u3": _user_rows([0, 2, 4, 9]),
        },
    )
    data = tmp_path / "ws" / "data"
    manifest = ednet_kt3.convert(
        tmp_path / "kt3.zip", tmp_path / "c", data, course_id=2001, n_learners=5,
        min_answers=6, min_span_days=7,
    )
    assert manifest["offline_only"] is True and manifest["synthetic_course_order"] is True
    roster = pd.read_csv(data / "learner_roster.csv", dtype={"learner_id": str})
    assert sorted(roster["learner_id"]) == ["u1", "u3"]
    assert roster["is_simulated"].eq(0).all() and roster["course_id"].eq(2001).all()

    catalog = pd.read_csv(data / "activity_catalog.csv")
    quizzes = catalog[catalog["activity_type"].eq("quiz")]
    # default: practice quizzes without a pass mark (EdNet has no checks)
    assert set(quizzes["quiz_role"]) == {"practice"} and quizzes["pass_fraction"].isna().all()
    assert catalog["section_number"].tolist() == sorted(catalog["section_number"])
    pages = catalog[catalog["activity_type"].eq("page")]
    assert pages["activity_name"].tolist() == ["Lectures: tag10"]  # tag20 has no lecture

    answers = pd.read_csv(data / "question_answer_events.csv", dtype={"learner_id": str})
    assert len(answers) == 3 * 3 + 3 * 4
    attempts = pd.read_csv(data / "quiz_attempts.csv", dtype={"learner_id": str})
    # one attempt per (bundle, KC): b1 -> tag10 (2 answers), b2 -> tag20 (1)
    first = attempts[attempts["learner_id"].eq("u1")].iloc[0]
    assert (first["score"], first["max_score"], first["attempt"]) == (1.0, 2.0, 1)
    assert set(answers["quiz_attempt_id"]) == set(range(1, len(attempts) + 1))

    events = pd.read_csv(data / "learning_events.csv", dtype={"learner_id": str})
    assert set(events["event_category"]) == {"content_view", "quiz_attempt"}
    assert events["course_module_id"].isin(catalog["course_module_id"]).all()
    u1 = events[events["learner_id"].eq("u1")]
    assert u1["session_id"].nunique() == 3  # one session per study day
    assert json.loads((data / "collection_manifest.json").read_text())["source"] == "ednet-kt3"


def test_replay_runs_on_the_converted_workspace(tmp_path):
    from experiments.replay.evaluate import evaluate

    _contents(tmp_path / "c")
    _zip(
        tmp_path / "kt3.zip",
        {f"u{i}": _user_rows([0, 2 + i, 6, 9 + i], wrong_first=bool(i % 2)) for i in range(6)},
    )
    data = tmp_path / "ws" / "data"
    ednet_kt3.convert(
        tmp_path / "kt3.zip", tmp_path / "c", data, course_id=2001, n_learners=6,
        min_answers=6, min_span_days=7,
    )
    evaluate(data, tmp_path / "eval", n_cutoffs=2, horizon_days=7, estimators=("bkt",))
    summary = pd.read_csv(tmp_path / "eval" / "summary.csv")
    assert set(summary["policy"]) >= {"rules", "course_order", "item_cf"}
    assert (tmp_path / "eval" / "policy_differences.csv").is_file()


def test_check_role_is_an_explicit_option(tmp_path):
    _contents(tmp_path / "c")
    _zip(tmp_path / "kt3.zip", {"u1": _user_rows([0, 8])})
    data = tmp_path / "ws" / "data"
    ednet_kt3.convert(
        tmp_path / "kt3.zip", tmp_path / "c", data, course_id=2001, n_learners=1,
        min_answers=6, min_span_days=7, quiz_role="check",
    )
    quizzes = pd.read_csv(data / "activity_catalog.csv").query("activity_type == 'quiz'")
    assert set(quizzes["quiz_role"]) == {"check"} and quizzes["pass_fraction"].eq(0.7).all()


def test_cli_refuses_the_moodle_site():
    from experiments.ednet_kt3.__main__ import main

    with pytest.raises(SystemExit):
        main(["convert", "--site", "local"])
