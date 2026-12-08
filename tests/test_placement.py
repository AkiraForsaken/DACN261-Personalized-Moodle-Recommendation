"""Unit placement quizzes (layout kc): the per-KC result in the learner model,
``take_placement`` and ``skip_to_check``, and their sentences.

Course of ``test_recommender_roles`` with its two check-ins turned into unit
placement quizzes (role ``placement``): Unit 1 = overview, placement (KC-A,
KC-B), lesson/practice/check per KC; Unit 2 = placement (KC-C), KC-C, review;
section 3 = challenge quizzes.
"""

import pandas as pd

from learner_model.placement import build_placement
from recommender import config, schemas
from recommender.course import build_course_graph
from recommender.generate import recommend
from recommender.inputs import ActivityState, KCState, LearnerState, RecommenderInputs
from recommender.reasons import reason_text
from recommender.rules import forward_candidates, placed_out
from tests.test_recommender_roles import (
    ACTIVITIES, CHALLENGE_A, CHECK_A, CHECK_B, CHECKIN_1, CHECKIN_2, DIMENSIONS, KC_NAMES,
    LESSON_A, LESSON_B, LESSON_C, LINKS, OVERVIEW, PRACTICE_A, PRACTICE_B,
)

PLACEMENT_1, PLACEMENT_2 = CHECKIN_1, CHECKIN_2
CATALOG = pd.DataFrame(
    [
        {
            "course_module_id": module, "section_number": section, "activity_type": kind,
            "activity_name": name.replace("check-in", "placement"), "topic": f"Unit {section}",
            "quiz_role": "placement" if role == "checkin" else role,
            "pass_fraction": pass_fraction, "completion_tracking": 2, "visible": 1,
            "sequence": index, "activity_id": module + 1000,
        }
        for index, (module, section, kind, name, role, pass_fraction) in enumerate(ACTIVITIES, 1)
    ]
)
MAP = pd.DataFrame(LINKS, columns=["kc_id", "course_module_id", "role", "question_count"])


def _course():
    return build_course_graph(CATALOG, MAP, KC_NAMES, DIMENSIONS)


def _inputs(learner):
    return RecommenderInputs(
        course=_course(), learners={learner.learner_id: learner}, low_accuracy=0.6,
        as_of=None, mapping_version="map-1", input_files={},
    )


def _placed(results, time=1000.0):
    """A learner who took Unit 1's placement; ``results`` = {kc: (answered, correct)}."""
    learner = LearnerState("7", "moodle_collector", 1)
    learner.activities[OVERVIEW] = ActivityState("completed", last_viewed=time - 60)
    learner.activities[PLACEMENT_1] = ActivityState("completed", last_attempt=time, attempt_count=1)
    for kc_id, (answered, correct) in results.items():
        level = "proficient" if correct == answered >= 2 else "partial" if correct else "not_shown"
        learner.placement[kc_id] = {
            "answered": answered, "correct": correct, "level": level,
            "placement_module_id": PLACEMENT_1,
        }
        learner.kcs[kc_id] = KCState(attempts=answered, observed_accuracy=correct / answered,
                                     last_attempt=time)
    return learner


def _codes(candidates):
    return [(c.module_id, c.reason_code) for c in candidates]


def test_the_course_graph_knows_each_unit_placement():
    assert _course().placement_of_section == {1: PLACEMENT_1, 2: PLACEMENT_2}


def test_a_new_learner_meets_the_placement_and_nothing_of_the_closed_unit():
    learner = LearnerState("7", "moodle_collector", 1)
    codes = _codes(forward_candidates(learner, _course(), config.MAX_PREPARE))
    assert codes == [(OVERVIEW, schemas.START_COURSE), (PLACEMENT_1, schemas.TAKE_PLACEMENT)]
    assert schemas.REASON_CODES[schemas.TAKE_PLACEMENT] == schemas.BASIS_COURSE_ORDER
    assert "placement quiz" in reason_text(
        forward_candidates(learner, _course(), config.MAX_PREPARE)[1], _course())


def test_a_kc_placed_out_of_skips_lesson_and_practice_and_goes_to_its_check():
    learner = _placed({"KC-A": (2, 2), "KC-B": (2, 1)})
    rows = forward_candidates(learner, _course(), config.MAX_PREPARE)
    modules = [c.module_id for c in rows]
    assert LESSON_A not in modules and PRACTICE_A not in modules
    check = next(c for c in rows if c.module_id == CHECK_A)
    assert check.reason_code == schemas.SKIP_TO_CHECK and check.kc_id == "KC-A"
    assert schemas.REASON_CODES[schemas.SKIP_TO_CHECK] == schemas.BASIS_EVIDENCE
    assert "2 of 2 placement questions on “Topic A”" in reason_text(check, _course())
    # KC-B (1 of 2) keeps the usual path, and its lesson quotes the placement.
    assert modules.index(LESSON_B) < modules.index(PRACTICE_B) < modules.index(CHECK_B)
    lesson_b = next(c for c in rows if c.module_id == LESSON_B)
    assert lesson_b.reason_code == schemas.CONTINUE_COURSE
    assert "1 of 2 questions on “Topic B”" in reason_text(lesson_b, _course())


def test_the_list_stops_at_the_next_unit_placement():
    learner = _placed({"KC-A": (2, 2), "KC-B": (2, 2)})
    modules = [c.module_id for c in forward_candidates(learner, _course(), config.MAX_PREPARE)]
    assert modules[-1] == PLACEMENT_2 and LESSON_C not in modules


def test_after_a_failed_check_the_placement_no_longer_skips_the_lesson():
    learner = _placed({"KC-A": (2, 2)})
    assert placed_out(learner, _course(), "KC-A")
    learner.activities[CHECK_A] = ActivityState(
        "failed", last_attempt=2000.0, attempt_count=1, best_score=0.25, pass_fraction=0.7,
        attempts=((2000.0, False),),
    )
    assert not placed_out(learner, _course(), "KC-A")
    codes = _codes(recommend(learner, _inputs(learner)))
    assert (LESSON_A, schemas.REVISE_BEFORE_RETRY) in codes


def test_placing_out_then_passing_the_check_leads_to_the_harder_quiz():
    learner = _placed({"KC-A": (2, 2)})
    learner.activities[CHECK_A] = ActivityState(
        "passed", last_attempt=2000.0, attempt_count=1, best_score=1.0, pass_fraction=0.7,
        attempts=((2000.0, True),),
    )
    learner.kcs["KC-A"] = KCState(attempts=6, observed_accuracy=1.0, last_attempt=2000.0)
    codes = _codes(recommend(learner, _inputs(learner)))
    assert (CHALLENGE_A, schemas.CHALLENGE_STRONG_KC) in codes


# ------------------------------------------------------------------ learner model
def test_placement_answers_are_grouped_per_kc_with_a_level():
    quiz_1 = PLACEMENT_1 + 1000
    answers = pd.DataFrame(
        [
            # learner, quiz instance, attempt, kc, correct, time
            ("7", quiz_1, 1, "KC-A", 1, 100), ("7", quiz_1, 1, "KC-A", 1, 101),
            ("7", quiz_1, 1, "KC-B", 1, 102), ("7", quiz_1, 1, "KC-B", 0, 103),
            ("8", quiz_1, 2, "KC-A", 0, 104), ("8", quiz_1, 2, "KC-A", 0, 105),
            ("7", CHECK_A + 1000, 3, "KC-A", 0, 200),  # a check quiz: not placement
            ("9", quiz_1, 4, "KC-A", 1, 900),  # after the cutoff
        ],
        columns=["learner_id", "quiz_id", "quiz_attempt_id", "kc_id", "correct", "timestamp"],
    )
    frame = build_placement(answers, CATALOG, as_of_unix=500)
    rows = [
        (r["learner_id"], r["kc_id"], r["answered"], r["correct"], r["placement_level"],
         r["unit_section"], r["placement_module_id"])
        for r in frame.to_dict("records")
    ]
    assert rows == [
        ("7", "KC-A", 2, 2, "proficient", 1, PLACEMENT_1),
        ("7", "KC-B", 2, 1, "partial", 1, PLACEMENT_1),
        ("8", "KC-A", 2, 0, "not_shown", 1, PLACEMENT_1),
    ]


def test_no_placement_quiz_gives_an_empty_table():
    catalog = CATALOG.assign(quiz_role=CATALOG["quiz_role"].replace("placement", "checkin"))
    answers = pd.DataFrame(columns=["learner_id", "quiz_id", "quiz_attempt_id", "kc_id",
                                    "correct", "timestamp"])
    assert build_placement(answers, catalog).empty


def test_an_ungraded_or_unmapped_placement_answer_is_left_out_not_counted_wrong():
    """A missing grade or KC says nothing about placement: 2 of 2 stays proficient."""
    quiz_1 = PLACEMENT_1 + 1000
    answers = pd.DataFrame(
        [
            ("7", quiz_1, 1, "KC-A", 1, 100), ("7", quiz_1, 1, "KC-A", 1, 101),
            ("7", quiz_1, 1, "KC-A", None, 102),  # not graded
            ("7", quiz_1, 1, None, 0, 103),  # question without a KC
            ("7", quiz_1, 1, " ", 0, 104),  # empty KC id
        ],
        columns=["learner_id", "quiz_id", "quiz_attempt_id", "kc_id", "correct", "timestamp"],
    )
    frame = build_placement(answers, CATALOG)
    assert [(r["kc_id"], r["answered"], r["correct"], r["placement_level"])
            for r in frame.to_dict("records")] == [("KC-A", 2, 2, "proficient")]


def test_placement_needs_its_columns():
    answers = pd.DataFrame([("7", PLACEMENT_1 + 1000, "KC-A", 1)],
                           columns=["learner_id", "quiz_id", "kc_id", "correct"])
    import pytest

    with pytest.raises(ValueError, match="quiz_attempt_id"):
        build_placement(answers, CATALOG)
