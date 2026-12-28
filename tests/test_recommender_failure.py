"""What happens when a learner fails a quiz: contingency branches and escalation.

Course of tests/test_recommender.py: Unit 1 = lessons A, B, quiz 1 (KC-A, KC-B);
Unit 2 = lesson C, quiz 2 (KC-C); Unit 3 = lesson D, quiz 3 (KC-D). Here KC-A,
KC-C and KC-D are grammar, KC-B is reading, so KC-A is the assumed prerequisite
of KC-C, and KC-C (then KC-A) of KC-D.
"""

import pandas as pd
import pytest

from recommender import config, schemas
from recommender.generate import recommend, recommend_all
from recommender.inputs import ActivityState, KCState, RecommenderInputs, _attach_history
from recommender.ranking import effective_queue, window
from recommender.rules import contingency_candidates
from tests.test_recommender import (
    LESSON_A,
    LESSON_B,
    LESSON_C,
    LESSON_D,
    OVERVIEW,
    QUIZ_1,
    QUIZ_2,
    QUIZ_3,
    _codes,
    _course,
    _learner,
)

DIMENSIONS = {"KC-A": "grammar", "KC-B": "reading", "KC-C": "grammar", "KC-D": "grammar"}


def _graph():
    course = _course()
    course.kc_dimension = dict(DIMENSIONS)
    return course


def _inputs(*learners):
    return RecommenderInputs(
        course=_graph(),
        learners={learner.learner_id: learner for learner in learners},
        low_accuracy=0.6,
        as_of=None,
        mapping_version="map-1",
        input_files={},
    )


def _branch(candidates, quiz):
    return [(c.module_id, c.reason_code) for c in candidates if c.trigger_module_id == quiz]


# ------------------------------------------------------------- the course graph
def test_prerequisites_are_same_dimension_earlier_units_nearest_first():
    course = _graph()
    assert course.prerequisite_kcs("KC-D") == ["KC-C", "KC-A"]
    assert course.prerequisite_kcs("KC-C") == ["KC-A"]
    assert course.prerequisite_kcs("KC-A") == []  # nothing earlier
    assert course.prerequisite_kcs("KC-B") == []  # no other reading KC


# --------------------------------------------------------- contingency branches
def test_every_quiz_not_yet_passed_gets_a_revise_then_retry_branch():
    learner = _learner()
    rows = contingency_candidates(learner, _graph(), 0.6)

    assert _branch(rows, QUIZ_1) == [
        (LESSON_A, schemas.REVISE_BEFORE_RETRY),
        (LESSON_B, schemas.REVISE_BEFORE_RETRY),
        (QUIZ_1, schemas.RETRY_QUIZ),
    ]
    assert _branch(rows, QUIZ_2) == [(LESSON_C, schemas.REVISE_BEFORE_RETRY), (QUIZ_2, schemas.RETRY_QUIZ)]
    assert all(c.evidence["contingent"] for c in rows)


def test_a_passed_quiz_has_no_branch_and_lessons_are_ordered_weakest_first():
    learner = _learner(
        activities={QUIZ_2: ActivityState("passed", last_attempt=10, attempt_count=1)},
        kcs={
            # KC-A answered well; KC-B unanswered, predicted weak.
            "KC-A": KCState(4, 0.75, 0.7, 10, "no_current_concern"),
            "KC-B": KCState(0, None, 0.4, None, "prediction_based_concern"),
        },
    )
    rows = contingency_candidates(learner, _graph(), 0.6)

    assert _branch(rows, QUIZ_1)[:2] == [
        (LESSON_B, schemas.REVISE_BEFORE_RETRY),
        (LESSON_A, schemas.REVISE_BEFORE_RETRY),
    ]
    assert _branch(rows, QUIZ_2) == []


def test_the_branch_of_a_failed_quiz_adds_earlier_unit_lessons():
    learner = _learner(
        activities={
            QUIZ_2: ActivityState("failed", last_attempt=300, attempt_count=1, best_score=0.4,
                                  pass_fraction=0.7),
        },
        kcs={"KC-C": KCState(4, 0.25, 0.4, 300, "evidence_based_concern")},
    )
    rows = contingency_candidates(learner, _graph(), 0.6)

    assert _branch(rows, QUIZ_2) == [
        (LESSON_C, schemas.REVISE_BEFORE_RETRY),
        (LESSON_A, schemas.REVISIT_PREREQUISITE),  # KC-A: grammar, Unit 1, not assessed
        (QUIZ_2, schemas.RETRY_QUIZ),
    ]
    assert all(c.evidence.get("failed_again") for c in rows if c.trigger_module_id == QUIZ_2)


def test_each_kc_of_a_branch_keeps_its_lesson_next_to_its_practice():
    course = _graph()
    # A quiz on three KCs, each with a practice quiz (module ids outside the course).
    course.kcs_of_quiz[QUIZ_1] = ["KC-A", "KC-B", "KC-C"]
    course.practice_of_kc = {"KC-A": 901, "KC-B": 902, "KC-C": 903}

    assert _branch(contingency_candidates(_learner(), course, 0.6), QUIZ_1) == [
        (LESSON_A, schemas.REVISE_BEFORE_RETRY),
        (901, schemas.PRACTICE_BEFORE_RETRY),
        (LESSON_B, schemas.REVISE_BEFORE_RETRY),
        (902, schemas.PRACTICE_BEFORE_RETRY),
        (LESSON_C, schemas.REVISE_BEFORE_RETRY),
        (903, schemas.PRACTICE_BEFORE_RETRY),
        (QUIZ_1, schemas.RETRY_QUIZ),
    ]


def test_queue_rows_come_first_and_branches_after_with_their_trigger():
    learner = _learner()
    frame = recommend_all(_inputs(learner), full_queue=True)

    branch = frame["trigger_cmid"].notna()
    assert frame.loc[branch, "rank"].min() > frame.loc[~branch, "rank"].max()
    assert frame.loc[branch, "group"].eq(schemas.GROUP_CONTINGENCY).all()
    first = frame[branch].iloc[0]
    assert first["reason_text"].startswith("You did not pass “Unit 1 practice”.")
    # The top-N (what the learner sees before failing anything) is unchanged.
    top = recommend_all(_inputs(learner))
    assert frame.loc[frame["rank"].le(config.TOP_N), "course_module_id"].tolist() == top[
        "course_module_id"
    ].tolist()


def test_a_branch_before_the_queue_is_refused():
    frame = recommend_all(_inputs(_learner()), full_queue=True)
    broken = frame.copy()
    branch = broken["trigger_cmid"].notna()
    broken.loc[branch, "rank"] = range(1, int(branch.sum()) + 1)
    broken.loc[~branch, "rank"] = range(int(branch.sum()) + 1, len(broken) + 1)
    with pytest.raises(ValueError, match="after the queue"):
        schemas.validate_recommendations(broken)


# ------------------------------------------------- the window after a failure
def _before_quiz_1():
    """Overview and both Unit 1 lessons read; quiz 1 is next."""
    return _learner(
        activities={
            OVERVIEW: ActivityState("completed", last_viewed=10),
            LESSON_A: ActivityState("completed", last_viewed=20),
            LESSON_B: ActivityState("completed", last_viewed=30),
        }
    )


def test_failing_the_quiz_turns_the_list_back_to_its_lessons():
    learner = _before_quiz_1()
    queue = recommend(learner, _inputs(learner), full_queue=True)

    before = window(queue, set(), config.TOP_N, config.MAX_REMEDIATION)
    assert before[0].module_id == QUIZ_1

    # Failed: the branch replaces the quiz's plain row and comes first.
    after = window(queue, set(), config.TOP_N, config.MAX_REMEDIATION, active_triggers={QUIZ_1})
    assert _codes(after)[:3] == [
        (LESSON_A, schemas.REVISE_BEFORE_RETRY),
        (LESSON_B, schemas.REVISE_BEFORE_RETRY),
        (QUIZ_1, schemas.RETRY_QUIZ),
    ]
    assert any(c.module_id == LESSON_C for c in after)  # a way forward stays
    # Lessons reread after the fail: the retry is first.
    reread = window(queue, {LESSON_A, LESSON_B}, config.TOP_N, config.MAX_REMEDIATION,
                    active_triggers={QUIZ_1})
    assert _codes(reread)[0] == (QUIZ_1, schemas.RETRY_QUIZ)


def test_branches_of_quizzes_not_failed_stay_hidden():
    learner = _before_quiz_1()
    queue = recommend(learner, _inputs(learner), full_queue=True)
    plain = [c for c in queue if c.trigger_module_id is None]
    assert [c.module_id for c in effective_queue(queue)] == [c.module_id for c in plain]


# ----------------------------------------------------------- escalation (refresh)
def _failed_quiz_2_twice(lesson_c_views):
    return _learner(
        activities={
            LESSON_C: ActivityState("completed", last_viewed=max(lesson_c_views),
                                    view_times=tuple(lesson_c_views)),
            QUIZ_2: ActivityState(
                "failed", last_attempt=300, attempt_count=2, best_score=0.5, pass_fraction=0.7,
                attempts=((100.0, False), (300.0, False)),
            ),
        },
        kcs={"KC-C": KCState(8, 0.375, 0.4, 300, "evidence_based_concern")},
    )


def test_failing_again_after_rereading_goes_back_to_an_earlier_unit():
    learner = _failed_quiz_2_twice([50, 200])  # reread between the two attempts

    chosen = recommend(learner, _inputs(learner))

    assert _codes(chosen)[:2] == [
        (LESSON_C, schemas.REVISE_BEFORE_RETRY),
        (LESSON_A, schemas.REVISIT_PREREQUISITE),
    ]
    prerequisite = chosen[1]
    assert prerequisite.evidence["for_kc_id"] == "KC-C"
    assert prerequisite.evidence["prerequisite_basis"] == "not_assessed"
    assert prerequisite.evidence["relation"] == config.PREREQUISITE_RELATION


def test_failing_again_without_rereading_keeps_the_plain_loop():
    learner = _failed_quiz_2_twice([50])  # read only before the first attempt

    codes = _codes(recommend(learner, _inputs(learner)))

    assert (LESSON_C, schemas.REVISE_BEFORE_RETRY) in codes
    assert schemas.REVISIT_PREREQUISITE not in {code for _, code in codes}


def test_a_strong_earlier_kc_is_not_a_prerequisite_to_revisit():
    learner = _failed_quiz_2_twice([50, 200])
    learner.kcs["KC-A"] = KCState(4, 1.0, 0.9, 10, "no_current_concern")

    codes = _codes(recommend(learner, _inputs(learner)))

    assert schemas.REVISIT_PREREQUISITE not in {code for _, code in codes}


def test_rereading_after_the_second_fail_puts_prerequisites_before_the_retry():
    learner = _failed_quiz_2_twice([50, 200, 400])  # reread again after attempt 2
    learner.kcs["KC-A"] = KCState(4, 0.25, 0.3, 10, "evidence_based_concern")

    codes = _codes(recommend(learner, _inputs(learner)))

    assert codes.index((LESSON_A, schemas.REVISIT_PREREQUISITE)) < codes.index(
        (QUIZ_2, schemas.RETRY_QUIZ)
    )


# --------------------------------------------------------------- history inputs
def test_view_history_respects_the_build_cutoff(tmp_path):
    learner = _learner(activities={LESSON_C: ActivityState("completed", last_viewed=100)})
    pd.DataFrame(
        {
            "learner_id": ["7", "7", "7"],
            "course_module_id": [LESSON_C, LESSON_C, LESSON_C],
            "event_category": ["content_view", "content_view", "quiz_attempt"],
            "timestamp_unix": [100, 5_000_000_000, 150],
        }
    ).to_csv(tmp_path / "learning_events.csv", index=False)
    attempts = pd.DataFrame(
        {
            "learner_id": ["7"], "course_module_id": [LESSON_C],
            "finished_at": ["1970-01-01T00:02:00+00:00"], "passed": [0],
        }
    )

    _attach_history({"7": learner}, attempts, tmp_path, "2000-01-01T00:00:00+00:00")

    state = learner.activities[LESSON_C]
    assert state.view_times == (100.0,)  # the later view is after the cutoff
    assert state.attempts == ((120.0, False),)


# ------------------------------------- one KC per activity (course ENG-MICRO-KC)
def test_single_kc_check_quizzes_send_a_failure_straight_to_that_kcs_lesson():
    """Mixed quiz 1 split into one check per KC, links as the collector writes them
    from module competencies: failing KC-A's check concerns KC-A only."""
    from recommender.course import build_course_graph
    from recommender.rules import remediation_candidates
    from tests.test_recommender import KC_NAMES, _catalog

    check_a, check_b = QUIZ_1, 99
    catalog = _catalog()
    extra = catalog[catalog["course_module_id"].eq(QUIZ_1)].assign(
        course_module_id=check_b, activity_name="Check: Topic B",
        sequence=catalog["sequence"].max() + 1,
    )
    links = pd.DataFrame(
        [
            ("KC-A", LESSON_A, "learn", None, "course_module_competency"),
            ("KC-B", LESSON_B, "learn", None, "course_module_competency"),
            ("KC-A", check_a, "practice", 4, "quiz_question_usage"),
            ("KC-B", check_b, "practice", 5, "quiz_question_usage"),
        ],
        columns=["kc_id", "course_module_id", "role", "question_count", "mapping_source"],
    )
    course = build_course_graph(pd.concat([catalog, extra], ignore_index=True), links, KC_NAMES)
    assert course.kcs_of_quiz[check_a] == ["KC-A"] and course.kcs_of_quiz[check_b] == ["KC-B"]

    learner = _learner(
        activities={
            check_a: ActivityState("failed", last_attempt=300, attempt_count=1, best_score=0.5,
                                   pass_fraction=0.7),
            LESSON_B: ActivityState("completed", last_viewed=400, view_times=(400,)),
        },
        kcs={
            "KC-A": KCState(4, 0.5, 0.5, 300, "evidence_based_concern"),
            "KC-B": KCState(5, 0.4, 0.5, 350, "evidence_based_concern"),
        },
    )
    codes = [(c.module_id, c.reason_code, c.kc_id) for c in remediation_candidates(learner, course, 0.6)]

    assert (LESSON_A, schemas.REVISE_BEFORE_RETRY, "KC-A") in codes
    # KC-B's lesson was read after its last answer: practise in KC-B's own check,
    # not in a quiz that also tests KC-A.
    assert (check_b, schemas.PRACTICE_WEAK_KC, "KC-B") in codes
    assert all(kc != "KC-B" for module, _, kc in codes if module == check_a)


# -------------------------------------------- opt-in contingency compaction
def _branch_triggers(candidates):
    seen, ordered = set(), []
    for c in candidates:
        if c.trigger_module_id is not None and c.trigger_module_id not in seen:
            seen.add(c.trigger_module_id)
            ordered.append(c.trigger_module_id)
    return ordered


def test_max_contingency_quizzes_none_matches_legacy_and_zero_writes_none():
    learner = _learner()
    inputs = _inputs(learner)
    full_legacy = recommend(learner, inputs, full_queue=True)
    full_none = recommend(learner, inputs, full_queue=True, max_contingency_quizzes=None)
    assert _branch_triggers(full_none) == _branch_triggers(full_legacy) == [QUIZ_1, QUIZ_2, QUIZ_3]

    zero = recommend(learner, inputs, full_queue=True, max_contingency_quizzes=0)
    assert _branch_triggers(zero) == []
    assert [c.module_id for c in zero] == [c.module_id for c in full_legacy if c.trigger_module_id is None]


def test_max_contingency_quizzes_prioritizes_queue_order_then_course_order():
    # Learner worked on Unit 3 most recently, so main queue wraps:
    # Unit 3 (QUIZ_3) first, then Unit 1 (QUIZ_1), then Unit 2 (QUIZ_2).
    learner = _learner(
        activities={LESSON_D: ActivityState("completed", last_viewed=500)}
    )
    inputs = _inputs(learner)

    one = recommend(learner, inputs, full_queue=True, max_contingency_quizzes=1)
    two = recommend(learner, inputs, full_queue=True, max_contingency_quizzes=2)
    five = recommend(learner, inputs, full_queue=True, max_contingency_quizzes=5)

    assert _branch_triggers(one) == [QUIZ_3]
    assert _branch_triggers(two) == [QUIZ_3, QUIZ_1]
    assert _branch_triggers(five) == [QUIZ_3, QUIZ_1, QUIZ_2]

    frame = recommend_all(inputs, full_queue=True, max_contingency_quizzes=1)
    assert frame.loc[frame["trigger_cmid"].notna(), "trigger_cmid"].unique().tolist() == [QUIZ_3]


def test_max_contingency_quizzes_rejects_negative_values():
    learner = _learner()
    with pytest.raises(ValueError, match="non-negative"):
        contingency_candidates(learner, _graph(), 0.6, max_quizzes=-1)
    with pytest.raises(ValueError, match="non-negative"):
        recommend(learner, _inputs(learner), full_queue=True, max_contingency_quizzes=-2)
