"""Rules that read the behaviour logs:
coming back after an absence, and an early "stuck" signal (wheel-spinning).

Course of tests/test_recommender.py: Unit 1 = lessons A, B, quiz 1 (KC-A, KC-B);
Unit 2 = lesson C, quiz 2 (KC-C); Unit 3 = lesson D, quiz 3 (KC-D).
"""

from dataclasses import replace

from recommender import config, schemas
from recommender.generate import recommend, reference_time
from recommender.inputs import ActivityState, KCState, RecommenderInputs
from recommender.reasons import reason_text
from recommender.rules import absence_candidate, stuck_quizzes
from tests.test_recommender import LESSON_A, LESSON_B, LESSON_C, QUIZ_1, QUIZ_2, _codes, _course, _learner

DAY = 86_400


def _inputs(learner, as_of=None, others=()):
    learners = {l.learner_id: l for l in (learner, *others)}
    return RecommenderInputs(course=_course(), learners=learners, low_accuracy=0.6,
                             as_of=as_of, mapping_version="m", input_files={})


def _away(days):
    """A learner who answered KC-A then KC-C, the last answer ``days`` before the cutoff."""
    t_last = 100 * DAY
    learner = _learner(
        activities={QUIZ_1: ActivityState("passed", last_attempt=t_last - DAY, attempt_count=1,
                                          attempts=((t_last - DAY, True),), scores=(0.8,))},
        kcs={"KC-A": KCState(attempts=4, observed_accuracy=0.75, last_attempt=t_last - DAY),
             "KC-C": KCState(attempts=2, observed_accuracy=0.5, last_attempt=t_last)},
    )
    return learner, t_last + days * DAY


def test_absence_refreshes_the_last_studied_kc_first():
    learner, now = _away(config.ABSENCE_DAYS + 3)
    refresh = absence_candidate(learner, _course(), now)
    assert refresh.reason_code == schemas.REFRESH_AFTER_ABSENCE
    assert refresh.kc_id == "KC-C" and refresh.module_id == QUIZ_2  # no practice quiz: its check
    assert refresh.evidence["days_away"] == config.ABSENCE_DAYS + 3
    stamp = __import__("pandas").Timestamp(now, unit="s", tz="UTC").isoformat()
    ranked = _codes(recommend(learner, _inputs(learner, as_of=stamp)))
    assert ranked[0] == (QUIZ_2, schemas.REFRESH_AFTER_ABSENCE)
    assert schemas.REASON_CODES[schemas.REFRESH_AFTER_ABSENCE] == schemas.BASIS_EVIDENCE
    text = reason_text(refresh, _course())
    assert f"{config.ABSENCE_DAYS + 3} days ago" in text and "Topic C" in text


def test_no_refresh_after_a_short_break_or_without_answers():
    learner, now = _away(config.ABSENCE_DAYS - 1)
    assert absence_candidate(learner, _course(), now) is None
    assert absence_candidate(_learner(), _course(), 10 * DAY) is None
    assert absence_candidate(learner, _course(), None) is None


def test_reference_time_is_the_cutoff_else_the_latest_activity_in_the_data():
    learner, _ = _away(0)
    other = _learner("8", kcs={"KC-B": KCState(attempts=1, observed_accuracy=1.0,
                                               last_attempt=130 * DAY)})
    assert reference_time(_inputs(learner, as_of="1970-01-11T00:00:00+00:00")) == 10 * DAY
    # No cutoff: "now" is the freshest activity of any learner, so learner 7
    # (last seen on day 100) has been away 30 days.
    inputs = _inputs(learner, others=(other,))
    assert reference_time(inputs) == 130 * DAY
    assert _codes(recommend(learner, inputs))[0][1] == schemas.REFRESH_AFTER_ABSENCE


def _failed_twice(scores, reread=True):
    t1, t2 = 10 * DAY, 11 * DAY
    lesson = ActivityState("completed", last_viewed=t1 + 100, view_times=(t1 + 100,) if reread else ())
    return _learner(
        activities={
            QUIZ_1: ActivityState("failed", last_attempt=t2, attempt_count=2, best_score=max(scores),
                                  pass_fraction=0.7, attempts=((t1, False), (t2, False)),
                                  scores=tuple(scores)),
            LESSON_A: lesson,
        },
        kcs={"KC-A": KCState(attempts=8, observed_accuracy=0.4, last_attempt=t2, concern="evidence_based_concern"),
             "KC-B": KCState(attempts=8, observed_accuracy=0.5, last_attempt=t2, concern="evidence_based_concern")},
    )


def test_two_failures_without_gain_after_rereading_count_as_stuck_early():
    assert config.STUCK_NO_GAIN_FAILS < config.MAX_FAILED_CHECK_ATTEMPTS
    assert stuck_quizzes(_failed_twice([0.5, 0.5]), _course()) == {QUIZ_1: 2}
    assert stuck_quizzes(_failed_twice([0.5, 0.4]), _course()) == {QUIZ_1: 2}


def test_no_early_stuck_when_the_score_rose_or_nothing_was_reread():
    assert stuck_quizzes(_failed_twice([0.4, 0.6]), _course()) == {}
    assert stuck_quizzes(_failed_twice([0.5, 0.5], reread=False), _course()) == {}


def test_early_stuck_withdraws_the_retry_and_moves_on():
    learner = _failed_twice([0.5, 0.5])
    codes = _codes(recommend(learner, _inputs(learner)))
    assert (QUIZ_1, schemas.RETRY_QUIZ) not in codes
    assert any(code == schemas.CONTINUE_COURSE for _, code in codes)


def test_rules_without_context_is_the_old_behaviour():
    learner, now = _away(config.ABSENCE_DAYS + 3)
    stamp = __import__("pandas").Timestamp(now, unit="s", tz="UTC").isoformat()
    inputs = _inputs(learner, as_of=stamp)
    with_context = _codes(recommend(learner, inputs))
    without = _codes(recommend(learner, inputs, policy="rules_without_context"))
    assert with_context[0][1] == schemas.REFRESH_AFTER_ABSENCE
    assert all(code != schemas.REFRESH_AFTER_ABSENCE for _, code in without)
    stuck = _failed_twice([0.5, 0.5])
    assert (QUIZ_1, schemas.RETRY_QUIZ) in _codes(recommend(stuck, _inputs(stuck), policy="rules_without_context"))
    # The switch is reset afterwards.
    assert _codes(recommend(learner, inputs))[0][1] == schemas.REFRESH_AFTER_ABSENCE


def test_a_real_learner_active_today_does_not_make_simulated_learners_look_away():
    """The reference time is per population: a backdated simulated cohort keeps
    its own "now"."""
    learner, _ = _away(0)
    learner.population = "simulated"
    real = _learner("8", kcs={"KC-B": KCState(attempts=1, observed_accuracy=1.0,
                                              last_attempt=400 * DAY)})
    real.population = "moodle_collector"
    inputs = _inputs(learner, others=(real,))
    assert reference_time(inputs, "simulated") == 100 * DAY
    assert reference_time(inputs, "moodle_collector") == 400 * DAY
    assert schemas.REFRESH_AFTER_ABSENCE not in [code for _, code in _codes(recommend(learner, inputs))]


def test_a_real_learner_alone_is_measured_against_the_build_time_not_their_own_last_answer():
    """A per-learner refresh (or a class back from a break): the only real
    learner in the export must not be their own "now"."""
    import pandas as pd
    learner, now = _away(config.ABSENCE_DAYS + 3)
    inputs = replace(_inputs(learner), generated_at=pd.Timestamp(now, unit="s", tz="UTC").isoformat())
    assert reference_time(inputs, "moodle_collector") == now
    assert _codes(recommend(learner, inputs))[0][1] == schemas.REFRESH_AFTER_ABSENCE
    # Simulated learners keep their cohort's own "now" (a backdated cohort).
    simulated = replace(learner, population="simulated")
    cohort = replace(_inputs(simulated), generated_at=inputs.generated_at)
    assert reference_time(cohort, "simulated") == simulated.last_active


def test_a_refreshed_simulated_learner_keeps_the_full_runs_cohort_clock():
    """A per-learner refresh of a persona who has been away: the full run
    measured the simulated cohort against its latest activity; the refresh,
    which holds this learner only, must do the same."""
    learner, now = _away(config.ABSENCE_DAYS + 3)
    simulated = replace(learner, population="simulated")
    alone = _inputs(simulated)
    assert reference_time(alone, "simulated") == simulated.last_active  # no clock: own "now"
    refresh = replace(_inputs(simulated), cohort_clock={"simulated": now})
    assert reference_time(refresh, "simulated") == now
    assert _codes(recommend(simulated, refresh))[0][1] == schemas.REFRESH_AFTER_ABSENCE
    # The clock is a floor: newer activity in the refresh still counts.
    later = replace(_inputs(simulated), cohort_clock={"simulated": simulated.last_active - DAY})
    assert reference_time(later, "simulated") == simulated.last_active
    # A replay cutoff wins over any clock.
    stamp = __import__("pandas").Timestamp(simulated.last_active, unit="s", tz="UTC").isoformat()
    replay = replace(_inputs(simulated, as_of=stamp), cohort_clock={"simulated": now})
    assert reference_time(replay, "simulated") == simulated.last_active


def test_absence_skips_a_kc_whose_quiz_was_just_failed():
    learner, now = _away(config.ABSENCE_DAYS + 3)
    # KC-C (the latest) belongs to quiz 2, failed: remediation handles it, so
    # the refresh goes to the previous KC instead of repeating the failed quiz.
    learner.activities[QUIZ_2] = ActivityState(
        "failed", last_attempt=100 * DAY, attempt_count=1, attempts=((100 * DAY, False),),
        best_score=0.2, pass_fraction=0.7, scores=(0.2,),
    )
    refresh = absence_candidate(learner, _course(), now)
    assert refresh is not None and refresh.kc_id == "KC-A" and refresh.module_id == QUIZ_1


def test_absence_breaks_a_tie_by_the_least_accurate_kc():
    learner, now = _away(config.ABSENCE_DAYS + 3)
    same = learner.kcs["KC-C"].last_attempt
    learner.kcs["KC-A"] = KCState(attempts=4, observed_accuracy=0.25, last_attempt=same)
    learner.kcs["KC-C"] = KCState(attempts=4, observed_accuracy=0.75, last_attempt=same)
    assert absence_candidate(learner, _course(), now).kc_id == "KC-A"
