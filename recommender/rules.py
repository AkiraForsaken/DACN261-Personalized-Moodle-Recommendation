"""Candidate generation: one small rule per reason code.

Each rule looks at one learner's state and the course and proposes
``Candidate`` activities. Nothing here ranks or truncates; ``ranking.py`` turns
the two candidate lists into the final top-N.

Remediation (rests on the learner's own graded answers)

    revise_before_retry  a quiz is currently failed, and the lesson of one of
                         its weak KCs has not been read since the last attempt
    practice_before_retry a check quiz is currently failed and its weak KC has a
                         practice quiz not attempted since the failed attempt:
                         right after the KC's lesson (layout kc)
    retry_quiz           a quiz is currently failed: queued right after its
                         revise/prerequisite lessons and practice (shown once
                         they are done)
    revisit_prerequisite the quiz was failed again although the learner read
                         a weak KC's lesson between the two attempts: go back
                         to KCs of the same dimension in earlier units that
                         are weak or not assessed (a course-design assumption,
                         config.PREREQUISITE_RELATION)
    review_weak_kc       an evidence-based concern on a KC outside a failed
                         quiz; its lesson has not been read since the last answer
    practice_weak_kc     the same, lesson already read: practise in the KC's
                         practice quiz (else its check quiz)

    Retry cap: quizzes allow unlimited attempts. After
    config.MAX_FAILED_CHECK_ATTEMPTS failed attempts of one check quiz in a
    row, the quiz is "stuck": no revise/retry for it, its earlier-unit
    prerequisite lessons are offered once (revisit_prerequisite with
    ``retry_cap_reached``), its weak KCs go to low-stakes practice, and the
    first forward item says the learner may move on (``stuck_quiz_module_id``,
    shown to the teacher). Passing another check quiz afterwards releases it
    for one more retry.

Placement (layout kc: one placement quiz per unit)

    take_placement       the unit's placement quiz, not yet attempted: in course
                         order it comes before the unit's lessons, and nothing
                         of the unit (or after it) is offered until it is taken,
                         because Moodle keeps the unit closed until then
    skip_to_check        a KC with every placement answer right (level
                         "proficient"): its lesson and practice quiz leave
                         course order and its check quiz is offered directly;
                         after a pass, challenge_strong_kc can offer the
                         harder quiz

Forward (the learner's way through the course)

    prepare_predicted_difficulty  the model predicts trouble with a KC of the
                                  quiz the learner is about to take, and its
                                  lesson has not been read
    continue_course               next activity in course order from the
                                  learner's current unit
    start_course                  the learner has done nothing yet
    challenge_strong_kc           a KC with enough answers at high KT estimated
                                  understanding (predicted correctness, falling
                                  back to observed accuracy) whose check is
                                  passed and still fresh (no other topic touched
                                  since): its challenge quiz (harder pool
                                  questions), placed right after the first
                                  onward activity, at most config.MAX_CHALLENGE

    Quiz roles (layout kc): only check quizzes are "the upcoming quiz"; a
    KC's practice quiz drops out of course order once its check is passed; a
    unit's check-in once any check of that unit was attempted; challenge
    quizzes appear only through challenge_strong_kc. A course without roles
    has only check quizzes.

Contingency (precomputed, shown by Moodle only after a failed attempt)

    For every check quiz not yet passed, the branch "if this quiz is failed": its KC
    lessons, weakest first, then the quiz again. For a quiz that is already
    failed, the branch for failing it again: the weakest KC's lesson, the
    earlier-unit prerequisites, the other weak lessons, the retry. Moodle
    activates a branch the moment the quiz is failed, so the list reacts
    before the engine has refreshed the learner (or while it is down). A
    failure that would reach the retry cap has no retry row; a stuck quiz has
    no branch.

Predictions are deliberately confined to the upcoming quiz. A deep model can
flag most of the course for one learner; sending a Unit 1 learner to Unit 7
lessons on that basis would be neither explainable nor useful.
"""

from dataclasses import dataclass, field

from . import config, schemas
from .course import QUIZ_CHALLENGE, QUIZ_CHECKIN, QUIZ_PLACEMENT

EVIDENCE_CONCERN = "evidence_based_concern"
PREDICTION_CONCERN = "prediction_based_concern"
STATUS_FAILED = "failed"
# Priority suffix that places a failed quiz's retry after its own lessons.
_AFTER_LESSONS = 1_000
# Suffix that places a weak KC's practice right after its lesson and before
# any earlier-unit lesson (those take suffixes 1, 2, ...).
_AFTER_LESSON = 0.5


@dataclass
class Candidate:
    module_id: int
    reason_code: str
    kc_id: str | None = None
    # Smaller sorts first among remediation candidates.
    priority: tuple = ()
    evidence: dict = field(default_factory=dict)
    # Contingency rows only: the quiz whose failure activates this row.
    trigger_module_id: int | None = None


def _round(value):
    return None if value is None else round(float(value), 4)


def _kc_evidence(kc_id, state):
    return {
        "kc_id": kc_id,
        "attempts": state.attempts,
        "correct": state.correct,
        "observed_accuracy": _round(state.observed_accuracy),
        "predicted_correctness": _round(state.predicted_correctness),
    }


def _read_since(learner, lesson_module, since):
    """Was the lesson viewed after ``since`` (Unix seconds)?"""
    lesson = learner.activity(lesson_module)
    if lesson is None or lesson.last_viewed is None:
        return False
    return since is None or lesson.last_viewed > since


def _practised_since(learner, practice_module, since):
    state = learner.activities.get(practice_module)
    return (
        state is not None
        and state.last_attempt is not None
        and since is not None
        and state.last_attempt > since
    )


def _practice_before_retry(learner, course, quiz_module, weak, since):
    """The practice quizzes of a failed check's weak KCs not attempted since
    ``since``, weakest first: ``[(kc_id, practice module)]``."""
    picks = []
    for kc_id, _state in weak:
        practice = course.practice_of_kc.get(kc_id)
        if practice is None or practice == quiz_module:
            continue
        if since is not None and _practised_since(learner, practice, since):
            continue
        picks.append((kc_id, practice))
    return picks


def _sequence(course, module_id):
    activity = course.by_module.get(module_id)
    return activity.sequence if activity else 10**9


def _weak_kcs_of_failed_quiz(learner, course, quiz_module, low_accuracy):
    """KCs of the quiz answered below the threshold; else its single weakest KC."""
    answered = [
        (kc_id, learner.kcs[kc_id])
        for kc_id in course.kcs_of_quiz.get(quiz_module, [])
        if kc_id in learner.kcs
        and learner.kcs[kc_id].attempts > 0
        and learner.kcs[kc_id].observed_accuracy is not None
    ]
    weak = [item for item in answered if item[1].observed_accuracy < low_accuracy]
    if not weak and answered:
        weak = [min(answered, key=lambda item: item[1].observed_accuracy)]
    return sorted(weak, key=lambda item: (item[1].observed_accuracy, item[0]))


def _failed_after_revising(learner, course, quiz_module, weak):
    """Latest attempt failed although a weak KC's lesson was read since the one before.

    Needs the attempt history (``learner_quiz_attempts.csv``) and every view
    time; without them it is False and the ordinary revise/retry loop applies.
    """
    attempts = learner.activities[quiz_module].attempts
    if len(attempts) < 2 or attempts[-1][1]:
        return False
    previous, latest = attempts[-2][0], attempts[-1][0]
    for kc_id, _ in weak:
        lesson = learner.activity(course.lesson_of_kc.get(kc_id))
        if lesson is not None and lesson.viewed_between(previous, latest):
            return True
    return False


def failed_streak(learner, quiz_module):
    """Failed attempts of the quiz in a row, counted from the latest one.

    Needs the attempt history; without it the count is 0 (no cap applies).
    """
    state = learner.activity(quiz_module)
    streak = 0
    for _, passed in reversed(state.attempts if state else ()):
        if passed:
            break
        streak += 1
    return streak


def _released(learner, course, quiz_module):
    """Has the learner passed another check quiz since this quiz's last failure?"""
    state = learner.activity(quiz_module)
    if state is None or not state.attempts:
        return False
    last_failure = state.attempts[-1][0]
    return any(
        passed and finished > last_failure
        for module_id, other in learner.activities.items()
        if module_id != quiz_module and course.is_check_quiz(module_id)
        for finished, passed in other.attempts
    )


import contextvars

# The two rules on behaviour logs added in recommender 1.4.0 (absence, early
# stuck). The replay switches them off for the "rules_without_context" policy,
# which is recommender 1.3.0, to show what they change.
CONTEXT_RULES = contextvars.ContextVar("context_rules", default=True)


def spinning_without_gain(learner, course, quiz_module, streak):
    """Wheel-spinning seen early: the check failed ``STUCK_NO_GAIN_FAILS`` times in
    a row, a lesson of its KCs was reread between the last two attempts, and
    the score did not go up. Retrying the same way is then unlikely to help,
    so the learner is treated as stuck before the 3-failure cap.
    """
    if streak < config.STUCK_NO_GAIN_FAILS or not CONTEXT_RULES.get():
        return False
    state = learner.activity(quiz_module)
    # ``scores`` is aligned with ``attempts``: compare the last two attempts
    # themselves, and do not judge "no gain" when either score is unknown.
    if state is None or len(state.scores) < 2 or len(state.attempts) < 2:
        return False
    previous_score, latest_score = state.scores[-2], state.scores[-1]
    if previous_score is None or latest_score is None or latest_score > previous_score:
        return False
    previous, latest = state.attempts[-2][0], state.attempts[-1][0]
    return any(
        learner.activity(course.lesson_of_kc.get(kc_id)) is not None
        and learner.activity(course.lesson_of_kc.get(kc_id)).viewed_between(previous, latest)
        for kc_id in course.kcs_of_quiz.get(quiz_module, [])
    )


def stuck_quizzes(learner, course):
    """``{quiz_module: failed_in_a_row}`` of check quizzes the learner is stuck on.

    Stuck = at the retry cap (``MAX_FAILED_CHECK_ATTEMPTS`` failures in a row),
    or earlier when ``spinning_without_gain``; released by passing another
    check quiz since.
    """
    stuck = {}
    for module_id, state in learner.activities.items():
        if state.status != STATUS_FAILED or not course.is_check_quiz(module_id):
            continue
        streak = failed_streak(learner, module_id)
        if _released(learner, course, module_id):
            continue
        if streak >= config.MAX_FAILED_CHECK_ATTEMPTS or spinning_without_gain(
            learner, course, module_id, streak
        ):
            stuck[module_id] = streak
    return stuck


def absence_candidate(learner, course, now):
    """``refresh_after_absence``: back after ``ABSENCE_DAYS`` or more away.

    One short practice of the KC the learner answered most recently, before
    anything new: BKT keeps a KC's state unchanged however long the learner
    was away, while people forget. The practice quiz where the course has
    one, else the KC's check quiz. None if the rule does not apply.
    """
    last = learner.last_active
    if now is None or last is None or not CONTEXT_RULES.get():
        return None
    days = (float(now) - float(last)) / 86_400
    if days < config.ABSENCE_DAYS:
        return None
    stuck = stuck_quizzes(learner, course)
    answered = []
    for kc_id, state in learner.kcs.items():
        if not state.attempts or state.last_attempt is None:
            continue
        quiz = course.practice_of_kc.get(kc_id) or course.quiz_of_kc.get(kc_id)
        # Not a quiz the learner is stuck on or has just failed (remediation
        # handles those), and not a KC the learner placed out of.
        if quiz is None or quiz in stuck or placed_out(learner, course, kc_id):
            continue
        quiz_state = learner.activity(quiz)
        if quiz_state is not None and quiz_state.status == STATUS_FAILED:
            continue
        answered.append((state, kc_id, quiz))
    if not answered:
        return None
    # The most recent KC; a tie (one quiz answered on several KCs) goes to
    # the least accurate, then to the earliest in the course.
    state, kc_id, quiz = min(
        answered,
        key=lambda row: (
            -float(row[0].last_attempt),
            row[0].observed_accuracy if row[0].observed_accuracy is not None else 1.0,
            _sequence(course, row[2]),
        ),
    )
    return Candidate(
        module_id=quiz,
        reason_code=schemas.REFRESH_AFTER_ABSENCE,
        kc_id=kc_id,
        priority=(-1,),
        evidence={**_kc_evidence(kc_id, state), "days_away": int(days),
                  "absence_days_threshold": config.ABSENCE_DAYS},
    )


def _prerequisites(learner, course, weak, since, exclude=()):
    """Up to MAX_PREREQUISITES prerequisite lessons for the quiz's weak KCs.

    A prerequisite KC qualifies when it is an evidence-based concern or has no
    answers yet. With an explicit DAG, ordered by hop distance ascending,
    edge weight descending, weak before not assessed, then course order. With
    the legacy assumption, nearest earlier unit first, weak before not assessed,
    then course order. Lessons read after ``since`` are skipped (None: none skipped).
    """
    if course.explicit_prerequisites is not None:
        best_by_lesson = {}  # lesson -> (sort_key, pick)
        excluded = set(exclude)
        for kc_id, _ in weak:
            for other, hop, weight in course.prerequisite_entries(kc_id):
                lesson = course.lesson_of_kc.get(other)
                if lesson is None or lesson in excluded:
                    continue
                state = learner.kcs.get(other)
                is_weak = state is not None and state.concern == EVIDENCE_CONCERN
                untested = state is None or not state.attempts
                if not (is_weak or untested) or (
                    since is not None and _read_since(learner, lesson, since)
                ):
                    continue
                key = (hop, -weight, not is_weak, _sequence(course, lesson))
                current = best_by_lesson.get(lesson)
                if current is None or key < current[0]:
                    best_by_lesson[lesson] = (key, (other, lesson, state, is_weak, kc_id))
        picks = [pick for _, pick in sorted(best_by_lesson.values(), key=lambda item: item[0])]
        return picks[: config.MAX_PREREQUISITES]

    picks, seen = [], set(exclude)
    for kc_id, _ in weak:
        for other in course.prerequisite_kcs(kc_id):
            lesson = course.lesson_of_kc.get(other)
            if lesson is None or lesson in seen:
                continue
            state = learner.kcs.get(other)
            is_weak = state is not None and state.concern == EVIDENCE_CONCERN
            untested = state is None or not state.attempts
            if not (is_weak or untested) or (since is not None and _read_since(learner, lesson, since)):
                continue
            seen.add(lesson)
            picks.append((other, lesson, state, is_weak, kc_id))
    picks.sort(
        key=lambda pick: (-course.unit_of_kc(pick[0]), not pick[3], _sequence(course, pick[1]))
    )
    return picks[: config.MAX_PREREQUISITES]


def _prerequisite_candidate(pick, quiz_module, priority=(), trigger=None, relation=None):
    kc_id, lesson, state, is_weak, for_kc = pick
    evidence = (
        _kc_evidence(kc_id, state)
        if state is not None
        else {"kc_id": kc_id, "attempts": 0, "correct": None,
              "observed_accuracy": None, "predicted_correctness": None}
    )
    return Candidate(
        module_id=lesson,
        reason_code=schemas.REVISIT_PREREQUISITE,
        kc_id=kc_id,
        priority=priority,
        evidence={
            **evidence,
            "quiz_module_id": quiz_module,
            "for_kc_id": for_kc,
            "prerequisite_basis": "weak" if is_weak else "not_assessed",
            "relation": config.PREREQUISITE_RELATION if relation is None else relation,
            **({"contingent": True} if trigger is not None else {}),
        },
        trigger_module_id=trigger,
    )


def remediation_candidates(learner, course, low_accuracy, now=None):
    """Revise / retry / review / practise / refresh candidates, unranked.

    ``now`` (Unix seconds) is the moment the list is made for: the replay's
    cutoff, or the time of a live run. None switches the absence rule off.
    """
    candidates, covered = [], set()
    refresh = absence_candidate(learner, course, now)
    if refresh is not None:
        candidates.append(refresh)

    failed_quizzes = sorted(
        (
            module_id
            for module_id, state in learner.activities.items()
            if state.status == STATUS_FAILED
            and module_id in course.by_module
            and course.is_check_quiz(module_id)
        ),
        key=lambda module_id: _sequence(course, module_id),
    )
    stuck = stuck_quizzes(learner, course)
    relation = (
        course.prerequisite_source
        if course.explicit_prerequisites is not None
        else config.PREREQUISITE_RELATION
    )
    for quiz_module in failed_quizzes:
        quiz = learner.activities[quiz_module]
        quiz_evidence = {
            "quiz_module_id": quiz_module,
            "quiz_attempts": quiz.attempt_count,
            "quiz_best_score": _round(quiz.best_score),
            "quiz_pass_fraction": _round(quiz.pass_fraction),
        }
        pending = []
        weak = _weak_kcs_of_failed_quiz(learner, course, quiz_module, low_accuracy)
        if quiz_module in stuck:
            # Retry cap reached: no revise/retry. Earlier-unit lessons not yet
            # read since the last attempt, once; the quiz's own weak KCs stay
            # uncovered, so they go to low-stakes practice below.
            for index, pick in enumerate(
                _prerequisites(learner, course, weak, quiz.last_attempt)
            ):
                covered.add(pick[0])
                candidates.append(
                    _prerequisite_candidate(
                        pick, quiz_module,
                        priority=(0, quiz.best_score or 0.0, _sequence(course, quiz_module), index),
                        relation=relation,
                    )
                )
                candidates[-1].evidence.update(
                    quiz_evidence, retry_cap_reached=True, quiz_failed_in_a_row=stuck[quiz_module]
                )
            continue
        for kc_id, state in weak:
            covered.add(kc_id)
            lesson = course.lesson_of_kc.get(kc_id)
            # Without an attempt time, a view cannot be placed after the
            # failure, so the lesson is still offered.
            if lesson is None or (
                quiz.last_attempt is not None and _read_since(learner, lesson, quiz.last_attempt)
            ):
                continue
            pending.append(
                Candidate(
                    module_id=lesson,
                    reason_code=schemas.REVISE_BEFORE_RETRY,
                    kc_id=kc_id,
                    priority=(0, state.observed_accuracy, _sequence(course, lesson)),
                    evidence={**_kc_evidence(kc_id, state), **quiz_evidence},
                )
            )
        lesson_priority = {c.kc_id: c.priority for c in pending}
        practice_pending = 0
        for kc_id, practice in _practice_before_retry(
            learner, course, quiz_module, weak, quiz.last_attempt
        ):
            state = learner.kcs.get(kc_id)
            accuracy = state.observed_accuracy if state and state.observed_accuracy is not None else 0.0
            base = lesson_priority.get(kc_id, (0, accuracy, _sequence(course, practice)))
            pending.append(
                Candidate(
                    module_id=practice,
                    reason_code=schemas.PRACTICE_BEFORE_RETRY,
                    kc_id=kc_id,
                    # Right after the KC's lesson (or where it would be).
                    priority=base + (_AFTER_LESSON,),
                    evidence={**(_kc_evidence(kc_id, state) if state else {"kc_id": kc_id}),
                              **quiz_evidence},
                )
            )
            practice_pending += 1
        retry_priority = (0, quiz.best_score or 0.0, _sequence(course, quiz_module))
        if _failed_after_revising(learner, course, quiz_module, weak):
            # Revising did not help: also go back to earlier units. Placed
            # right after the weakest lesson (or before the retry).
            anchor = min(c.priority for c in pending) if pending else retry_priority[:2] + (
                retry_priority[2] - 0.5,
            )
            for index, pick in enumerate(
                _prerequisites(learner, course, weak, quiz.last_attempt)
            ):
                covered.add(pick[0])
                candidates.append(
                    _prerequisite_candidate(
                        pick, quiz_module, priority=anchor + (1 + index,), relation=relation
                    )
                )
                candidates[-1].evidence.update(quiz_evidence, failed_after_revising=True)
        candidates.extend(pending)
        # The retry is always queued, right after this quiz's own lessons and
        # prerequisites. Before, it appeared only once nothing was left to
        # revise, so after rereading the lesson the failed quiz dropped out of
        # the list until the next refresh (reading a lesson does not trigger one).
        siblings = [
            c.priority
            for c in candidates
            if c.evidence.get("quiz_module_id") == quiz_module and c.priority
        ]
        candidates.append(
            Candidate(
                module_id=quiz_module,
                reason_code=schemas.RETRY_QUIZ,
                priority=max(siblings) + (_AFTER_LESSONS,) if siblings else retry_priority,
                evidence={
                    **quiz_evidence,
                    **(
                        {"lessons_pending": len(pending) - practice_pending,
                         "practice_pending": practice_pending}
                        if pending
                        else {"revised_kcs": [kc_id for kc_id, _ in weak]}
                    ),
                },
            )
        )

    practice = {}  # quiz module -> its weakest concerned KC
    for kc_id, state in learner.kcs.items():
        if state.concern != EVIDENCE_CONCERN or kc_id in covered:
            continue
        score = (
            state.predicted_correctness
            if state.predicted_correctness is not None
            else (state.observed_accuracy if state.observed_accuracy is not None else 1.0)
        )
        lesson = course.lesson_of_kc.get(kc_id)
        # Low-stakes practice where the course has it, else the check quiz.
        quiz_module = course.practice_of_kc.get(kc_id) or course.quiz_of_kc.get(kc_id)
        if lesson is not None and not _read_since(learner, lesson, state.last_attempt):
            candidates.append(
                Candidate(
                    module_id=lesson,
                    reason_code=schemas.REVIEW_WEAK_KC,
                    kc_id=kc_id,
                    priority=(1, score, _sequence(course, lesson)),
                    evidence=_kc_evidence(kc_id, state),
                )
            )
        elif quiz_module is not None and quiz_module not in stuck:
            # A check quiz at the retry cap is never offered again as
            # practice: without a separate practice quiz the KC waits.
            best = practice.get(quiz_module)
            if best is None or score < best[0]:
                practice[quiz_module] = (score, kc_id, state)
    for quiz_module, (accuracy, kc_id, state) in practice.items():
        candidates.append(
            Candidate(
                module_id=quiz_module,
                reason_code=schemas.PRACTICE_WEAK_KC,
                kc_id=kc_id,
                priority=(1, accuracy, _sequence(course, quiz_module)),
                evidence={**_kc_evidence(kc_id, state), "quiz_module_id": quiz_module},
            )
        )
    return candidates


def _open_activities(learner, course):
    """Activities still ahead of the learner, from their current unit onwards.

    Skipped: activities already done; failed quizzes (remediation handles
    them); a lesson or practice quiz whose KC's check quiz is already passed,
    because its purpose is met and it would not be "next"; the lesson and
    practice quiz of a KC the learner placed out of (``skip_to_check``) until
    its check is attempted; a unit's check-in once the learner has attempted a
    check of that unit (it diagnoses before teaching); and challenge quizzes
    (only ``challenge_strong_kc`` offers them). A unit placement quiz not yet
    attempted is yielded and ends the list: the rest of that unit is closed in
    Moodle until it is taken, and later units come after it.
    """
    attempted_sections = {
        course.by_module[module_id].section
        for module_id, state in learner.activities.items()
        if state.attempt_count and course.is_check_quiz(module_id)
    }
    practice_kc = {module_id: kc for kc, module_id in course.practice_of_kc.items()}
    for activity in course.from_section_of(learner.last_touched_module):
        state = learner.activity(activity.module_id)
        if state is not None and (state.done or state.status == STATUS_FAILED):
            continue
        role = course.quiz_role(activity.module_id)
        if role == QUIZ_CHALLENGE:
            continue
        if role == QUIZ_PLACEMENT:
            if state is not None and state.attempt_count:
                continue
            yield activity
            return
        if role == QUIZ_CHECKIN and activity.section in attempted_sections:
            continue
        kc_id = course.kc_of_lesson.get(activity.module_id) or practice_kc.get(activity.module_id)
        if kc_id is not None:
            quiz_module = course.quiz_of_kc.get(kc_id)
            if quiz_module is not None and learner.is_done(quiz_module):
                continue
            if placed_out(learner, course, kc_id):
                continue
        yield activity


def placed_out(learner, course, kc_id):
    """Did the learner place out of ``kc_id``, with its check not yet attempted?

    True when every placement answer on the KC was right (level
    ``config.PLACEMENT_SKIP_LEVEL``) and the KC's check quiz has no attempt
    yet: lesson and practice are then skipped and the check is offered
    directly. After a failed check the normal remediation takes over, and so
    it does when later answers (a practice quiz) make the KC an evidence-based
    concern: the placement no longer speaks for the KC.
    """
    result = learner.placement.get(kc_id)
    if result is None or result["level"] != config.PLACEMENT_SKIP_LEVEL:
        return False
    kc_state = learner.kcs.get(kc_id)
    if kc_state is not None and kc_state.concern == EVIDENCE_CONCERN:
        return False
    check = course.quiz_of_kc.get(kc_id)
    if check is None:
        return False
    state = learner.activity(check)
    return state is None or not state.attempt_count


def challenge_candidates(learner, course, max_challenge=config.MAX_CHALLENGE):
    """Harder practice for KCs the learner has just shown to be strong in.

    A KC qualifies with at least ``CHALLENGE_MIN_ANSWERS`` answers at estimated
    understanding ``CHALLENGE_MIN_ACCURACY`` or more, its check quiz passed, and
    a challenge quiz the learner has not attempted. To avoid resurfacing stale
    challenges once the learner moves on, a challenge expires as soon as the
    learner touches any activity belonging to another topic (lesson, practice,
    check, or placement) after that check quiz was finished.
    """
    latest_check_time = max(
        (
            act.last_attempt
            for mid, act in learner.activities.items()
            if course.is_check_quiz(mid) and act.last_attempt is not None
        ),
        default=None,
    )
    activity_times = []
    for mid, act in learner.activities.items():
        stamps = [t for t in (act.last_attempt, act.last_viewed) if t is not None]
        if stamps:
            activity_times.append((mid, max(stamps)))
    picks = []
    for kc_id, challenge in course.challenge_of_kc.items():
        state = learner.kcs.get(kc_id)
        check = course.quiz_of_kc.get(kc_id)
        mastery = (
            None
            if state is None
            else (
                state.predicted_correctness
                if state.predicted_correctness is not None
                else state.observed_accuracy
            )
        )
        check_state = None if check is None else learner.activity(check)
        if (
            state is None
            or state.attempts < config.CHALLENGE_MIN_ANSWERS
            or mastery is None
            or mastery < config.CHALLENGE_MIN_ACCURACY
            or check is None
            or check_state is None
            or check_state.status != "passed"
        ):
            continue
        done = learner.activity(challenge)
        if done is not None and (done.attempt_count or done.done):
            continue
        check_time = check_state.last_attempt
        if check_time is None:
            if latest_check_time is not None:
                continue
        else:
            own_modules = {
                mid
                for mid in (
                    course.lesson_of_kc.get(kc_id),
                    course.practice_of_kc.get(kc_id),
                    check,
                    challenge,
                )
                if mid is not None
            }
            if any(ts > check_time for mid, ts in activity_times if mid not in own_modules):
                continue
        picks.append((check_time or 0, kc_id, challenge, state))
    picks.sort(key=lambda pick: (-pick[0], pick[1]))
    return [
        Candidate(
            module_id=challenge,
            reason_code=schemas.CHALLENGE_STRONG_KC,
            kc_id=kc_id,
            evidence={**_kc_evidence(kc_id, state), "check_quiz_module_id": course.quiz_of_kc[kc_id]},
        )
        for _, kc_id, challenge, state in picks[:max_challenge]
    ]


def forward_candidates(learner, course, max_prepare):
    """Prepare / continue / start candidates, in the order the learner meets them."""
    open_activities = list(_open_activities(learner, course))
    upcoming_quiz = next(
        (a.module_id for a in open_activities if course.is_check_quiz(a.module_id)), None
    )
    # Lessons still open; a lesson already read is not "preparation" any more.
    open_lesson_kcs = {
        course.kc_of_lesson[a.module_id]
        for a in open_activities
        if a.module_id in course.kc_of_lesson
        and not _read_since(learner, a.module_id, None)
    }
    predicted = sorted(
        (
            (learner.kcs[kc_id].predicted_correctness, kc_id)
            for kc_id in course.kcs_of_quiz.get(upcoming_quiz, [])
            if kc_id in open_lesson_kcs
            and kc_id in learner.kcs
            and learner.kcs[kc_id].concern == PREDICTION_CONCERN
            and learner.kcs[kc_id].predicted_correctness is not None
        )
    )
    prepare_kcs = {kc_id for _, kc_id in predicted[:max_prepare]}

    nothing_done = not learner.activities
    kc_of_check = {module_id: kc for kc, module_id in course.quiz_of_kc.items()}
    candidates = []
    for position, activity in enumerate(open_activities):
        kc_id = course.kc_of_lesson.get(activity.module_id)
        if kc_id in prepare_kcs:
            candidates.append(
                Candidate(
                    module_id=activity.module_id,
                    reason_code=schemas.PREPARE_PREDICTED_DIFFICULTY,
                    kc_id=kc_id,
                    evidence={
                        **_kc_evidence(kc_id, learner.kcs[kc_id]),
                        "upcoming_quiz_module_id": upcoming_quiz,
                        "estimator_phase": learner.phase,
                    },
                )
            )
            continue
        if course.quiz_role(activity.module_id) == QUIZ_PLACEMENT:
            candidates.append(
                Candidate(
                    module_id=activity.module_id,
                    reason_code=schemas.TAKE_PLACEMENT,
                    evidence={
                        "position_in_course": activity.sequence,
                        "placement_kcs": len(course.kcs_of_quiz.get(activity.module_id, [])),
                    },
                )
            )
            continue
        check_kc = kc_of_check.get(activity.module_id)
        if check_kc is not None and placed_out(learner, course, check_kc):
            result = learner.placement[check_kc]
            candidates.append(
                Candidate(
                    module_id=activity.module_id,
                    reason_code=schemas.SKIP_TO_CHECK,
                    kc_id=check_kc,
                    evidence={
                        "placement_answers": result["answered"],
                        "placement_correct": result["correct"],
                        "placement_module_id": result["placement_module_id"],
                        "position_in_course": activity.sequence,
                    },
                )
            )
            continue
        first_ever = nothing_done and position == 0
        evidence = {"position_in_course": activity.sequence}
        result = learner.placement.get(kc_id) if kc_id is not None else None
        if result is not None:
            evidence.update(
                placement_answers=result["answered"], placement_correct=result["correct"]
            )
        candidates.append(
            Candidate(
                module_id=activity.module_id,
                reason_code=schemas.START_COURSE if first_ever else schemas.CONTINUE_COURSE,
                kc_id=kc_id,
                evidence=evidence,
            )
        )
    # Challenges go last; ranking.place_challenges puts them in the list.
    candidates.extend(challenge_candidates(learner, course))
    return candidates


# Items that move the learner on; the stuck note lands on the first of them.
_FORWARD_CODES = (
    schemas.CONTINUE_COURSE,
    schemas.START_COURSE,
    schemas.TAKE_PLACEMENT,
    schemas.SKIP_TO_CHECK,
    schemas.PREPARE_PREDICTED_DIFFICULTY,
)


def mark_stuck(chosen, learner, course):
    """Say on the first forward item of a ranked list why the list moves on.

    Applied after ranking, so the note lands on an item that is really in the
    list (an activity that is also a remediation item keeps that reason).
    Returns ``chosen``.
    """
    stuck = stuck_quizzes(learner, course)
    if not stuck:
        return chosen
    quiz_module = min(stuck, key=lambda module_id: _sequence(course, module_id))
    first = next(
        (
            c for c in chosen
            if c.reason_code in _FORWARD_CODES and c.trigger_module_id is None
        ),
        None,
    )
    if first is not None:
        first.evidence = {
            **first.evidence,
            "stuck_quiz_module_id": quiz_module,
            "stuck_failed_attempts": stuck[quiz_module],
            "stuck_no_gain": stuck[quiz_module] < config.MAX_FAILED_CHECK_ATTEMPTS,
        }
    return chosen


def _estimated_correctness(state):
    """Observed accuracy where the learner answered, else the model estimate."""
    if state is None:
        return 1.0
    if state.attempts and state.observed_accuracy is not None:
        return state.observed_accuracy
    return state.predicted_correctness if state.predicted_correctness is not None else 1.0


def contingency_candidates(
    learner,
    course,
    low_accuracy,
    max_lessons=config.MAX_REMEDIATION,
    max_quizzes=None,
    priority_quizzes=None,
):
    """The precomputed "if this quiz is failed" branches, in course order.

    Every candidate carries ``trigger_module_id`` (the quiz). Moodle shows a
    branch only after the learner fails that quiz, until the engine refreshes
    the learner with the real attempt.

    When ``max_quizzes`` is an integer ``K >= 0``, only the first ``K``
    eligible (unpassed, not stuck) check quizzes get branches, prioritized by
    their order in ``priority_quizzes`` (e.g., the learner's main queue) and
    then remaining eligible quizzes in course order. ``None`` (default) keeps
    every eligible check quiz in course order.
    """
    if max_quizzes is not None:
        if isinstance(max_quizzes, bool) or not isinstance(max_quizzes, int) or max_quizzes < 0:
            raise ValueError(
                f"max_contingency_quizzes must be a non-negative integer or None, got {max_quizzes!r}"
            )
        if max_quizzes == 0:
            return []

    branches = []
    stuck = stuck_quizzes(learner, course)
    eligible = [
        quiz_module
        for quiz_module in course.check_quizzes()
        if not learner.is_done(quiz_module) and quiz_module not in stuck
    ]
    if max_quizzes is not None:
        eligible_set = set(eligible)
        ordered, seen = [], set()
        for quiz_module in priority_quizzes or ():
            if quiz_module in eligible_set and quiz_module not in seen:
                seen.add(quiz_module)
                ordered.append(quiz_module)
        for quiz_module in eligible:
            if quiz_module not in seen:
                ordered.append(quiz_module)
        eligible = ordered[:max_quizzes]

    relation = (
        course.prerequisite_source
        if course.explicit_prerequisites is not None
        else config.PREREQUISITE_RELATION
    )
    for quiz_module in eligible:
        state = learner.activity(quiz_module)
        failed_now = state is not None and state.status == STATUS_FAILED
        # Failing once more reaches the cap: the branch then has no retry row.
        # A quiz released by passing another check keeps its streak, so one
        # more failure puts it straight back at the cap.
        at_cap_next = (
            failed_now
            and failed_streak(learner, quiz_module) + 1 >= config.MAX_FAILED_CHECK_ATTEMPTS
        )
        base = {"quiz_module_id": quiz_module, "contingent": True}
        if at_cap_next:
            # The branch's texts then say to move on after it, not to retry.
            base["retry_cap_next"] = True
        if failed_now:
            # Failing it again: the weakest KC, the earlier units, the rest.
            weak = _weak_kcs_of_failed_quiz(learner, course, quiz_module, low_accuracy)
            base["failed_again"] = True
            revise = [kc for kc, _ in weak if kc in course.lesson_of_kc]
            prerequisites = [
                _prerequisite_candidate(pick, quiz_module, trigger=quiz_module, relation=relation)
                for pick in _prerequisites(
                    learner, course, weak, since=None,
                    exclude=[course.lesson_of_kc[kc] for kc in revise],
                )
            ]
            for candidate in prerequisites:
                candidate.evidence.update(base)
        else:
            ranked = sorted(
                (kc for kc in course.kcs_of_quiz[quiz_module] if kc in course.lesson_of_kc),
                key=lambda kc: (
                    _estimated_correctness(learner.kcs.get(kc)),
                    _sequence(course, course.lesson_of_kc[kc]),
                ),
            )
            revise, prerequisites = ranked[:max_lessons], []

        def evidence_of(kc_id):
            kc_state = learner.kcs.get(kc_id)
            return {**(_kc_evidence(kc_id, kc_state) if kc_state else {"kc_id": kc_id}), **base}

        rows_of_kc = {kc_id: [] for kc_id in revise}
        for kc_id in revise:
            rows_of_kc[kc_id].append(
                Candidate(
                    module_id=course.lesson_of_kc[kc_id],
                    reason_code=schemas.REVISE_BEFORE_RETRY,
                    kc_id=kc_id,
                    evidence=evidence_of(kc_id),
                    trigger_module_id=quiz_module,
                )
            )
        for kc_id, practice in _practice_before_retry(
            learner, course, quiz_module, [(kc, None) for kc in revise], since=None
        ):
            rows_of_kc[kc_id].append(
                Candidate(
                    module_id=practice,
                    reason_code=schemas.PRACTICE_BEFORE_RETRY,
                    kc_id=kc_id,
                    evidence=evidence_of(kc_id),
                    trigger_module_id=quiz_module,
                )
            )
        # Each KC's lesson, then its own practice. The earlier units come after
        # the weakest KC; at the cap they come first and no retry follows, as
        # in the list the refresh after that failure gives (remediation_candidates).
        per_kc = [rows for rows in rows_of_kc.values() if rows]
        if at_cap_next:
            branch = prerequisites + [row for rows in per_kc for row in rows]
        else:
            branch = list(per_kc[0]) if per_kc else []
            branch += prerequisites + [row for rows in per_kc[1:] for row in rows]
            branch.append(
                Candidate(
                    module_id=quiz_module,
                    reason_code=schemas.RETRY_QUIZ,
                    evidence={
                        **base,
                        "quiz_pass_fraction": _round(state.pass_fraction) if state else None,
                    },
                    trigger_module_id=quiz_module,
                )
            )
        branches.extend(branch)
    return branches
