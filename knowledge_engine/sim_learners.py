"""Simulated learners: their traits, answers, page views and timelines.

The generator behind ``knowledge_engine.simulator``: an item-response model
with continuous ability, item and KC difficulty, practice gains with
diminishing returns and forgetting (deliberately not BKT; see the simulator's
module docstring). ``simulate_plan`` decides every learner's attempts for a
course without quiz roles; ``simulate_unit_plan`` for a course with them
(moodle_setup layout kc). Every constant below is a generator assumption,
recorded in the plan manifest.
"""

import numpy as np
import pandas as pd

from .sim_course import UNIT_ROLES, _pass_fraction, _quiz_kcs, _unit_structure

DEFAULT_START_UNIX = 1_780_000_000  # fixed so runs are reproducible
DAY = 86_400
GUESS_FLOOR = 0.20
# Share of a lesson's effect relative to one practice answer (generator assumption).
DEFAULT_LESSON_GAIN = 0.5
DEFAULT_PASS_FRACTION = 0.7

# --- unit-sequence navigation (courses with quiz roles, layout kc) -------------
# Used only when the course's quizzes carry the roles of moodle_setup layout
# kc. Every value below is a generator assumption, recorded in the plan manifest.
# Authored labels shift the drawn difficulties (logit units), plus noise, so
# the labels and the simulated answers agree on average without being exact.
DIFFICULTY_OFFSET = {"1": -0.6, "2": 0.0, "3": 0.6}
ITEM_NOISE_SD = 0.3
CEFR_OFFSET = {"A1": -0.6, "A2": -0.2, "B1": 0.2, "B2": 0.6}
KC_NOISE_SD = 0.4
# A simulated learner moves on after this many failed checks of one KC in a row.
MAX_CHECK_ATTEMPTS_SIM = 3
# After finishing a unit, the chance of taking its review quiz.
P_REVIEW_QUIZ = 0.5
# Chance that a session is spent practising an earlier, already checked KC.
P_BACK = 0.15
# After a check with every answer right, the chance of trying its challenge quiz.
P_CHALLENGE = 0.2
# Up to this many practice attempts before a KC's first check (binomial).
MAX_PRACTICE_ATTEMPTS = 2
# A KC with every placement answer right (both, one of them hard): the chance
# that the learner follows the recommendation and goes straight to its check,
# skipping lesson and practice.
P_FOLLOW_PLACEMENT = 0.8

# Demo personas: the first simulated learners get fixed traits so that every
# situation the demo shows exists in the data (every other learner is drawn at
# random). Their random traits are drawn anyway and then overridden, so the
# other learners' random streams do not depend on the personas.
#   ability       logit offset of every answer (others: N(0, 1))
#   entry_unit    index of the first unit (others: random)
#   sessions      number of sessions (others: 1 + Poisson(Gamma))
#   study         chance of reading a lesson before a first check
#   revise        chance of revising after a failed check
DEMO_PERSONAS = (
    {"name": "strong: places out of most points, goes to checks and challenges",
     "ability": 2.0, "entry_unit": 0, "sessions": 40, "study": 0.2, "revise": 0.8,
     "ends_days_before_last": 0},
    {"name": "average: mixed placement, the usual lesson-practice-check path",
     "ability": 0.0, "entry_unit": 0, "sessions": 30, "study": 0.6, "revise": 0.6,
     "ends_days_before_last": 0},
    {"name": "weak: low placement, reads every lesson, fails and revises",
     "ability": -1.3, "entry_unit": 0, "sessions": 30, "study": 0.9, "revise": 0.9,
     "ends_days_before_last": 0},
    {"name": "struggling: fails checks repeatedly (stuck / retry cap)",
     "ability": -2.2, "entry_unit": 0, "sessions": 14, "study": 0.9, "revise": 1.0,
     "ends_days_before_last": 0},
    {"name": "skips ahead: starts at Unit 4",
     "ability": 1.2, "entry_unit": 3, "sessions": 20, "study": 0.4, "revise": 0.6,
     "ends_days_before_last": 0},
    {"name": "placement only: took Unit 1's placement, nothing else yet",
     "ability": 0.5, "entry_unit": 0, "sessions": 1, "study": 0.5, "revise": 0.5,
     "ends_days_before_last": 0},
    {"name": "away: a few early sessions, then a long break (refresh after absence)",
     "ability": 0.3, "entry_unit": 0, "sessions": 5, "study": 0.5, "revise": 0.5,
     "ends_days_before_last": 30},
)



def _time_shift(learner, delta):
    """Move one plan learner's whole timeline by ``delta`` seconds."""
    learner["enrol_start"] += delta
    for attempt in learner["attempts"]:
        attempt["start"] += delta
        attempt["finish"] += delta
        if attempt.get("review_at") is not None:
            attempt["review_at"] += delta
        for page in attempt.get("views_before", []):
            page["time"] += delta
        for answer in attempt["answers"]:
            answer["time"] += delta


def align_personas(plan, personas):
    """Let each demonstration persona's last activity fall
    ``ends_days_before_last`` days (plus one hour per persona) before the
    cohort's last activity. The recommender measures absence from the latest
    activity in the export, so without this a persona with few sessions would
    look away whatever it stands for. A pure time shift: the gaps inside the
    persona's own timeline, and therefore its answers, are unchanged, and no
    random number is drawn."""
    def last_time(learner):
        return max((a["finish"] for a in learner["attempts"]), default=None)

    others = [last_time(learner) for learner in plan if "persona" not in learner and learner["attempts"]]
    if not others:
        return
    cohort_last = max(others)
    by_name = {persona["name"]: persona for persona in personas}
    for index, learner in enumerate(entry for entry in plan if "persona" in entry):
        own_last = last_time(learner)
        if own_last is None:
            continue
        days = by_name[learner["persona"]].get("ends_days_before_last", 0)
        target = cohort_last - days * DAY - (index + 1) * 3600
        _time_shift(learner, int(target - own_last))



def ceiling_auc(probabilities, outcomes):
    """AUC of the generator's own answer probabilities against the outcomes (all answers).

    The generator's probability is the Bayes-optimal score for simulated data,
    so no estimator can be expected to beat it *on the same answers*. This value
    covers every generated answer; it is not comparable with a model's AUC on
    held-out targets. ``experiments.course_gate.oracle`` computes the oracle AUC on
    exactly the gate's targets.
    """
    frame = pd.DataFrame({"p": probabilities, "y": outcomes})
    positives = int(frame["y"].sum())
    negatives = len(frame) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = frame["p"].rank(method="average")
    u_statistic = ranks[frame["y"].eq(1)].sum() - positives * (positives + 1) / 2
    return round(float(u_statistic / (positives * negatives)), 4)



def simulate_plan(
    quizzes,
    n_learners=300,
    seed=7,
    start_unix=DEFAULT_START_UNIX,
    inactive_share=0.05,
    session_scale=3.5,
    sample_range=None,
    lessons=None,
    overviews=None,
    lesson_gain=DEFAULT_LESSON_GAIN,
    pass_fraction=DEFAULT_PASS_FRACTION,
    items=None,
):
    """Decide every simulated learner's quiz attempts, answers and page views.

    A course whose quizzes carry the roles of layout kc (``role`` ``checkin``
    or ``practice`` present) is simulated by ``simulate_unit_plan`` instead;
    ``items`` (entry id -> authored ``difficulty`` and ``cefr``) is used only
    there. Everything below describes the path for courses without roles.

    ``quizzes`` is the course's ordered quiz list, each
    ``{"quiz_id": ..., "entries": [{"entry_id": ..., "kc_id": ...}, ...]}``,
    optionally with ``cmid``, ``section``, ``grade`` and ``gradepass``. One
    session is one attempt on one quiz. By default the attempt answers every
    question of the quiz in order; with ``sample_range=(low, high)`` it answers
    a random subset of that size instead.

    A learner enters the course at a random quiz, then works forward in course
    order (wrapping around), moving on after passing a quiz and sometimes going
    back to review an earlier one. The mean number of sessions is about
    ``1 + 2 * session_scale``.

    With ``lessons`` (kc_id -> page cmid) the learner also uses the course's
    learning pages, as in Moodle:

    * views the unit overview (``overviews``: section -> cmid) before the
      first attempt in a unit;
    * with probability ``study_propensity`` (a learner trait) reads the
      lessons of some of a quiz's KCs before the first attempt on it;
    * after failing a quiz, with probability ``revise_propensity`` makes the
      next session a revision: reads the lessons of the KCs answered below the
      pass mark in that attempt, then retries the same quiz;
    * sometimes reviews a finished attempt shortly afterwards.

    Reading a lesson adds ``lesson_gain * learn_rate`` to the KC's practice
    gain (set ``lesson_gain=0`` for no effect). That a lesson helps at all is
    an ASSUMPTION of this generator, not a finding. Without ``lessons`` no
    page behaviour is generated and no extra random numbers are drawn, so the
    answers are the same as without page behaviour.

    Returns ``(plan, manifest)``. ``plan`` is a list with one entry per learner:
    ``{"number", "learner_id", "enrol_start", "attempts": [{"quiz_id",
    "attempt_number", "start", "finish", "revision", "views_before": [{"cmid",
    "kind", "kc_id", "time"}], "review_at", "answers": [{"entry_id", "kc_id",
    "correct", "partial", "time", "seconds"}]}]}``. The first ``k`` learners
    of a plan are identical whatever the cohort size, so a cohort can be
    extended.
    """
    if any(quiz.get("role") in UNIT_ROLES for quiz in quizzes):
        return simulate_unit_plan(
            quizzes, items=items or {}, n_learners=n_learners, seed=seed,
            start_unix=start_unix, inactive_share=inactive_share,
            session_scale=session_scale, lessons=lessons, overviews=overviews,
            lesson_gain=lesson_gain, pass_fraction=pass_fraction,
        )
    quizzes = [quiz for quiz in quizzes if quiz["entries"]]
    if not quizzes:
        raise ValueError("The course has no quiz with KC-mapped questions to simulate")
    use_pages = bool(lessons)
    lessons = {str(kc): int(cmid) for kc, cmid in (lessons or {}).items()}
    overviews = {str(section): int(cmid) for section, cmid in (overviews or {}).items()}
    rng = np.random.default_rng(seed)
    kc_ids = sorted({str(e["kc_id"]) for quiz in quizzes for e in quiz["entries"]})
    entry_ids = sorted(
        {str(e["entry_id"]) for quiz in quizzes for e in quiz["entries"]}
    )
    kc_difficulty = dict(zip(kc_ids, rng.normal(0.0, 0.7, len(kc_ids))))
    item_difficulty = dict(zip(entry_ids, rng.normal(0.0, 0.5, len(entry_ids))))
    counts = dict.fromkeys(
        ("lesson_views", "overview_views", "revisions", "reviews"), 0
    )

    plan, probabilities, outcomes = [], [], []
    for number in range(1, n_learners + 1):
        enrol = int(start_unix + rng.integers(0, 14 * DAY))
        ability = rng.normal(0.0, 1.0)
        learn_rate = rng.lognormal(np.log(0.35), 0.4)
        half_life_days = rng.lognormal(np.log(30.0), 0.5)
        kc_offset = dict(zip(kc_ids, rng.normal(0.0, 0.5, len(kc_ids))))
        # Always drawn, so one learner's inactivity never shifts another's stream.
        n_sessions = 1 + rng.poisson(rng.gamma(2.0, session_scale))
        entry_point = int(rng.integers(0, len(quizzes)))
        if use_pages:
            study_propensity = rng.beta(2.0, 3.0)
            revise_propensity = rng.beta(2.0, 2.0)
            review_propensity = rng.beta(1.5, 4.0)
        learner = {
            "number": number,
            "learner_id": f"sim-{number:04d}",
            "enrol_start": enrol,
            "attempts": [],
        }
        plan.append(learner)
        if rng.random() < inactive_share:
            continue  # enrolled but never answered: a real cold-start learner

        gain = dict.fromkeys(kc_ids, 0.0)
        practice = dict.fromkeys(kc_ids, 0)
        last_seen, attempts_per_quiz = {}, {}
        seen_sections, revision = set(), None
        progress, clock = 0, enrol  # progress = quizzes passed since the entry point

        def decay(kc_id, now):
            """Forget part of the KC's gain since the learner last worked on it."""
            if kc_id in last_seen:
                elapsed_days = (now - last_seen[kc_id]) / DAY
                gain[kc_id] *= 0.5 ** (elapsed_days / half_life_days)
            last_seen[kc_id] = now

        def view(cmid, kind, kc_id=None):
            """One page view at the current clock; returns its plan entry."""
            nonlocal clock
            entry = {"cmid": cmid, "kind": kind, "kc_id": kc_id, "time": clock}
            seconds = (
                40
                if kind == "overview"
                else int(np.clip(rng.lognormal(np.log(150.0), 0.5), 20, 900))
            )
            clock += seconds
            if kc_id is not None:
                decay(kc_id, clock)
                gain[kc_id] += lesson_gain * learn_rate
                counts["lesson_views"] += 1
            else:
                counts["overview_views"] += 1
            return entry

        for _ in range(n_sessions):
            clock += int(rng.exponential(2.0 * DAY)) + 600
            views = []
            if revision is not None:
                step, weak_kcs = revision
                revision = None
                is_revision = True
                counts["revisions"] += 1
                views += [
                    view(lessons[kc], "lesson", kc) for kc in weak_kcs if kc in lessons
                ]
            else:
                is_revision = False
                review = progress > 0 and rng.random() < 0.3
                step = int(rng.integers(0, progress)) if review else progress
            quiz = quizzes[(entry_point + step) % len(quizzes)]
            quiz_key = quiz["quiz_id"]
            quiz_kcs = list(dict.fromkeys(str(e["kc_id"]) for e in quiz["entries"]))
            if use_pages:
                section = str(quiz.get("section"))
                if section not in seen_sections and section in overviews:
                    views.append(view(overviews[section], "overview"))
                seen_sections.add(section)
                if (
                    quiz_key not in attempts_per_quiz
                    and rng.random() < study_propensity
                ):
                    size = int(rng.integers(1, len(quiz_kcs) + 1))
                    chosen = set(
                        rng.choice(len(quiz_kcs), size=size, replace=False).tolist()
                    )
                    views += [
                        view(lessons[kc], "lesson", kc)
                        for index, kc in enumerate(quiz_kcs)
                        if index in chosen and kc in lessons
                    ]
            entries = quiz["entries"]
            if sample_range is not None:
                size = min(
                    len(entries),
                    int(rng.integers(sample_range[0], sample_range[1] + 1)),
                )
                entries = [
                    entries[i]
                    for i in rng.choice(len(entries), size=size, replace=False)
                ]
            attempts_per_quiz[quiz_key] = attempts_per_quiz.get(quiz_key, 0) + 1
            if views:
                clock += 30
            attempt = {
                "quiz_id": quiz_key,
                "attempt_number": attempts_per_quiz[quiz_key],
                "start": clock,
                "revision": is_revision,
                "views_before": views,
                "review_at": None,
                "answers": [],
            }
            right, kc_right, kc_total = 0, {}, {}
            for entry in entries:
                kc_id, entry_id = str(entry["kc_id"]), str(entry["entry_id"])
                seconds = int(np.clip(rng.lognormal(np.log(25.0), 0.6), 3, 600))
                clock += seconds
                decay(kc_id, clock)
                logit = (
                    ability
                    + kc_offset[kc_id]
                    + gain[kc_id]
                    - kc_difficulty[kc_id]
                    - item_difficulty[entry_id]
                )
                p_right = GUESS_FLOOR + (1.0 - GUESS_FLOOR) / (
                    1.0 + np.exp(-1.2 * logit)
                )
                correct = int(rng.random() < p_right)
                partial = bool(rng.random() < 0.15)
                right += correct
                kc_right[kc_id] = kc_right.get(kc_id, 0) + correct
                kc_total[kc_id] = kc_total.get(kc_id, 0) + 1
                gain[kc_id] += learn_rate / (1.0 + 0.3 * practice[kc_id])
                practice[kc_id] += 1
                probabilities.append(float(p_right))
                outcomes.append(correct)
                attempt["answers"].append(
                    {
                        "entry_id": entry["entry_id"],
                        "kc_id": kc_id,
                        "correct": correct,
                        # The generator's P(correct): the oracle score of this answer.
                        "p_correct": round(float(p_right), 10),
                        "partial": partial and not correct,
                        "time": clock,
                        "seconds": seconds,
                    }
                )
            clock += 5
            attempt["finish"] = clock
            learner["attempts"].append(attempt)
            needed = _pass_fraction(quiz, pass_fraction)
            passed = right / len(entries) >= needed
            if use_pages:
                if rng.random() < review_propensity:
                    clock += int(rng.integers(20, 300))
                    attempt["review_at"] = clock
                    counts["reviews"] += 1
                if not passed and rng.random() < revise_propensity:
                    weak = [
                        kc for kc in kc_total if kc_right[kc] / kc_total[kc] < needed
                    ]
                    revision = (step, weak)
            if step == progress and passed and progress < len(quizzes) - 1:
                progress += 1

    manifest = {
        "simulated": True,
        "warning": (
            "Simulated learners. Results describe this generator, not real "
            "learners, and must not be reported as validity evidence."
        ),
        "generator": "item-response model with practice gains and forgetting (not BKT)",
        "seed": seed,
        "start_unix": int(start_unix),
        # Everything needed to regenerate this plan exactly (moodle_setup annotate-plan).
        "parameters": {
            "n_learners": n_learners,
            "inactive_share": inactive_share,
            "session_scale": session_scale,
            "sample_range": list(sample_range) if sample_range else None,
            "lesson_gain": lesson_gain,
            "pass_fraction": pass_fraction,
        },
        "learners": len(plan),
        "learners_with_answers": sum(1 for learner in plan if learner["attempts"]),
        "quiz_attempts": sum(len(learner["attempts"]) for learner in plan),
        "answer_events": len(outcomes),
        "overall_accuracy": round(float(np.mean(outcomes)), 4) if outcomes else None,
        "ceiling_auc": ceiling_auc(probabilities, outcomes),
        "pass_fraction_default": pass_fraction,
        "page_behaviour": (
            {
                **counts,
                "lesson_gain": lesson_gain,
                "assumption": (
                    "Reading a KC lesson adds lesson_gain x learn_rate to that KC's "
                    "practice gain. This effect is a generator assumption."
                ),
            }
            if use_pages
            else None
        ),
    }
    return plan, manifest



def simulate_unit_plan(
    quizzes,
    items,
    n_learners=300,
    seed=7,
    start_unix=DEFAULT_START_UNIX,
    inactive_share=0.05,
    session_scale=3.5,
    lessons=None,
    overviews=None,
    lesson_gain=DEFAULT_LESSON_GAIN,
    pass_fraction=DEFAULT_PASS_FRACTION,
    personas=DEMO_PERSONAS,
):
    """Simulated learners for a course with quiz roles (moodle_setup layout kc).

    The answer model is the one of ``simulate_plan`` (ability, KC and item
    difficulty, practice gain with diminishing returns, forgetting, lesson
    gain), except that difficulties follow the authored labels: an item's
    difficulty is ``DIFFICULTY_OFFSET[label] + N(0, ITEM_NOISE_SD)`` and a KC's
    ``CEFR_OFFSET[level] + N(0, KC_NOISE_SD)``. That labelled hard items are
    answered less often is therefore built in, not a finding.

    Navigation follows the unit sequence. A learner starts in a random unit
    and, session by session:

    * on entering a unit views its overview and takes its placement quiz (or
      check-in) once;
    * per KC: if every placement answer on it was right, goes straight to the
      check with probability ``P_FOLLOW_PLACEMENT``; otherwise
      reads the lesson (``study_propensity``) before the first check,
      takes 0-``MAX_PRACTICE_ATTEMPTS`` practice attempts, then the check;
      after a pass moves to the next KC, after a fail retries in a later
      session (revising the lesson first with ``revise_propensity``), and
      moves on after ``MAX_CHECK_ATTEMPTS_SIM`` failed checks in a row;
    * after the last KC of a unit takes its review quiz (``P_REVIEW_QUIZ``);
    * sometimes spends a session practising an earlier checked KC (``P_BACK``);
    * after a check with every answer right sometimes tries the KC's
      challenge quiz (``P_CHALLENGE``).

    Random slots draw distinct candidate questions within an attempt (the
    plan records the choice per slot, and the injector forces it). Placement
    and check-in answers give the usual practice gain (generator assumption).

    The first ``len(personas)`` learners are the demo personas
    (``DEMO_PERSONAS``): fixed ability, entry unit, number of sessions and
    study habits, never inactive; the manifest lists them by learner id.

    Returns ``(plan, manifest)`` like ``simulate_plan``; each attempt also has
    ``role`` and ``slots`` (``[{"slot", "entry_id"}]`` for random slots).
    """
    units, challenges = _unit_structure(quizzes)
    if not units:
        raise ValueError("The course has no check quiz with KC-mapped questions to simulate")
    lessons = {str(kc): int(cmid) for kc, cmid in (lessons or {}).items()}
    overviews = {str(section): int(cmid) for section, cmid in (overviews or {}).items()}
    items = {str(entry): info for entry, info in (items or {}).items()}
    rng = np.random.default_rng(seed)

    kc_ids = sorted({kc for quiz in quizzes for kc in _quiz_kcs(quiz)})
    entry_ids = sorted(
        {str(e["entry_id"]) for quiz in quizzes for e in quiz.get("entries", [])}
        | {str(c) for quiz in quizzes for s in quiz.get("random_slots", []) for c in s["candidates"]}
    )
    cefr_of = {}
    for entry_id in entry_ids:
        info = items.get(entry_id) or {}
        if info.get("cefr") and info.get("kc_id"):
            cefr_of.setdefault(str(info["kc_id"]), str(info["cefr"]).upper())
    kc_difficulty = dict(zip(
        kc_ids,
        [CEFR_OFFSET.get(cefr_of.get(kc), 0.0) for kc in kc_ids]
        + rng.normal(0.0, KC_NOISE_SD, len(kc_ids)),
    ))
    item_difficulty = dict(zip(
        entry_ids,
        [DIFFICULTY_OFFSET.get(str((items.get(e) or {}).get("difficulty", "")), 0.0) for e in entry_ids]
        + rng.normal(0.0, ITEM_NOISE_SD, len(entry_ids)),
    ))
    counts = dict.fromkeys(
        ("lesson_views", "overview_views", "revisions", "reviews", "moved_on_after_failed_checks",
         "skipped_to_check"), 0
    )
    attempts_by_role = {}

    plan, probabilities, outcomes = [], [], []
    for number in range(1, n_learners + 1):
        # Every trait is drawn before the inactivity check, so one learner's
        # inactivity never shifts another's random stream.
        enrol = int(start_unix + rng.integers(0, 14 * DAY))
        ability = rng.normal(0.0, 1.0)
        learn_rate = rng.lognormal(np.log(0.35), 0.4)
        half_life_days = rng.lognormal(np.log(30.0), 0.5)
        kc_offset = dict(zip(kc_ids, rng.normal(0.0, 0.5, len(kc_ids))))
        n_sessions = 1 + rng.poisson(rng.gamma(2.0, session_scale))
        entry_unit = int(rng.integers(0, len(units)))
        study_propensity = rng.beta(2.0, 3.0)
        revise_propensity = rng.beta(2.0, 2.0)
        review_propensity = rng.beta(1.5, 4.0)
        practice_propensity = rng.beta(2.0, 2.0)
        persona = personas[number - 1] if number <= len(personas) else None
        if persona is not None:
            ability = persona["ability"]
            entry_unit = persona["entry_unit"] % len(units)
            n_sessions = persona["sessions"]
            study_propensity = persona["study"]
            revise_propensity = persona["revise"]
        learner = {
            "number": number,
            "learner_id": f"sim-{number:04d}",
            "enrol_start": enrol,
            "attempts": [],
        }
        plan.append(learner)
        if persona is not None:
            learner["persona"] = persona["name"]
        if rng.random() < inactive_share and persona is None:
            continue

        gain = dict.fromkeys(kc_ids, 0.0)
        practice = dict.fromkeys(kc_ids, 0)
        last_seen, attempts_per_quiz, failed_in_a_row = {}, {}, {}
        seen_sections, checked, passed_checks = set(), [], set()
        placed_out = set()  # KCs with every placement answer right
        state = {"clock": enrol, "unit": entry_unit, "kc": 0, "revision": None}

        def decay(kc_id, now):
            if kc_id in last_seen:
                elapsed_days = (now - last_seen[kc_id]) / DAY
                gain[kc_id] *= 0.5 ** (elapsed_days / half_life_days)
            last_seen[kc_id] = now

        def view(cmid, kind, kc_id=None):
            entry = {"cmid": cmid, "kind": kind, "kc_id": kc_id, "time": state["clock"]}
            seconds = (
                40 if kind == "overview"
                else int(np.clip(rng.lognormal(np.log(150.0), 0.5), 20, 900))
            )
            state["clock"] += seconds
            if kc_id is not None:
                decay(kc_id, state["clock"])
                gain[kc_id] += lesson_gain * learn_rate
                counts["lesson_views"] += 1
            else:
                counts["overview_views"] += 1
            return entry

        def take(quiz, views, revision=False):
            """One attempt; returns its share of right answers."""
            quiz_key = quiz["quiz_id"]
            attempts_per_quiz[quiz_key] = attempts_per_quiz.get(quiz_key, 0) + 1
            role = quiz.get("role") or "check"
            attempts_by_role[role] = attempts_by_role.get(role, 0) + 1
            if views:
                state["clock"] += 30
            attempt = {
                "quiz_id": quiz_key,
                "attempt_number": attempts_per_quiz[quiz_key],
                "role": role,
                "start": state["clock"],
                "revision": revision,
                "views_before": list(views),
                "review_at": None,
                "slots": [],
                "answers": [],
            }
            entries = list(quiz.get("entries", []))
            used = set()
            for slot in quiz.get("random_slots", []):
                candidates = [c for c in slot["candidates"] if str(c) not in used]
                if not candidates:
                    raise ValueError(
                        f"Quiz {quiz_key} slot {slot['slot']}: no unused candidate question"
                    )
                chosen = candidates[int(rng.integers(0, len(candidates)))]
                used.add(str(chosen))
                attempt["slots"].append({"slot": slot["slot"], "entry_id": chosen})
                entries.append({"entry_id": chosen, "kc_id": slot["kc_id"]})
            right = 0
            for entry in entries:
                kc_id, entry_id = str(entry["kc_id"]), str(entry["entry_id"])
                seconds = int(np.clip(rng.lognormal(np.log(25.0), 0.6), 3, 600))
                state["clock"] += seconds
                decay(kc_id, state["clock"])
                logit = (
                    ability + kc_offset[kc_id] + gain[kc_id]
                    - kc_difficulty[kc_id] - item_difficulty[entry_id]
                )
                p_right = GUESS_FLOOR + (1.0 - GUESS_FLOOR) / (1.0 + np.exp(-1.2 * logit))
                correct = int(rng.random() < p_right)
                partial = bool(rng.random() < 0.15)
                right += correct
                gain[kc_id] += learn_rate / (1.0 + 0.3 * practice[kc_id])
                practice[kc_id] += 1
                probabilities.append(float(p_right))
                outcomes.append(correct)
                attempt["answers"].append(
                    {
                        "entry_id": entry["entry_id"],
                        "kc_id": kc_id,
                        "correct": correct,
                        "p_correct": round(float(p_right), 10),
                        "partial": partial and not correct,
                        "time": state["clock"],
                        "seconds": seconds,
                    }
                )
            state["clock"] += 5
            attempt["finish"] = state["clock"]
            if rng.random() < review_propensity:
                state["clock"] += int(rng.integers(20, 300))
                attempt["review_at"] = state["clock"]
                counts["reviews"] += 1
            learner["attempts"].append(attempt)
            if role == "placement":
                by_kc = {}
                for answer in attempt["answers"]:
                    by_kc.setdefault(answer["kc_id"], []).append(answer["correct"])
                placed_out.update(
                    kc for kc, marks in by_kc.items() if len(marks) >= 2 and all(marks)
                )
            return right / len(entries) if entries else 0.0

        def pause():
            state["clock"] += int(rng.integers(60, 300))

        def check_block(kc_id, practice_quiz, check, views, unit):
            """Lesson, practice and the check of one KC; returns nothing."""
            first = check["quiz_id"] not in attempts_per_quiz
            if first and kc_id in placed_out and rng.random() < P_FOLLOW_PLACEMENT:
                counts["skipped_to_check"] += 1
                first = False  # no lesson, no practice: straight to the check
            if first and kc_id in lessons and rng.random() < study_propensity:
                views.append(view(lessons[kc_id], "lesson", kc_id))
            n_practice = (
                int(rng.binomial(MAX_PRACTICE_ATTEMPTS, practice_propensity))
                if first and practice_quiz is not None else 0
            )
            for _ in range(n_practice):
                take(practice_quiz, views)
                views.clear()
                pause()
            share = take(check, views)
            views.clear()
            needed = _pass_fraction(check, pass_fraction)
            if share >= needed:
                passed_checks.add(check["quiz_id"])
                failed_in_a_row[check["quiz_id"]] = 0
                checked.append(kc_id)
                state["kc"] += 1
                challenge = challenges.get(kc_id)
                if challenge is not None and share >= 1.0 and rng.random() < P_CHALLENGE:
                    pause()
                    take(challenge, [])
                return
            failed_in_a_row[check["quiz_id"]] = failed_in_a_row.get(check["quiz_id"], 0) + 1
            if failed_in_a_row[check["quiz_id"]] >= MAX_CHECK_ATTEMPTS_SIM:
                counts["moved_on_after_failed_checks"] += 1
                state["kc"] += 1
            elif rng.random() < revise_propensity:
                state["revision"] = (kc_id, check)

        for _ in range(n_sessions):
            state["clock"] += int(rng.exponential(2.0 * DAY)) + 600
            views = []
            if state["revision"] is not None:
                kc_id, check = state["revision"]
                state["revision"] = None
                counts["revisions"] += 1
                if kc_id in lessons:
                    views.append(view(lessons[kc_id], "lesson", kc_id))
                share = take(check, views, revision=True)
                needed = _pass_fraction(check, pass_fraction)
                if share >= needed:
                    passed_checks.add(check["quiz_id"])
                    failed_in_a_row[check["quiz_id"]] = 0
                    checked.append(kc_id)
                    state["kc"] += 1
                else:
                    failed_in_a_row[check["quiz_id"]] += 1
                    if failed_in_a_row[check["quiz_id"]] >= MAX_CHECK_ATTEMPTS_SIM:
                        counts["moved_on_after_failed_checks"] += 1
                        state["kc"] += 1
                continue
            if checked and rng.random() < P_BACK:
                kc_id = checked[int(rng.integers(0, len(checked)))]
                earlier = next(
                    (block[1] for unit in units for block in unit["kcs"] if block[0] == kc_id),
                    None,
                )
                if earlier is not None:
                    take(earlier, [])
                    continue
            for _guard in range(2 * len(units) + 1):
                unit = units[state["unit"] % len(units)]
                section = str(unit["section"])
                if section not in seen_sections:
                    seen_sections.add(section)
                    if section in overviews:
                        views.append(view(overviews[section], "overview"))
                entry = unit["entry"]
                if entry is not None and entry["quiz_id"] not in attempts_per_quiz:
                    take(entry, views)
                    views.clear()
                    break
                while (
                    state["kc"] < len(unit["kcs"])
                    and unit["kcs"][state["kc"]][2]["quiz_id"] in passed_checks
                ):
                    state["kc"] += 1
                if state["kc"] < len(unit["kcs"]):
                    kc_id, practice_quiz, check = unit["kcs"][state["kc"]]
                    check_block(kc_id, practice_quiz, check, views, unit)
                    break
                # The unit is finished: maybe its review, then the next unit.
                state["unit"] += 1
                state["kc"] = 0
                review = unit["review"]
                if review is not None and rng.random() < P_REVIEW_QUIZ:
                    take(review, views)
                    views.clear()
                    break

    align_personas(plan, personas)

    manifest = {
        "simulated": True,
        "warning": (
            "Simulated learners. Results describe this generator, not real "
            "learners, and must not be reported as validity evidence."
        ),
        "generator": "item-response model with practice gains and forgetting (not BKT)",
        "navigation": "unit_sequence",
        "seed": seed,
        "start_unix": int(start_unix),
        "parameters": {
            "n_learners": n_learners,
            "inactive_share": inactive_share,
            "session_scale": session_scale,
            "sample_range": None,
            "lesson_gain": lesson_gain,
            "pass_fraction": pass_fraction,
        },
        "navigation_assumptions": {
            "max_check_attempts": MAX_CHECK_ATTEMPTS_SIM,
            "max_practice_attempts": MAX_PRACTICE_ATTEMPTS,
            "p_review_quiz": P_REVIEW_QUIZ,
            "p_back": P_BACK,
            "p_challenge": P_CHALLENGE,
            "p_follow_placement": P_FOLLOW_PLACEMENT,
            "difficulty_offset": DIFFICULTY_OFFSET,
            "item_noise_sd": ITEM_NOISE_SD,
            "cefr_offset": CEFR_OFFSET,
            "kc_noise_sd": KC_NOISE_SD,
            "note": (
                "Authored difficulty and CEFR labels set the drawn difficulties, "
                "so their effect on simulated accuracy is built in. Placement "
                "and check-in answers give the usual practice gain."
            ),
        },
        "personas": {
            learner["learner_id"]: learner["persona"] for learner in plan if "persona" in learner
        },
        "learners": len(plan),
        "learners_with_answers": sum(1 for learner in plan if learner["attempts"]),
        "quiz_attempts": sum(len(learner["attempts"]) for learner in plan),
        "attempts_by_role": dict(sorted(attempts_by_role.items())),
        "answer_events": len(outcomes),
        "overall_accuracy": round(float(np.mean(outcomes)), 4) if outcomes else None,
        "ceiling_auc": ceiling_auc(probabilities, outcomes),
        "pass_fraction_default": pass_fraction,
        "page_behaviour": {
            **counts,
            "lesson_gain": lesson_gain,
            "assumption": (
                "Reading a KC lesson adds lesson_gain x learn_rate to that KC's "
                "practice gain. This effect is a generator assumption."
            ),
        },
    }
    return plan, manifest

