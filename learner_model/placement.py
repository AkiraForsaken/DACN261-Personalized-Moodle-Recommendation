"""Placement result per learner and KC (``learner_placement.csv``).

In layout kc every unit opens with a placement quiz (quiz role ``placement``,
course-module ID number ``PLACEMENT-U<n>``): one attempt before the unit's
lessons, with one medium and one hard question per KC of the unit. Its answers
are ordinary graded answers, so the knowledge engine already counts them as
evidence on the KCs they test. This component regroups the same answers per
KC so the recommender can say which KCs the learner may skip and why
("2 of 2 placement questions right").

One row per learner and KC a placement quiz asked about:

    learner_id, placement_module_id, unit_section, unit_topic, kc_id,
    answered, correct, placement_level, finished_at_unix

``placement_level``:
    proficient   at least ``MIN_ANSWERS_PROFICIENT`` answers, all right
    partial      some right, not all
    not_shown    none right

Only the learner's first attempt of each placement quiz counts, and only
answers strictly before the cutoff (the collector's policy). The levels are
display and routing categories over two answers, not mastery estimates. A
course without placement quizzes gives an empty table.
"""

import pandas as pd

PLACEMENT_ROLE = "placement"
MIN_ANSWERS_PROFICIENT = 2
LEVEL_PROFICIENT, LEVEL_PARTIAL, LEVEL_NOT_SHOWN = "proficient", "partial", "not_shown"
PLACEMENT_LEVELS = (LEVEL_PROFICIENT, LEVEL_PARTIAL, LEVEL_NOT_SHOWN)
COLUMNS = [
    "learner_id",
    "placement_module_id",
    "unit_section",
    "unit_topic",
    "kc_id",
    "answered",
    "correct",
    "placement_level",
    "finished_at_unix",
]


REQUIRED_ANSWER_COLUMNS = {
    "learner_id", "kc_id", "quiz_id", "timestamp", "correct", "quiz_attempt_id",
}


def _empty():
    return pd.DataFrame(columns=COLUMNS)


def placement_quizzes(activities):
    """``{quiz instance id: (course-module id, section, topic)}`` of the
    course's placement quizzes."""
    if activities is None or activities.empty or "quiz_role" not in activities:
        return {}
    rows = activities[
        activities["activity_type"].astype(str).eq("quiz")
        & activities["quiz_role"].fillna("").astype(str).eq(PLACEMENT_ROLE)
    ]
    rows = rows.dropna(subset=["activity_id", "course_module_id", "section_number"])
    return {
        int(quiz_id): (int(module_id), int(section), "" if pd.isna(topic) else str(topic))
        for quiz_id, module_id, section, topic in zip(
            rows["activity_id"], rows["course_module_id"], rows["section_number"], rows["topic"]
        )
    }


def placement_level(answered, correct):
    if answered >= MIN_ANSWERS_PROFICIENT and correct == answered:
        return LEVEL_PROFICIENT
    return LEVEL_PARTIAL if correct > 0 else LEVEL_NOT_SHOWN


def build_placement(answers, activities, as_of_unix=None):
    """Placement answers grouped by learner and KC (see the module docstring)."""
    quizzes = placement_quizzes(activities)
    if not quizzes or answers is None or answers.empty:
        return _empty()
    missing = sorted(REQUIRED_ANSWER_COLUMNS - set(answers.columns))
    if missing:
        raise ValueError(f"Answer events lack the columns placement needs: {missing}")
    frame = answers.assign(
        quiz_id=pd.to_numeric(answers["quiz_id"], errors="coerce"),
        timestamp=pd.to_numeric(answers["timestamp"], errors="coerce"),
        correct=pd.to_numeric(answers["correct"], errors="coerce"),
        quiz_attempt_id=pd.to_numeric(answers["quiz_attempt_id"], errors="coerce"),
    )
    # An answer without a KC (unmapped question), a time, an attempt or a
    # grade says nothing about a KC's placement: left out, not counted wrong.
    frame = frame.dropna(
        subset=["learner_id", "kc_id", "quiz_id", "timestamp", "correct", "quiz_attempt_id"]
    )
    frame = frame[frame["kc_id"].astype(str).str.strip().ne("")]
    frame = frame[frame["quiz_id"].isin(list(quizzes))]
    if as_of_unix is not None:
        frame = frame[frame["timestamp"] < float(as_of_unix)]
    if frame.empty:
        return _empty()
    # The first attempt of each placement quiz per learner.
    first = frame.groupby(["learner_id", "quiz_id"])["quiz_attempt_id"].transform("min")
    frame = frame[frame["quiz_attempt_id"].eq(first)]
    frame = frame.assign(
        learner_id=frame["learner_id"].astype(str),
        kc_id=frame["kc_id"].astype(str),
        placement_module_id=frame["quiz_id"].map(lambda quiz: quizzes[int(quiz)][0]),
        unit_section=frame["quiz_id"].map(lambda quiz: quizzes[int(quiz)][1]),
        unit_topic=frame["quiz_id"].map(lambda quiz: quizzes[int(quiz)][2]),
    )
    grouped = (
        frame.groupby(
            ["learner_id", "placement_module_id", "unit_section", "unit_topic", "kc_id"],
            as_index=False,
        )
        .agg(
            answered=("correct", "size"),
            correct=("correct", "sum"),
            finished_at_unix=("timestamp", "max"),
        )
        .sort_values(["learner_id", "unit_section", "kc_id"], kind="mergesort")
    )
    grouped["correct"] = grouped["correct"].astype(int)
    grouped["finished_at_unix"] = grouped["finished_at_unix"].astype(int)
    grouped["placement_level"] = [
        placement_level(int(n), int(c)) for n, c in zip(grouped["answered"], grouped["correct"])
    ]
    return grouped[COLUMNS].reset_index(drop=True)
