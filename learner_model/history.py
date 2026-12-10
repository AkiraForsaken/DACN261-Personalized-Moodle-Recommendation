"""Compact chronological and aggregate Moodle learning-history summaries."""

import pandas as pd

from .events import is_learning_event, utc_times

HISTORY_COLUMNS = [
    "learner_id",
    "first_activity_at",
    "last_activity_at",
    "total_learning_events",
    "total_quiz_attempts",
    "total_completed_activities",
    "distinct_topics_accessed",
    "historical_learning_days",
    "historical_session_count",
    "latest_activity_type",
    "history_status",
    "generated_at",
]


def build_history(events, quizzes, completions, activities, generated_at):
    learner_ids = set()
    for frame in (events, quizzes, completions):
        if not frame.empty and "learner_id" in frame:
            learner_ids.update(frame["learner_id"].dropna().astype(str))
    if not learner_ids:
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    topic_lookup = (
        activities[["course_module_id", "topic"]].drop_duplicates("course_module_id")
        if {"course_module_id", "topic"}.issubset(activities.columns)
        else pd.DataFrame(columns=["course_module_id", "topic"])
    )
    mapped_events = events.copy()
    if not mapped_events.empty and "course_module_id" in mapped_events:
        mapped_events = mapped_events.merge(topic_lookup, on="course_module_id", how="left")
    if not mapped_events.empty:
        mapped_events["_timestamp_utc"] = utc_times(mapped_events, "timestamp_unix", "timestamp")
    # None (unknown) when the collector did not record sessions at all,
    # rather than a misleading 0.
    sessions_recorded = "session_id" in mapped_events.columns
    events_of = _by_learner(mapped_events)
    quizzes_of = _by_learner(quizzes)
    completions_of = _by_learner(completions)

    rows = []
    for learner_id in sorted(learner_ids):
        event_group = events_of(learner_id)
        quiz_group = quizzes_of(learner_id)
        completion_group = completions_of(learner_id)

        # (time, kind) of every dated observation; a stable sort keeps events
        # before quizzes before completions at equal times.
        timeline = []
        if not event_group.empty:
            kinds = (
                [str(value) for value in event_group["event_category"]]
                if "event_category" in event_group
                else ["event"] * len(event_group)
            )
            timeline += [
                (ts, kind)
                for ts, kind in zip(event_group["_timestamp_utc"], kinds)
                if pd.notna(ts)
            ]
        if not quiz_group.empty and ("finish_time_unix" in quiz_group or "finish_time" in quiz_group):
            times = utc_times(quiz_group, "finish_time_unix", "finish_time").dropna()
            timeline += [(ts, "quiz_attempt") for ts in times]
        if not completion_group.empty and (
            "time_modified_unix" in completion_group or "time_modified" in completion_group
        ):
            times = utc_times(completion_group, "time_modified_unix", "time_modified").dropna()
            timeline += [(ts, "completion") for ts in times]
        timeline.sort(key=lambda item: item[0])

        has_categories = (
            "event_category" in event_group and event_group["event_category"].notna().any()
        )
        latest_type = timeline[-1][1] if timeline else None
        if latest_type is None and not completion_group.empty:
            latest_type = "completion"
        completed_count = None
        if not completion_group.empty and {"completion_state", "course_module_id"}.issubset(
            completion_group.columns
        ):
            complete = pd.to_numeric(completion_group["completion_state"], errors="coerce").isin([1, 2])
            completed_count = int(completion_group.loc[complete, "course_module_id"].nunique())
        rows.append(
            {
                "learner_id": learner_id,
                "first_activity_at": timeline[0][0].isoformat() if timeline else None,
                "last_activity_at": timeline[-1][0].isoformat() if timeline else None,
                "total_learning_events": int(is_learning_event(event_group).sum()),
                "total_quiz_attempts": len(quiz_group),
                "total_completed_activities": completed_count,
                "distinct_topics_accessed": (
                    int(event_group["topic"].nunique()) if "topic" in event_group else 0
                ),
                "historical_learning_days": len({ts.date() for ts, _ in timeline}),
                "historical_session_count": (
                    int(event_group["session_id"].nunique()) if sessions_recorded else None
                ),
                "latest_activity_type": latest_type,
                "history_status": (
                    "available"
                    if has_categories or len(quiz_group) or not completion_group.empty
                    else "no_observations"
                ),
                "generated_at": generated_at,
            }
        )
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def _by_learner(frame):
    """learner_id (text) -> that learner's rows (an empty frame if none)."""
    if frame.empty or "learner_id" not in frame:
        return lambda learner_id: frame.iloc[0:0]
    groups = dict(tuple(frame.groupby(frame["learner_id"].astype(str), sort=False)))
    empty = frame.iloc[0:0]
    return lambda learner_id: groups.get(learner_id, empty)
