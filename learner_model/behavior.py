"""Moodle learning-behavior summaries derived from collector events."""

import numpy as np
import pandas as pd

from .events import is_learning_event, utc_times

BEHAVIOR_COLUMNS = [
    "learner_id",
    "observation_start",
    "observation_end",
    "session_count",
    "average_session_interval_seconds",
    "average_session_duration_seconds",
    "learning_activity_count",
    "practice_activity_count",
    "review_activity_count",
    "distinct_topics_accessed",
    "revisit_rate",
    "behavior_summary_status",
    "generated_at",
]


def _session_ids(events):
    """Moodle's session ids where the export has them; else a new session
    after 30 minutes without an event. Events without an id are split by time
    too (an all-empty column must not make one session of everything)."""
    given = (
        events["session_id"].astype("string")
        if "session_id" in events.columns
        else pd.Series(pd.NA, index=events.index, dtype="string")
    )
    missing = given.isna()
    if not missing.any():
        return given
    derived = _sessions_by_gap(events[missing])
    return given.where(~missing, derived.reindex(events.index))


def _sessions_by_gap(events):
    ordered = events.sort_values(["learner_id", "timestamp"])
    if isinstance(ordered["timestamp"].dtype, pd.DatetimeTZDtype):
        timestamps = ordered["timestamp"]
    else:
        timestamps = pd.to_datetime(ordered["timestamp"], errors="coerce", utc=True)
    gaps = timestamps.groupby(ordered["learner_id"]).diff().dt.total_seconds()
    starts = gaps.isna() | gaps.gt(1800)
    numbers = starts.groupby(ordered["learner_id"]).cumsum().astype(int)
    return pd.Series(
        ordered["learner_id"].astype(str) + "-session-" + numbers.astype(str),
        index=ordered.index,
    ).reindex(events.index)


def build_behavior(events, activities, generated_at):
    if events.empty:
        return pd.DataFrame(columns=BEHAVIOR_COLUMNS)
    required = {"learner_id", "event_category"}
    missing = required.difference(events.columns)
    if "timestamp" not in events.columns and "timestamp_unix" not in events.columns:
        missing.add("timestamp")
    if missing:
        raise ValueError(
            f"Learning events are missing behavior fields: {sorted(missing)}"
        )

    frame = events.copy()
    frame["timestamp"] = utc_times(frame, "timestamp_unix", "timestamp")
    frame = frame.dropna(subset=["timestamp"])
    if frame.empty:
        return pd.DataFrame(columns=BEHAVIOR_COLUMNS)
    frame["_session_id"] = _session_ids(frame)
    # The topic comes from the catalogue; a topic column already in the
    # events would clash with it in the merge.
    frame = frame.drop(columns=["topic"], errors="ignore")
    if (
        "course_module_id" in frame
        and activities is not None
        and {"course_module_id", "topic"} <= set(activities.columns)
    ):
        lookup = activities[["course_module_id", "topic"]].drop_duplicates(
            "course_module_id"
        )
        frame = frame.merge(lookup, on="course_module_id", how="left")
    else:
        frame["topic"] = pd.NA

    category = frame["event_category"].astype("string")
    frame["_learning"] = is_learning_event(frame).fillna(False).astype("int64")
    frame["_practice"] = (
        category.isin(["quiz_attempt", "question_interaction"])
        .fillna(False)
        .astype("int64")
    )
    frame["_review"] = category.eq("quiz_review").fillna(False).astype("int64")

    base = frame.groupby("learner_id", sort=False).agg(
        observation_start=("timestamp", "min"),
        observation_end=("timestamp", "max"),
        learning_activity_count=("_learning", "sum"),
        practice_activity_count=("_practice", "sum"),
        review_activity_count=("_review", "sum"),
    )

    sessions = (
        frame.groupby(["learner_id", "_session_id"], dropna=False, sort=False)
        .agg(
            session_start=("timestamp", "min"),
            session_end=("timestamp", "max"),
        )
        .reset_index()
        .sort_values(["learner_id", "session_start"], kind="mergesort")
    )
    sessions["_duration"] = (
        sessions["session_end"] - sessions["session_start"]
    ).dt.total_seconds()
    sessions["_interval"] = (
        sessions.groupby("learner_id", sort=False)["session_start"]
        .diff()
        .dt.total_seconds()
    )
    session_stats = sessions.groupby("learner_id", sort=False).agg(
        session_count=("_session_id", "size"),
        average_session_interval_seconds=("_interval", "mean"),
        average_session_duration_seconds=("_duration", "mean"),
    )

    # A topic is revisited when the learner comes back to it in a later
    # session. Several views within one visit (overview, lesson, quiz)
    # are one visit, not a revisit.
    topics = frame.dropna(subset=["topic"])
    if topics.empty:
        topic_counts = pd.Series(dtype="int64")
        revisited = pd.Series(dtype="int64")
    else:
        topic_counts = topics.groupby("learner_id", sort=False)["topic"].nunique()
        learning_topics = topics[topics["_learning"].eq(1)]
        if learning_topics.empty:
            revisited = pd.Series(dtype="int64")
        else:
            revisited = (
                learning_topics.groupby(["learner_id", "topic"], sort=False)[
                    "_session_id"
                ]
                .nunique()
                .gt(1)
                .groupby(level=0, sort=False)
                .sum()
            )

    distinct_topics = base.index.map(topic_counts).fillna(0).to_numpy(dtype=np.int64)
    revisit_counts = base.index.map(revisited).fillna(0).to_numpy(dtype=np.float64)
    revisit_rate = np.where(
        distinct_topics > 0,
        revisit_counts / np.where(distinct_topics > 0, distinct_topics, 1),
        np.nan,
    )

    aligned_sessions = session_stats.reindex(base.index)
    result = pd.DataFrame(
        {
            "learner_id": [str(lid) for lid in base.index],
            "observation_start": [ts.isoformat() for ts in base["observation_start"]],
            "observation_end": [ts.isoformat() for ts in base["observation_end"]],
            "session_count": aligned_sessions["session_count"].to_numpy(dtype=np.int64),
            "average_session_interval_seconds": aligned_sessions[
                "average_session_interval_seconds"
            ].to_numpy(dtype=np.float64),
            "average_session_duration_seconds": aligned_sessions[
                "average_session_duration_seconds"
            ].to_numpy(dtype=np.float64),
            "learning_activity_count": base["learning_activity_count"].to_numpy(
                dtype=np.int64
            ),
            "practice_activity_count": base["practice_activity_count"].to_numpy(
                dtype=np.int64
            ),
            "review_activity_count": base["review_activity_count"].to_numpy(
                dtype=np.int64
            ),
            "distinct_topics_accessed": distinct_topics,
            "revisit_rate": revisit_rate,
            "behavior_summary_status": "available",
            "generated_at": generated_at,
        },
        columns=BEHAVIOR_COLUMNS,
    )
    return result
