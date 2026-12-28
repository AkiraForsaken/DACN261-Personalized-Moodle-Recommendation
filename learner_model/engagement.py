"""Moodle participation and completion summaries."""

import numpy as np
import pandas as pd

from .events import LEARNING_CATEGORIES, is_learning_event, utc_times

ENGAGEMENT_COLUMNS = [
    "learner_id",
    "active_session_count",
    "total_learning_events",
    "total_activity_views",
    "estimated_learning_time_seconds",
    "completed_activity_count",
    "topic_completion_rate",
    "course_progress",
    "last_active_at",
    "days_since_last_activity",
    "observation_start",
    "observation_end",
    "engagement_status",
    "generated_at",
]


def build_engagement(
    events,
    quizzes,
    completions,
    activities,
    generated_at,
    as_of=None,
    completion_tracking_available=True,
):
    if not completions.empty and "learner_id" in completions.columns:
        completions = completions.copy()
        completions["learner_id"] = completions["learner_id"].astype(str)

    learner_ids = set()
    for frame in (events, quizzes, completions):
        if not frame.empty and "learner_id" in frame.columns:
            learner_ids.update(frame["learner_id"].dropna().astype(str))
    if not learner_ids:
        return pd.DataFrame(columns=ENGAGEMENT_COLUMNS)

    event_df = _event_summary(events)
    quiz_df = _quiz_summary(quizzes)
    trackable = activities
    if "completion_tracking" in trackable:
        trackable = trackable[
            pd.to_numeric(trackable["completion_tracking"], errors="coerce").gt(0)
        ]
    course_trackable_count = (
        int(trackable["course_module_id"].nunique())
        if "course_module_id" in trackable and "completion_tracking" in trackable
        else 0
    )
    completion_df = (
        _completion_summary(completions, trackable)
        if completion_tracking_available
        else pd.DataFrame(
            columns=["completed_activity_count", "observed_trackable_activity_count"]
        )
    )

    ordered_ids = sorted(learner_ids)
    index = pd.Index(ordered_ids, name="learner_id")
    has_events = index.isin(event_df.index) if not event_df.empty else np.zeros(len(index), dtype=bool)
    has_quizzes = index.isin(quiz_df.index) if not quiz_df.empty else np.zeros(len(index), dtype=bool)
    has_completions = (
        index.isin(completion_df.index)
        if not completion_df.empty
        else np.zeros(len(index), dtype=bool)
    )
    has_data = has_events | has_quizzes | has_completions

    aligned_events = event_df.reindex(index)
    aligned_quizzes = quiz_df.reindex(index)
    aligned_completions = completion_df.reindex(index)

    has_session_col = not events.empty and "session_id" in events
    if has_session_col:
        active_sessions = (
            aligned_events["active_session_count"].fillna(0).to_numpy(dtype=np.int64)
        )
    else:
        # Original semantics: learners with events get None when session_id is
        # absent; learners without events default to 0.
        raw_sessions = pd.Series(0.0, index=index, dtype=np.float64)
        raw_sessions.loc[has_events] = np.nan
        active_sessions = raw_sessions.to_numpy(dtype=np.float64)

    total_learning = (
        aligned_events["total_learning_events"].fillna(0).to_numpy(dtype=np.int64)
    )
    total_views = (
        aligned_events["total_activity_views"].fillna(0).to_numpy(dtype=np.int64)
    )
    event_time = (
        aligned_events["estimated_learning_time_seconds"]
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    quiz_time = (
        aligned_quizzes["quiz_duration_seconds"].fillna(0).to_numpy(dtype=np.int64)
    )
    total_time = event_time + quiz_time

    ev_first = aligned_events["first_ts"]
    ev_last = aligned_events["last_ts"]
    q_first = aligned_quizzes["q_first"]
    q_last = aligned_quizzes["q_last"]
    first_ts = ev_first.where(ev_first.notna(), q_first)
    both_first = ev_first.notna() & q_first.notna()
    if both_first.any():
        first_ts = first_ts.where(~both_first | (ev_first <= q_first), q_first)
    last_ts = ev_last.where(ev_last.notna(), q_last)
    both_last = ev_last.notna() & q_last.notna()
    if both_last.any():
        last_ts = last_ts.where(~both_last | (ev_last >= q_last), q_last)

    obs_start = [None if pd.isna(ts) else ts.isoformat() for ts in first_ts]
    obs_end = [None if pd.isna(ts) else ts.isoformat() for ts in last_ts]

    cutoff_series = _cutoff_series(index, generated_at if as_of is None else as_of)
    valid_days = last_ts.notna() & cutoff_series.notna()
    days_since = np.full(len(index), np.nan, dtype=np.float64)
    if valid_days.any():
        delta_days = (
            (cutoff_series[valid_days] - last_ts[valid_days]).dt.total_seconds()
            / 86400.0
        )
        days_since[valid_days.to_numpy()] = np.maximum(0.0, delta_days.to_numpy(dtype=np.float64))

    completed_col = aligned_completions["completed_activity_count"].to_numpy(dtype=np.float64)
    tracked_col = aligned_completions["observed_trackable_activity_count"].fillna(0).to_numpy(dtype=np.float64)
    topic_rate = np.where(
        tracked_col > 0,
        completed_col / np.where(tracked_col > 0, tracked_col, 1.0),
        np.nan,
    )
    if course_trackable_count:
        course_progress = np.where(
            has_completions, completed_col / float(course_trackable_count), np.nan
        )
    else:
        course_progress = np.full(len(index), np.nan, dtype=np.float64)

    status = np.select(
        [has_data & completion_tracking_available, has_data],
        ["available", "partial"],
        default="unavailable",
    )

    return pd.DataFrame(
        {
            "learner_id": ordered_ids,
            "active_session_count": active_sessions,
            "total_learning_events": total_learning,
            "total_activity_views": total_views,
            "estimated_learning_time_seconds": total_time,
            "completed_activity_count": pd.Series(completed_col, dtype="Int64"),
            "topic_completion_rate": topic_rate,
            "course_progress": course_progress,
            "last_active_at": obs_end,
            "days_since_last_activity": days_since,
            "observation_start": obs_start,
            "observation_end": obs_end,
            "engagement_status": status,
            "generated_at": generated_at,
        },
        columns=ENGAGEMENT_COLUMNS,
    )


def _event_summary(events):
    """DataFrame indexed by str learner_id with event counts, event time, first/last ts."""
    empty_cols = [
        "active_session_count",
        "total_learning_events",
        "total_activity_views",
        "estimated_learning_time_seconds",
        "first_ts",
        "last_ts",
    ]
    if events.empty:
        return pd.DataFrame(columns=empty_cols)
    work = pd.DataFrame(index=events.index)
    work["_lid"] = events["learner_id"].astype(str)
    work["_ts"] = utc_times(events, "timestamp_unix", "timestamp")
    work["_learning"] = is_learning_event(events).fillna(False).astype(np.int64)
    if "event_category" in events:
        categories = events["event_category"].astype("string")
        work["_views"] = categories.eq("content_view").fillna(False).astype(np.int64)
    else:
        work["_views"] = 0
    work["_event_time"] = _estimated_event_time_series(events)
    agg_spec = {
        "total_learning_events": ("_learning", "sum"),
        "total_activity_views": ("_views", "sum"),
        "estimated_learning_time_seconds": ("_event_time", "sum"),
        "first_ts": ("_ts", "min"),
        "last_ts": ("_ts", "max"),
    }
    if "session_id" in events:
        work["session_id"] = events["session_id"]
        agg_spec["active_session_count"] = ("session_id", "nunique")
    grouped = work.groupby("_lid", sort=False).agg(**agg_spec)
    grouped["estimated_learning_time_seconds"] = grouped[
        "estimated_learning_time_seconds"
    ].astype(np.int64)
    if "active_session_count" not in grouped:
        grouped["active_session_count"] = np.nan
    return grouped[empty_cols]


def _quiz_summary(quizzes):
    """DataFrame indexed by str learner_id with quiz duration and min/max finish ts."""
    cols = ["quiz_duration_seconds", "q_first", "q_last"]
    if quizzes.empty:
        return pd.DataFrame(columns=cols)
    has_duration = "duration_seconds" in quizzes
    has_times = "finish_time_unix" in quizzes or "finish_time" in quizzes
    if not has_duration and not has_times:
        return pd.DataFrame(columns=cols)
    work = pd.DataFrame(index=quizzes.index)
    work["_lid"] = quizzes["learner_id"].astype(str)
    if has_duration:
        work["_duration"] = pd.to_numeric(
            quizzes["duration_seconds"], errors="coerce"
        ).fillna(0)
    else:
        work["_duration"] = 0.0
    if has_times:
        work["_ts"] = utc_times(quizzes, "finish_time_unix", "finish_time")
    else:
        work["_ts"] = pd.Series(pd.NaT, index=quizzes.index, dtype="datetime64[ns, UTC]")
    grouped = work.groupby("_lid", sort=False).agg(
        quiz_duration_seconds=("_duration", "sum"),
        q_first=("_ts", "min"),
        q_last=("_ts", "max"),
    )
    if not has_duration:
        # Original _add_quiz_activity only adds learners with at least one
        # valid finish time when duration_seconds is absent.
        grouped = grouped[grouped["q_first"].notna()]
    grouped["quiz_duration_seconds"] = grouped["quiz_duration_seconds"].astype(np.int64)
    return grouped[cols]


def _completion_summary(completions, trackable):
    """DataFrame indexed by str learner_id with completed and observed counts."""
    cols = ["completed_activity_count", "observed_trackable_activity_count"]
    if (
        completions.empty
        or not {"learner_id", "course_module_id", "completion_state"}
        <= set(completions.columns)
        or "course_module_id" not in trackable
    ):
        return pd.DataFrame(columns=cols)
    tracked = completions.merge(
        trackable[["course_module_id"]].drop_duplicates(),
        on="course_module_id",
        how="inner",
    )
    # One row per learner and activity (a duplicate completion row would
    # count an activity twice and push the rate above 1).
    tracked = tracked.drop_duplicates(["learner_id", "course_module_id"], keep="last")
    if tracked.empty:
        return pd.DataFrame(columns=cols)
    tracked["_complete"] = (
        pd.to_numeric(tracked["completion_state"], errors="coerce")
        .isin([1, 2])
        .astype(np.int64)
    )
    return tracked.groupby("learner_id", sort=False).agg(
        completed_activity_count=("_complete", "sum"),
        observed_trackable_activity_count=("course_module_id", "nunique"),
    )[cols]


def _cutoff_series(index, value):
    """Series of UTC cutoff Timestamps aligned to ``index``."""
    if isinstance(value, dict):
        per_learner = {
            str(key): pd.to_datetime(moment, unit="s", utc=True)
            for key, moment in value.items()
        }
        return pd.Series(
            [per_learner.get(lid, pd.NaT) for lid in index], index=index
        ).dt.tz_convert("UTC") if per_learner else pd.Series(
            pd.NaT, index=index, dtype="datetime64[ns, UTC]"
        )
    if isinstance(value, (int, float)):
        moment = pd.to_datetime(value, unit="s", utc=True)
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        moment = pd.to_datetime(int(value), unit="s", utc=True)
    else:
        moment = pd.to_datetime(value, errors="coerce", utc=True)
    return pd.Series(moment, index=index)


def _estimated_event_time_series(events, max_delta_seconds=1800):
    """Bounded learning-event gaps per row; quiz duration is added separately."""
    if "seconds_since_prev_event" not in events:
        return pd.Series(0.0, index=events.index, dtype=np.float64)
    category = (
        events["event_category"].astype("string")
        if "event_category" in events
        else pd.Series(index=events.index, dtype="string")
    )
    learning = (
        pd.to_numeric(events["is_learning_event"], errors="coerce").eq(1)
        if "is_learning_event" in events
        else category.isin(LEARNING_CATEGORIES).fillna(False)
    )
    deltas = pd.to_numeric(events["seconds_since_prev_event"], errors="coerce")
    valid = learning & deltas.gt(0) & deltas.le(max_delta_seconds)
    if "event_category" in events:
        valid &= category.isin(LEARNING_CATEGORIES).fillna(False)
    return deltas.where(valid, 0.0)
