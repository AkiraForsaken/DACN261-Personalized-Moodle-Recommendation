"""Moodle participation and completion summaries."""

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

    event_counts = _event_summary(events)
    if not quizzes.empty:
        _add_quiz_activity(event_counts, quizzes)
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
    completion_summary = (
        _completion_summary(completions, trackable) if completion_tracking_available else {}
    )
    cutoff_of = _cutoffs(generated_at if as_of is None else as_of)

    rows = []
    for learner_id in sorted(learner_ids):
        event = event_counts.get(learner_id, {})
        learner_completion = completion_summary.get(learner_id)
        completed_count = (
            int(learner_completion["completed_activity_count"])
            if learner_completion
            else None
        )
        tracked_count = (
            int(learner_completion["observed_trackable_activity_count"])
            if learner_completion
            else 0
        )
        rate = float(completed_count / tracked_count) if tracked_count else None
        # Moodle's own notion of progress: completed / every activity in the
        # course that tracks completion (not only those the learner touched).
        progress = (
            float(completed_count / course_trackable_count)
            if completed_count is not None and course_trackable_count
            else None
        )
        last_active = event.get("last_active_at")
        cutoff = cutoff_of(learner_id)
        days_since = (
            max(0.0, (cutoff - pd.Timestamp(last_active)).total_seconds() / 86400)
            if last_active and cutoff is not None and not pd.isna(cutoff)
            else None
        )
        # Activity seen only through completion records still counts as data.
        has_data = learner_id in event_counts or learner_completion is not None
        rows.append(
            {
                "learner_id": learner_id,
                "active_session_count": event.get("active_session_count", 0),
                "total_learning_events": event.get("total_learning_events", 0),
                "total_activity_views": event.get("total_activity_views", 0),
                "estimated_learning_time_seconds": event.get(
                    "estimated_learning_time_seconds", 0
                ),
                "completed_activity_count": completed_count if learner_completion else None,
                "topic_completion_rate": rate,
                "course_progress": progress,
                "last_active_at": last_active,
                "days_since_last_activity": days_since,
                "observation_start": event.get("observation_start"),
                "observation_end": event.get("observation_end"),
                "engagement_status": (
                    "available"
                    if has_data and completion_tracking_available
                    else "partial" if has_data else "unavailable"
                ),
                "generated_at": generated_at,
            }
        )
    return pd.DataFrame(rows, columns=ENGAGEMENT_COLUMNS)


def _event_summary(events):
    """learner_id -> sessions, event counts, event time and first/last event."""
    summary = {}
    if events.empty:
        return summary
    for learner_id, group in events.groupby("learner_id"):
        categories = group.get("event_category", pd.Series(dtype="string")).astype("string")
        sessions = group["session_id"].nunique() if "session_id" in group else None
        valid = utc_times(group, "timestamp_unix", "timestamp").dropna()
        first = valid.min().isoformat() if not valid.empty else None
        last = valid.max().isoformat() if not valid.empty else None
        summary[str(learner_id)] = {
            "active_session_count": None if sessions is None else int(sessions),
            "total_learning_events": int(is_learning_event(group).sum()),
            "total_activity_views": int(categories.eq("content_view").sum()),
            "estimated_learning_time_seconds": _estimated_event_time(group),
            "last_active_at": last,
            "observation_start": first,
            "observation_end": last,
        }
    return summary


def _add_quiz_activity(summary, quizzes):
    """Add quiz durations to the learning time and widen the observed period
    to the quiz finish times (in place)."""
    if "duration_seconds" in quizzes:
        durations = pd.to_numeric(quizzes["duration_seconds"], errors="coerce").fillna(0)
        for learner_id, indices in quizzes.groupby("learner_id").groups.items():
            current = summary.setdefault(str(learner_id), {})
            current["estimated_learning_time_seconds"] = current.get(
                "estimated_learning_time_seconds", 0
            ) + int(durations.loc[indices].sum())
    if "finish_time_unix" not in quizzes and "finish_time" not in quizzes:
        return
    for learner_id, group in quizzes.groupby("learner_id"):
        times = utc_times(group, "finish_time_unix", "finish_time").dropna()
        if times.empty:
            continue
        current = summary.setdefault(str(learner_id), {})
        last = current.get("last_active_at")
        first = current.get("observation_start")
        current["last_active_at"] = (
            max(pd.Timestamp(last), times.max()) if last else times.max()
        ).isoformat()
        current["observation_start"] = (
            min(pd.Timestamp(first), times.min()) if first else times.min()
        ).isoformat()
        current["observation_end"] = current["last_active_at"]


def _completion_summary(completions, trackable):
    """learner_id -> completed and observed counts over trackable activities."""
    if (
        completions.empty
        or not {"learner_id", "course_module_id", "completion_state"} <= set(completions.columns)
        or "course_module_id" not in trackable
    ):
        return {}
    tracked = completions.merge(
        trackable[["course_module_id"]].drop_duplicates(),
        on="course_module_id",
        how="inner",
    )
    # One row per learner and activity (a duplicate completion row would
    # count an activity twice and push the rate above 1).
    tracked = tracked.drop_duplicates(["learner_id", "course_module_id"], keep="last")
    if tracked.empty:
        return {}
    tracked["_complete"] = pd.to_numeric(tracked["completion_state"], errors="coerce").isin([1, 2])
    counts = tracked.groupby("learner_id").agg(
        completed_activity_count=("_complete", "sum"),
        observed_trackable_activity_count=("course_module_id", "nunique"),
    )
    return {str(learner): row for learner, row in counts.to_dict("index").items()}


def _cutoffs(value):
    """learner_id -> the moment days-since-last-activity is measured at.

    ``value`` is one moment (unix seconds, as int, float or digit string, or
    a date string) or a dict of unix seconds per learner.
    """
    if isinstance(value, dict):
        per_learner = {
            str(key): pd.to_datetime(moment, unit="s", utc=True)
            for key, moment in value.items()
        }
        return per_learner.get
    if isinstance(value, (int, float)):
        moment = pd.to_datetime(value, unit="s", utc=True)
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        moment = pd.to_datetime(int(value), unit="s", utc=True)
    else:
        moment = pd.to_datetime(value, errors="coerce", utc=True)
    return lambda learner_id: moment


def _estimated_event_time(events, max_delta_seconds=1800):
    """Sum bounded learning-event gaps; quiz duration is added separately."""
    if "seconds_since_prev_event" not in events:
        return 0
    category = events.get(
        "event_category", pd.Series(index=events.index, dtype="string")
    )
    learning = (
        pd.to_numeric(events["is_learning_event"], errors="coerce").eq(1)
        if "is_learning_event" in events
        else category.isin(LEARNING_CATEGORIES)
    )
    deltas = pd.to_numeric(events["seconds_since_prev_event"], errors="coerce")
    valid = learning & deltas.gt(0) & deltas.le(max_delta_seconds)
    if "event_category" in events:
        valid &= category.isin(LEARNING_CATEGORIES)
    return int(deltas.loc[valid].sum())
