"""Compact chronological and aggregate Moodle learning-history summaries."""

import numpy as np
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

    ordered_ids = sorted(learner_ids)
    index = pd.Index(ordered_ids, name="learner_id")
    sessions_recorded = "session_id" in events.columns

    timeline_parts = []

    if not events.empty and "learner_id" in events:
        ev_lid = events["learner_id"].astype(str)
        ev_ts = utc_times(events, "timestamp_unix", "timestamp")
        ev_learning = is_learning_event(events).fillna(False).astype(np.int64)
        ev_has_cat = (
            events["event_category"].notna()
            if "event_category" in events
            else pd.Series(False, index=events.index)
        )
        ev_work = pd.DataFrame(
            {"_lid": ev_lid, "_learning": ev_learning, "_has_cat": ev_has_cat},
            index=events.index,
        )
        if "course_module_id" in events and {"course_module_id", "topic"}.issubset(
            activities.columns
        ):
            topic_lookup = activities[["course_module_id", "topic"]].drop_duplicates(
                "course_module_id"
            )
            ev_work["course_module_id"] = events["course_module_id"]
            ev_work = ev_work.merge(topic_lookup, on="course_module_id", how="left")
            ev_work.index = events.index
        ev_agg = {
            "total_learning_events": ("_learning", "sum"),
            "has_categories": ("_has_cat", "any"),
        }
        if "topic" in ev_work:
            ev_agg["distinct_topics_accessed"] = ("topic", "nunique")
        if sessions_recorded:
            ev_work["session_id"] = events["session_id"]
            ev_agg["historical_session_count"] = ("session_id", "nunique")
        ev_summary = ev_work.groupby("_lid", sort=False).agg(**ev_agg)

        valid_ev = ev_ts.notna()
        if valid_ev.any():
            ev_kinds = (
                events.loc[valid_ev, "event_category"].astype(str).reset_index(drop=True)
                if "event_category" in events
                else "event"
            )
            timeline_parts.append(
                pd.DataFrame(
                    {
                        "_lid": ev_lid.loc[valid_ev].reset_index(drop=True),
                        "_ts": ev_ts.loc[valid_ev].reset_index(drop=True),
                        "_kind": ev_kinds,
                        "_prio": np.int8(0),
                        "_pos": np.arange(int(valid_ev.sum()), dtype=np.int64),
                    }
                )
            )
    else:
        ev_summary = pd.DataFrame()

    if not quizzes.empty and "learner_id" in quizzes:
        q_lid = quizzes["learner_id"].astype(str)
        q_counts = q_lid.value_counts()
        if "finish_time_unix" in quizzes or "finish_time" in quizzes:
            q_ts = utc_times(quizzes, "finish_time_unix", "finish_time")
            valid_q = q_ts.notna()
            if valid_q.any():
                timeline_parts.append(
                    pd.DataFrame(
                        {
                            "_lid": q_lid.loc[valid_q].reset_index(drop=True),
                            "_ts": q_ts.loc[valid_q].reset_index(drop=True),
                            "_kind": "quiz_attempt",
                            "_prio": np.int8(1),
                            "_pos": np.arange(int(valid_q.sum()), dtype=np.int64),
                        }
                    )
                )
    else:
        q_counts = pd.Series(dtype="int64")

    if not completions.empty and "learner_id" in completions:
        c_lid = completions["learner_id"].astype(str)
        has_completion = c_lid.value_counts().gt(0)
        if {"completion_state", "course_module_id"}.issubset(completions.columns):
            complete_mask = pd.to_numeric(
                completions["completion_state"], errors="coerce"
            ).isin([1, 2])
            completed_nunique = (
                completions.loc[complete_mask]
                .groupby(c_lid.loc[complete_mask], sort=False)["course_module_id"]
                .nunique()
            )
            c_completed = has_completion.index.map(completed_nunique).fillna(0)
            c_completed_series = pd.Series(
                c_completed.to_numpy(dtype=np.float64), index=has_completion.index
            )
        else:
            c_completed_series = pd.Series(dtype=np.float64)
        if "time_modified_unix" in completions or "time_modified" in completions:
            c_ts = utc_times(completions, "time_modified_unix", "time_modified")
            valid_c = c_ts.notna()
            if valid_c.any():
                timeline_parts.append(
                    pd.DataFrame(
                        {
                            "_lid": c_lid.loc[valid_c].reset_index(drop=True),
                            "_ts": c_ts.loc[valid_c].reset_index(drop=True),
                            "_kind": "completion",
                            "_prio": np.int8(2),
                            "_pos": np.arange(int(valid_c.sum()), dtype=np.int64),
                        }
                    )
                )
    else:
        has_completion = pd.Series(dtype=bool)
        c_completed_series = pd.Series(dtype=np.float64)

    if timeline_parts:
        timeline = pd.concat(timeline_parts, ignore_index=True)
        # Normalise timestamps to UTC Timestamps for consistent ordering/iso.
        timeline["_ts"] = pd.to_datetime(timeline["_ts"], utc=True)
        timeline["_day"] = timeline["_ts"].dt.floor("D")
        days = timeline.groupby("_lid", sort=False)["_day"].nunique()
        ordered = timeline.sort_values(
            ["_ts", "_prio", "_pos"], kind="mergesort"
        )
        first_rows = ordered.drop_duplicates("_lid", keep="first").set_index("_lid")
        last_rows = ordered.drop_duplicates("_lid", keep="last").set_index("_lid")
        first_ts = first_rows["_ts"].reindex(index)
        last_ts = last_rows["_ts"].reindex(index)
        latest_type = last_rows["_kind"].reindex(index)
        first_iso = [None if pd.isna(ts) else ts.isoformat() for ts in first_ts]
        last_iso = [None if pd.isna(ts) else ts.isoformat() for ts in last_ts]
        learning_days = days.reindex(index).fillna(0).to_numpy(dtype=np.int64)
    else:
        first_iso = [None] * len(index)
        last_iso = [None] * len(index)
        latest_type = pd.Series(None, index=index, dtype=object)
        learning_days = np.zeros(len(index), dtype=np.int64)

    has_comp_aligned = has_completion.reindex(index).fillna(False).to_numpy(dtype=bool)
    latest_arr = latest_type.to_numpy(dtype=object)
    fallback_comp = pd.isna(latest_arr) & has_comp_aligned
    if fallback_comp.any():
        latest_arr = latest_arr.copy()
        latest_arr[fallback_comp] = "completion"

    if not ev_summary.empty:
        ev_aligned = ev_summary.reindex(index)
        total_learning = (
            ev_aligned["total_learning_events"].fillna(0).to_numpy(dtype=np.int64)
        )
        has_categories = (
            ev_aligned["has_categories"].fillna(False).to_numpy(dtype=bool)
        )
        distinct_topics = (
            ev_aligned["distinct_topics_accessed"].fillna(0).to_numpy(dtype=np.int64)
            if "distinct_topics_accessed" in ev_aligned
            else np.zeros(len(index), dtype=np.int64)
        )
        hist_sessions = (
            ev_aligned["historical_session_count"].fillna(0).to_numpy(dtype=np.int64)
            if sessions_recorded
            else [None] * len(index)
        )
    else:
        total_learning = np.zeros(len(index), dtype=np.int64)
        has_categories = np.zeros(len(index), dtype=bool)
        distinct_topics = np.zeros(len(index), dtype=np.int64)
        hist_sessions = [None] * len(index)

    total_quizzes = q_counts.reindex(index).fillna(0).to_numpy(dtype=np.int64)
    completed_col = c_completed_series.reindex(index).to_numpy(dtype=np.float64)
    available = has_categories | (total_quizzes > 0) | has_comp_aligned
    status = np.where(available, "available", "no_observations")

    return pd.DataFrame(
        {
            "learner_id": ordered_ids,
            "first_activity_at": first_iso,
            "last_activity_at": last_iso,
            "total_learning_events": total_learning,
            "total_quiz_attempts": total_quizzes,
            "total_completed_activities": pd.Series(completed_col, dtype="Int64"),
            "distinct_topics_accessed": distinct_topics,
            "historical_learning_days": learning_days,
            "historical_session_count": hist_sessions,
            "latest_activity_type": latest_arr,
            "history_status": status,
            "generated_at": generated_at,
        },
        columns=HISTORY_COLUMNS,
    )
