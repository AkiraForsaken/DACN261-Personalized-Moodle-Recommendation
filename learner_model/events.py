"""Helpers shared by the components that read the collector's event tables."""

import pandas as pd

# Event categories that count as learning when the export has no
# ``is_learning_event`` column (a quiz attempt counts as a learning event, but
# not as time spent between events).
LEARNING_CATEGORIES = ["content_view", "lesson_interaction", "question_interaction"]


def utc_times(frame, unix_column, text_column):
    """UTC timestamps of ``frame``: its unix-seconds column if present, else
    its text column; unparseable values become NaT."""
    if unix_column in frame:
        return pd.to_datetime(
            pd.to_numeric(frame[unix_column], errors="coerce"),
            unit="s",
            errors="coerce",
            utc=True,
        )
    return pd.to_datetime(frame[text_column], errors="coerce", utc=True)


def is_learning_event(events):
    """Per event: the collector's ``is_learning_event`` flag, else whether its
    category is a learning category or a quiz attempt."""
    if "is_learning_event" in events:
        return pd.to_numeric(events["is_learning_event"], errors="coerce").eq(1)
    if "event_category" not in events:
        return pd.Series(False, index=events.index)
    return events["event_category"].astype("string").isin([*LEARNING_CATEGORIES, "quiz_attempt"])
