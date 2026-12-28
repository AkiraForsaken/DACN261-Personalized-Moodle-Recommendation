"""Edge-case and exact-parity tests for vectorized learner_model modules."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from learner_model.activity_state import (
    _iso,
    _iso_series,
    build_activity_state,
    build_quiz_attempt_history,
)
from learner_model.behavior import build_behavior
from learner_model.engagement import build_engagement
from learner_model.history import build_history
from learner_model.knowledge import summarize_dimensions
from learner_model.knowledge_levels import (
    LEVEL_COUNT_COLUMNS,
    knowledge_level,
    level_counts,
    levels_of,
)
from learner_model.skills import build_kc_skill_map, summarize_skills
from learner_model.weak_areas import _classify, identify_weak_areas

BASELINE_ROOT = Path("/tmp/afk_baseline_refs")


def test_weak_areas_match_scalar_classify_and_reason_strings():
    rows = [
        # (learner_id, kc_id, attempts, evidence, observed, predicted, phase)
        ("L1", 101, 4, 4, 0.25, 0.50, 1),   # evidence concern, pred + obs
        ("L1", 102, 4, 4, None, 0.50, 1),   # evidence concern, pred only
        ("L1", 103, 4, 4, 0.25, None, 1),   # evidence concern, obs fallback
        ("L1", 104, 4, 4, 0.25, 0.85, 1),   # no concern, pred + obs
        ("L1", 105, 4, 4, 0.85, None, 1),   # no concern, obs fallback
        ("L1", 106, 0, 0, None, 0.30, 1),   # shared prior phase 1
        ("L1", 107, 0, 0, None, 0.30, 2),   # shared prior phase 2
        ("L1", 108, 0, 0, None, 0.30, 3),   # phase 3, learner answered elsewhere -> NOT shared
        ("L2", 109, 0, 0, None, 0.30, 3),   # phase 3, learner answered 0 total -> shared
        ("L1", 110, 0, 0, None, 0.30, None),  # unknown phase -> NOT shared
        ("L1", 111, 2, 2, 0.50, 0.40, 2),   # prediction-based concern (<3 attempts)
        ("L1", 112, 2, 2, 0.50, None, 2),   # <3 attempts, no prediction
        ("L1", 113, 0, 0, None, None, None),  # cold-start, no prediction
        ("L1", 114, 1, 1, 1.00, 0.60, 2),   # exact boundary 0.60 -> insufficient_evidence
        ("L1", 115, 3, 3, 0.59, 0.60, 2),   # exact boundary 0.60 with 3 attempts -> no concern
        ("L1", 116, None, None, None, 0.599, None),  # NaN attempt_count treated as 0
    ]
    states = pd.DataFrame(
        rows,
        columns=[
            "learner_id",
            "kc_id",
            "attempt_count",
            "evidence_count",
            "observed_accuracy",
            "predicted_correctness",
            "estimator_phase",
        ],
    )
    kc_names = {"101": "Name 101"}
    out = identify_weak_areas(states, "2026-12-27T00:00:00+00:00", "v1", kc_names)

    answered = (
        pd.to_numeric(states["attempt_count"], errors="coerce")
        .fillna(0)
        .groupby(states["learner_id"].astype(str))
        .sum()
    )
    assert out.loc[0, "entity_name"] == "Name 101"
    assert out.loc[1, "entity_name"] == 102

    for i, r in enumerate(rows):
        lid, _, att, ev, obs, pred, phase = r
        att_i = 0 if att is None or pd.isna(att) else int(att)
        ev_i = 0 if ev is None or pd.isna(ev) else int(ev)
        obs_f = None if obs is None or pd.isna(obs) else float(obs)
        pred_f = None if pred is None or pd.isna(pred) else float(pred)
        shared = att_i == 0 and phase is not None and (
            int(phase) in (1, 2) or answered.get(str(lid), 0) == 0
        )
        exp_status, exp_reason = _classify(att_i, obs_f, pred_f, shared)
        exp_level = knowledge_level(att_i, obs_f, pred_f)
        assert out.loc[i, "concern_status"] == exp_status
        assert out.loc[i, "reason"] == exp_reason
        assert out.loc[i, "knowledge_level"] == exp_level
        assert out.loc[i, "evidence_count"] == ev_i


def test_weak_areas_empty_and_missing_optional_columns():
    empty = identify_weak_areas(pd.DataFrame(columns=["learner_id", "kc_id"]), "g")
    assert empty.empty
    minimal = pd.DataFrame([{"learner_id": "L1", "kc_id": "K1"}])
    out = identify_weak_areas(minimal, "g")
    assert out.loc[0, "concern_status"] == "insufficient_evidence"
    assert out.loc[0, "knowledge_level"] == "not_assessed"
    assert out.loc[0, "evidence_count"] == 0
    assert "no prediction available" in out.loc[0, "reason"].lower()


def test_levels_of_and_level_counts_edge_cases():
    states = pd.DataFrame(
        {
            "learner_id": ["L1", "L1", "L1", "L1", "L2", None],
            "kc_id": ["K1", "K2", "K3", "K4", "K1", "K9"],
            "attempt_count": [0, 2.9, 3.0, 5, "bad", 4],
            "observed_accuracy": [None, 0.2, 0.59, 0.80, 0.9, 0.7],
        }
    )
    levels = levels_of(states)
    expected = [
        knowledge_level(a, o, None)
        for a, o in zip(
            pd.to_numeric(states["attempt_count"], errors="coerce").fillna(0),
            states["observed_accuracy"],
        )
    ]
    assert levels.tolist() == expected

    counts = level_counts(states, ["learner_id"])
    # dropna=True matches pd.crosstab: the None learner_id row is excluded.
    assert counts["learner_id"].tolist() == ["L1", "L2"]
    assert counts.set_index("learner_id").loc["L1", LEVEL_COUNT_COLUMNS].tolist() == [
        1, 0, 1, 1, 1
    ]


def test_behavior_vectorized_edge_cases():
    events = pd.DataFrame(
        [
            # First-appearance order: B before A. Missing session_id derived by 30-min gap.
            {"learner_id": "B", "timestamp_unix": 1000, "event_category": "content_view",
             "course_module_id": 1, "topic": "WRONG_EXISTING_TOPIC"},
            {"learner_id": "B", "timestamp_unix": 1100, "event_category": "quiz_attempt",
             "course_module_id": 1, "session_id": "explicit-1"},
            {"learner_id": "B", "timestamp_unix": 5000, "event_category": "quiz_review",
             "course_module_id": 1},
            # A has a single event and an unmapped module -> NaN interval & NaN revisit_rate.
            {"learner_id": "A", "timestamp_unix": 2000, "event_category": "content_view",
             "course_module_id": 999},
        ]
    )
    activities = pd.DataFrame({"course_module_id": [1], "topic": ["Unit 1"]})
    out = build_behavior(events, activities, "g")
    assert out["learner_id"].tolist() == ["B", "A"]
    b = out.set_index("learner_id").loc["B"]
    assert b["session_count"] == 3
    assert b["learning_activity_count"] == 2
    assert b["practice_activity_count"] == 1
    assert b["review_activity_count"] == 1
    assert b["distinct_topics_accessed"] == 1
    assert b["revisit_rate"] == 1.0  # viewed in derived session AND quiz_attempt in explicit-1

    a = out.set_index("learner_id").loc["A"]
    assert a["session_count"] == 1
    assert pd.isna(a["average_session_interval_seconds"])
    assert a["distinct_topics_accessed"] == 0
    assert pd.isna(a["revisit_rate"])


def test_engagement_edge_cases():
    # No session_id column: learner with events -> NaN; learner without events -> 0.
    events = pd.DataFrame(
        [
            {"learner_id": "1", "timestamp_unix": 100, "event_category": "content_view",
             "seconds_since_prev_event": 500},
            {"learner_id": "1", "timestamp_unix": 200, "event_category": "content_view",
             "seconds_since_prev_event": 2000},  # > 1800 ignored
            {"learner_id": "1", "timestamp_unix": 250, "event_category": "quiz_attempt",
             "seconds_since_prev_event": 50},    # quiz_attempt excluded from event delta
        ]
    )
    # Learner 2 only has a quiz with finish_time (no duration); learner 3 only completion.
    quizzes = pd.DataFrame(
        [
            {"learner_id": "1", "duration_seconds": 30, "finish_time_unix": 400},
            {"learner_id": "2", "finish_time_unix": 1000},
        ]
    )
    completions = pd.DataFrame(
        [
            {"learner_id": "3", "course_module_id": 10, "completion_state": 1},
            {"learner_id": "3", "course_module_id": 10, "completion_state": 3},  # dup keep=last -> incomplete
            {"learner_id": "3", "course_module_id": 11, "completion_state": 2},
        ]
    )
    activities = pd.DataFrame(
        {"course_module_id": [10, 11, 12], "completion_tracking": [2, 2, 2]}
    )
    out = build_engagement(
        events, quizzes, completions, activities, "g",
        as_of={"1": 1000, "2": 500},  # learner 2 cutoff < last_active -> clamped to 0.0
    ).set_index("learner_id")

    assert pd.isna(out.loc["1", "active_session_count"])
    assert out.loc["2", "active_session_count"] == 0
    assert out.loc["3", "active_session_count"] == 0
    assert out.loc["1", "estimated_learning_time_seconds"] == 530
    assert math.isclose(out.loc["1", "days_since_last_activity"], 600 / 86400)
    assert out.loc["2", "days_since_last_activity"] == 0.0
    assert pd.isna(out.loc["3", "days_since_last_activity"])
    assert out.loc["3", "completed_activity_count"] == 1
    assert out.loc["3", "topic_completion_rate"] == 0.5
    assert math.isclose(out.loc["3", "course_progress"], 1 / 3)
    assert pd.isna(out.loc["1", "completed_activity_count"])


def test_history_tie_breaking_and_null_semantics():
    # Equal timestamp 1000: event < quiz_attempt < completion.
    events = pd.DataFrame(
        [
            {"learner_id": "1", "timestamp_unix": 1000, "event_category": "content_view",
             "course_module_id": 1},
            {"learner_id": "2", "timestamp_unix": 1000, "event_category": "lesson_interaction",
             "course_module_id": 1},
        ]
    )
    quizzes = pd.DataFrame(
        [
            {"learner_id": "1", "finish_time_unix": 1000},
            {"learner_id": "2", "finish_time_unix": 1000},
        ]
    )
    completions = pd.DataFrame(
        [
            {"learner_id": "1", "course_module_id": 1, "completion_state": 3,
             "time_modified_unix": 1000},
            {"learner_id": "3", "course_module_id": 1, "completion_state": 1},  # no timestamp
        ]
    )
    activities = pd.DataFrame({"course_module_id": [1], "topic": ["U1"]})
    out = build_history(events, quizzes, completions, activities, "g").set_index("learner_id")

    assert out.loc["1", "latest_activity_type"] == "completion"
    assert out.loc["1", "total_completed_activities"] == 0
    assert out.loc["2", "latest_activity_type"] == "quiz_attempt"
    assert pd.isna(out.loc["2", "total_completed_activities"])
    assert out.loc["3", "latest_activity_type"] == "completion"
    assert out.loc["3", "total_completed_activities"] == 1
    assert out["historical_session_count"].isna().all()


def test_activity_state_iso_series_and_disagreements():
    raw = pd.Series([1_700_000_000.9, 1_700_000_000, np.nan, 0, -86400])
    got = _iso_series(raw)
    exp = raw.map(_iso)
    assert got.tolist() == exp.tolist()

    activities = pd.DataFrame(
        [
            {"course_module_id": 1, "activity_type": "page", "activity_id": 1, "pass_fraction": None, "quiz_role": ""},
            {"course_module_id": 2, "activity_type": "quiz", "activity_id": 20, "pass_fraction": 0.7, "quiz_role": "check"},
            {"course_module_id": 3, "activity_type": "quiz", "activity_id": 30, "pass_fraction": None, "quiz_role": "practice"},
            {"course_module_id": 4, "activity_type": "quiz", "activity_id": 40, "pass_fraction": None, "quiz_role": ""},
        ]
    )
    quizzes = pd.DataFrame(
        [
            {"learner_id": "1", "quiz_id": 20, "normalized_score": 0.4, "finish_time_unix": 100},
            {"learner_id": "1", "quiz_id": 30, "normalized_score": 0.2, "finish_time_unix": 200},
            {"learner_id": "1", "quiz_id": 40, "normalized_score": 0.5, "finish_time_unix": 300},
        ]
    )
    completions = pd.DataFrame(
        [
            {"learner_id": "1", "course_module_id": 1, "completion_state": 1, "time_modified_unix": 50},
            {"learner_id": "1", "course_module_id": 2, "completion_state": 2, "time_modified_unix": 150},
        ]
    )
    frame, disagreements = build_activity_state(pd.DataFrame(), quizzes, completions, activities)
    assert disagreements == 1
    by_mod = frame.set_index("course_module_id")
    assert by_mod.loc[1, "status"] == "completed"
    assert by_mod.loc[2, "status"] == "passed"
    assert by_mod.loc[2, "status_source"] == "moodle_completion"
    assert by_mod.loc[3, "status"] == "completed"
    assert by_mod.loc[4, "status"] == "attempted"
    assert pd.isna(by_mod.loc[3, "completed_at"])

    qhist = build_quiz_attempt_history(quizzes, activities)
    assert qhist["attempt"].tolist() == [1, 1, 1]
    assert qhist["passed"].iloc[0] == 0
    assert pd.isna(qhist["passed"].iloc[1])


def test_nullable_string_state_status_in_skills_and_dimensions():
    states = pd.DataFrame(
        {
            "learner_id": ["L1", "L1", "L1"],
            "kc_id": ["K1", "K2", "K3"],
            "kc_dimension": ["grammar", "grammar", "grammar"],
            "attempt_count": [4, 0, 1],
            "observed_accuracy": [0.9, np.nan, 0.0],
            "predicted_correctness": [0.9, 0.4, 0.5],
            "state_status": pd.Series(["estimated", "cold_start", pd.NA], dtype="string"),
            "inference_timestamp": ["2026-12-27T00:00:00+00:00"] * 3,
        }
    )
    dims = summarize_dimensions(states)
    assert dims.loc[0, "estimated_kc_count"] == 1
    assert dims.loc[0, "cold_start_kc_count"] == 1
    assert dims.loc[0, LEVEL_COUNT_COLUMNS].sum() == 3

    cat = pd.DataFrame(
        {
            "kc_id": ["K1", "K2", "K3"],
            "kc_name": ["A", "B", "C"],
            "kc_dimension": ["grammar"] * 3,
        }
    )
    kmap = build_kc_skill_map(cat, pd.DataFrame(columns=["kc_id", "topic"]), "v1")
    skills = summarize_skills(states, kmap, "v1")
    assert skills.loc[0, "estimated_kc_count"] == 1
    assert skills.loc[0, "cold_start_kc_count"] == 1
    assert skills.loc[0, LEVEL_COUNT_COLUMNS].sum() == 3


@pytest.mark.parametrize(
    "ref_name,data_dir",
    [
        ("course13_300", Path("courses/frozen/13/data")),
        ("ednet2001_1000", Path("courses/ednet/2001/data")),
    ],
)
def test_baseline_parity_when_refs_present(tmp_path, ref_name, data_dir):
    from learner_model.builder import build_complete_learner_model

    ref_dir = BASELINE_ROOT / ref_name
    if not (ref_dir.is_dir() and data_dir.is_dir()):
        pytest.skip(f"baseline ref or data dir not present: {ref_name}")
    out_dir = tmp_path / ref_name
    build_complete_learner_model(
        data_dir=data_dir,
        output_dir=out_dir,
        knowledge_state_file=ref_dir / "learner_kc_state.csv",
        generated_at="2026-12-27T00:00:00+00:00",
    )
    for ref_file in sorted(ref_dir.glob("*.csv")):
        if ref_file.name == "recommendations.csv":
            continue
        new_file = out_dir / ref_file.name
        ref_df = pd.read_csv(ref_file, low_memory=False)
        new_df = pd.read_csv(new_file, low_memory=False)
        assert list(ref_df.columns) == list(new_df.columns), ref_file.name
        assert len(ref_df) == len(new_df), ref_file.name
        for col in ref_df.columns:
            rm, nm = ref_df[col].isna(), new_df[col].isna()
            assert (rm == nm).all(), f"{ref_file.name}.{col} null mask"
            both = ~(rm | nm)
            if not both.any():
                continue
            if pd.api.types.is_numeric_dtype(ref_df[col]) and pd.api.types.is_numeric_dtype(new_df[col]):
                diff = np.max(
                    np.abs(
                        ref_df.loc[both, col].to_numpy(dtype=np.float64)
                        - new_df.loc[both, col].to_numpy(dtype=np.float64)
                    )
                )
                assert diff < 1e-12, f"{ref_file.name}.{col} max_abs={diff}"
            else:
                assert (
                    ref_df.loc[both, col].astype(str).to_numpy()
                    == new_df.loc[both, col].astype(str).to_numpy()
                ).all(), f"{ref_file.name}.{col} strings"
