"""Tests for optional teacher-authored KC prerequisite DAG loading and routing."""

import json

import pandas as pd
import pytest

from recommender import config, schemas
from recommender.course import (
    PREREQUISITES_FILE,
    PREREQUISITE_SOURCE_DAG,
    PREREQUISITE_SOURCE_DIMENSION,
    build_course_graph,
    load_kc_prerequisites,
    validate_prerequisite_dag,
)
from recommender.generate import generate, recommend
from recommender.inputs import ActivityState, KCState, RecommenderInputs
from tests.test_recommender import (
    KC_NAMES,
    LESSON_A,
    LESSON_B,
    LESSON_C,
    LESSON_D,
    QUIZ_2,
    QUIZ_3,
    _catalog,
    _kc_map,
    _learner,
    _write_snapshot,
)

DIMENSIONS = {"KC-A": "grammar", "KC-B": "reading", "KC-C": "grammar", "KC-D": "grammar"}


def _graph(explicit_prerequisites=None):
    return build_course_graph(
        _catalog(),
        _kc_map(),
        KC_NAMES,
        DIMENSIONS,
        explicit_prerequisites=explicit_prerequisites,
    )


def _inputs(course, *learners):
    return RecommenderInputs(
        course=course,
        learners={learner.learner_id: learner for learner in learners},
        low_accuracy=0.6,
        as_of=None,
        mapping_version="map-1",
        input_files={},
        prerequisite_source=course.prerequisite_source,
    )


# ------------------------------------------------------------ validation tests
def test_validate_prerequisite_dag_canonical_output_and_priority_order():
    dag = validate_prerequisite_dag(
        [
            ("KC-D", "KC-A", 1.0),
            ("KC-D", "KC-B", 2.5),
            ("KC-D", "KC-C", 2.5),
            ("KC-C", "KC-A"),
        ],
        valid_kcs={"KC-A", "KC-B", "KC-C", "KC-D"},
    )
    assert dag == {
        "KC-C": [("KC-A", 1.0)],
        "KC-D": [("KC-B", 2.5), ("KC-C", 2.5), ("KC-A", 1.0)],
    }


def test_validate_prerequisite_dag_rejects_self_loop():
    with pytest.raises(ValueError, match="Self-loop.*KC-A"):
        validate_prerequisite_dag([("KC-A", "KC-A")])


def test_validate_prerequisite_dag_rejects_two_node_cycle():
    with pytest.raises(ValueError, match=r"Cycle.*KC-A.*KC-B"):
        validate_prerequisite_dag([("KC-A", "KC-B"), ("KC-B", "KC-A")])


def test_validate_prerequisite_dag_rejects_three_node_cycle_excluding_tail():
    # KC-Z depends on the cycle and KC-Y feeds into it; only the 3-node cycle
    # should be named.
    with pytest.raises(ValueError) as exc_info:
        validate_prerequisite_dag(
            [
                ("KC-A", "KC-B"),
                ("KC-B", "KC-C"),
                ("KC-C", "KC-A"),
                ("KC-A", "KC-Y"),
                ("KC-Z", "KC-A"),
            ]
        )
    message = str(exc_info.value)
    assert "KC-A, KC-B, KC-C" in message
    assert "KC-Y" not in message
    assert "KC-Z" not in message


def test_validate_prerequisite_dag_rejects_unknown_kc():
    with pytest.raises(ValueError, match="Unknown prerequisite_kc_id.*KC-NOPE"):
        validate_prerequisite_dag(
            [("KC-A", "KC-NOPE")], valid_kcs={"KC-A", "KC-B"}
        )
    with pytest.raises(ValueError, match="Unknown kc_id.*KC-NOPE"):
        validate_prerequisite_dag(
            [("KC-NOPE", "KC-A")], valid_kcs={"KC-A", "KC-B"}
        )


def test_validate_prerequisite_dag_rejects_duplicate_edge():
    with pytest.raises(ValueError, match="Duplicate prerequisite edge"):
        validate_prerequisite_dag([("KC-C", "KC-A", 1.0), ("KC-C", "KC-A", 2.0)])


def test_validate_prerequisite_dag_rejects_blank_or_non_finite_values():
    with pytest.raises(ValueError, match="Blank kc_id"):
        validate_prerequisite_dag([("  ", "KC-A")])
    with pytest.raises(ValueError, match="finite"):
        validate_prerequisite_dag([("KC-C", "KC-A", float("nan"))])
    with pytest.raises(ValueError, match="Invalid prerequisite weight"):
        validate_prerequisite_dag([("KC-C", "KC-A", "high")])


# --------------------------------------------------------------- loader tests
def test_load_kc_prerequisites_returns_none_when_file_missing(tmp_path):
    assert load_kc_prerequisites(tmp_path) is None


def test_load_kc_prerequisites_supports_priority_column_and_empty_header(tmp_path):
    (tmp_path / PREREQUISITES_FILE).write_text(
        "kc_id,prerequisite_kc_id,priority\nKC-D,KC-A,1\nKC-D,KC-B,3\n",
        encoding="utf-8",
    )
    assert load_kc_prerequisites(tmp_path, valid_kcs=DIMENSIONS) == {
        "KC-D": [("KC-B", 3.0), ("KC-A", 1.0)]
    }

    (tmp_path / PREREQUISITES_FILE).write_text(
        "kc_id,prerequisite_kc_id\n", encoding="utf-8"
    )
    assert load_kc_prerequisites(tmp_path, valid_kcs=DIMENSIONS) == {}


def test_load_kc_prerequisites_rejects_missing_required_columns(tmp_path):
    (tmp_path / PREREQUISITES_FILE).write_text("source,target\nKC-A,KC-B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_kc_prerequisites(tmp_path)


# ---------------------------------------------------------- CourseGraph tests
def test_missing_dag_falls_back_to_legacy_dimension_earlier_unit():
    course = _graph(explicit_prerequisites=None)
    assert course.prerequisite_source == PREREQUISITE_SOURCE_DIMENSION
    assert course.prerequisite_kcs("KC-D") == ["KC-C", "KC-A"]
    assert course.prerequisite_kcs("KC-C") == ["KC-A"]
    assert course.prerequisite_kcs("KC-A") == []
    assert course.prerequisite_kcs("KC-B") == []


def test_explicit_dag_orders_by_hop_distance_then_priority_then_sequence():
    # KC-D has direct prereqs KC-B (weight 1.0) and KC-A (weight 2.0),
    # and KC-B -> KC-C (so KC-C is hop 2 from KC-D, even with weight 10.0).
    # KC-D -> KC-C is NOT direct; hop distance keeps direct prereqs first.
    dag = validate_prerequisite_dag(
        [
            ("KC-D", "KC-B", 1.0),
            ("KC-D", "KC-A", 2.0),
            ("KC-B", "KC-C", 10.0),
            ("KC-A", "KC-C", 3.0),
        ],
        valid_kcs=DIMENSIONS,
    )
    course = _graph(explicit_prerequisites=dag)
    assert course.prerequisite_source == PREREQUISITE_SOURCE_DAG
    assert course.prerequisite_kcs("KC-D") == ["KC-A", "KC-B", "KC-C"]
    assert course.prerequisite_entries("KC-D") == [
        ("KC-A", 1, 2.0),
        ("KC-B", 1, 1.0),
        ("KC-C", 2, 10.0),
    ]
    assert course.prerequisite_kcs("KC-C") == []


def test_explicit_dag_rules_follow_dag_not_dimension_earlier_unit():
    # Cross-dimension explicit edge: KC-C (grammar) depends on KC-B (reading)
    # instead of KC-A (grammar).
    dag = validate_prerequisite_dag([("KC-C", "KC-B", 5.0)], valid_kcs=DIMENSIONS)
    course = _graph(explicit_prerequisites=dag)
    learner = _learner(
        activities={
            LESSON_C: ActivityState("completed", last_viewed=200, view_times=(50, 200)),
            QUIZ_2: ActivityState(
                "failed",
                last_attempt=300,
                attempt_count=2,
                best_score=0.5,
                pass_fraction=0.7,
                attempts=((100.0, False), (300.0, False)),
            ),
        },
        kcs={"KC-C": KCState(8, 0.375, 0.4, 300, "evidence_based_concern")},
    )
    chosen = recommend(learner, _inputs(course, learner))
    prereq = [c for c in chosen if c.reason_code == schemas.REVISIT_PREREQUISITE]
    assert [(c.module_id, c.kc_id) for c in prereq] == [(LESSON_B, "KC-B")]
    assert prereq[0].evidence["relation"] == PREREQUISITE_SOURCE_DAG


def test_explicit_dag_multi_hop_beats_legacy_unit_order_in_rules():
    # KC-D (Unit 3) has direct prereq KC-A (Unit 1, hop 1) and transitive prereq
    # KC-C (Unit 2, hop 2). Legacy unit order would prefer Unit 2 KC-C; explicit
    # DAG must prefer direct hop-1 KC-A first (and with MAX_PREREQUISITES=2 keep
    # KC-A before KC-C).
    dag = validate_prerequisite_dag(
        [("KC-D", "KC-A", 1.0), ("KC-A", "KC-C", 1.0)], valid_kcs=DIMENSIONS
    )
    course = _graph(explicit_prerequisites=dag)
    learner = _learner(
        activities={
            LESSON_D: ActivityState("completed", last_viewed=200, view_times=(50, 200)),
            QUIZ_3: ActivityState(
                "failed",
                last_attempt=300,
                attempt_count=2,
                best_score=0.5,
                pass_fraction=0.7,
                attempts=((100.0, False), (300.0, False)),
            ),
        },
        kcs={"KC-D": KCState(8, 0.375, 0.4, 300, "evidence_based_concern")},
    )
    chosen = recommend(learner, _inputs(course, learner))
    prereqs = [c for c in chosen if c.reason_code == schemas.REVISIT_PREREQUISITE]
    assert [c.kc_id for c in prereqs] == ["KC-A", "KC-C"]


# ------------------------------------------------------- end-to-end generate()
def test_generate_manifest_records_prerequisite_source_legacy_and_dag(tmp_path):
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    profile_dir, data_dir = _write_snapshot(legacy_dir)
    generate(profile_dir, data_dir, legacy_dir / "out")
    legacy_manifest = json.loads((legacy_dir / "out" / config.MANIFEST_FILE).read_text())
    assert legacy_manifest["configuration"]["prerequisite_source"] == PREREQUISITE_SOURCE_DIMENSION
    assert legacy_manifest["configuration"]["prerequisite_relation"] == config.PREREQUISITE_RELATION
    assert "kc_prerequisites" not in legacy_manifest["inputs"]

    dag_dir = tmp_path / "dag"
    dag_dir.mkdir()
    profile_dir, data_dir = _write_snapshot(dag_dir)
    pd.DataFrame(
        [("KC-C", "KC-B", 2.0), ("KC-D", "KC-C", 1.0)],
        columns=["kc_id", "prerequisite_kc_id", "weight"],
    ).to_csv(data_dir / PREREQUISITES_FILE, index=False)

    generate(profile_dir, data_dir, dag_dir / "out")
    dag_manifest = json.loads((dag_dir / "out" / config.MANIFEST_FILE).read_text())
    assert dag_manifest["configuration"]["prerequisite_source"] == PREREQUISITE_SOURCE_DAG
    assert dag_manifest["configuration"]["prerequisite_relation"] == PREREQUISITE_SOURCE_DAG
    assert "kc_prerequisites" in dag_manifest["inputs"]
