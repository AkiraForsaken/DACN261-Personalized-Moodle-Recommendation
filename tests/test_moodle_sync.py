"""Bundle v2 and the per-learner refresh: what Moodle imports, and why a refresh is safe."""

import json

import pandas as pd
import pytest

from course_workspace import CourseWorkspace
from moodle_sync.bundle import KIND_LEARNER_UPDATE, build_bundle
from moodle_sync.refresh import run_model_stages
from tests.course_fixture import COURSE_ID, HISTORIES, T0, write_course_export

GENERATED = "2026-11-18T00:00:00+00:00"


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROLEARNING_HOME", str(tmp_path / "courses"))
    return CourseWorkspace.of(COURSE_ID)


def _full_run(workspace):
    write_course_export(workspace.data)
    return run_model_stages(workspace, workspace, generated_at=GENERATED)


def _refresh(workspace, learners):
    run = workspace.refresh_run("test")
    write_course_export(run.data, learners=learners)
    return run, run_model_stages(run, workspace, KIND_LEARNER_UPDATE, generated_at=GENERATED)


def _bundle(layout, name):
    return pd.read_csv(layout.bundle / name)


def test_snapshot_bundle_holds_the_new_files_and_settings(workspace):
    manifest = _full_run(workspace)

    assert manifest["bundle_schema_version"] == 3 and manifest["kind"] == "snapshot"
    assert manifest["learners"] is None
    assert manifest["collected_at"] == T0 + 86_400 * 10  # from collection_manifest.json
    assert (manifest["top_n"], manifest["max_remediation"], manifest["max_prepare"]) == (5, 3, 2)
    assert set(manifest["files"]) == {
        "profiles.csv", "kc_states.csv", "skills.csv", "dimensions.csv", "attempts.csv",
        "recommendations.csv",
    }
    for name, entry in manifest["files"].items():
        assert entry["rows"] == len(_bundle(workspace, name)), name

    states = _bundle(workspace, "kc_states.csv").set_index(["userid", "kc_id"])
    kc1 = states.loc[(8, "KC1")]
    assert (kc1["knowledge_level"], kc1["attempt_count"], kc1["correct_count"]) == ("weak", 4, 1)
    assert (kc1["lesson_cmid"], kc1["quiz_cmid"], kc1["unit_number"], kc1["kc_order"]) == (102, 104, 1, 1)
    assert states.loc[(8, "KC3"), "unit_number"] == 2
    assert states.loc[(7, "KC1"), "knowledge_level"] == "not_assessed"

    dimensions = _bundle(workspace, "dimensions.csv").set_index(["userid", "dimension"])
    assert dimensions.loc[(10, "grammar"), "strong_kc_count"] == 1  # KC1 4/4; KC3 3/4 = developing
    assert dimensions.loc[(10, "grammar"), "developing_kc_count"] == 1
    skills = _bundle(workspace, "skills.csv")
    assert skills["unit_number"].notna().all()

    attempts = _bundle(workspace, "attempts.csv")
    retries = attempts[attempts["userid"].eq(11)]
    assert retries[["cmid", "attempt", "passed"]].values.tolist() == [[104, 1, 0], [104, 2, 1]]

    recs = _bundle(workspace, "recommendations.csv")
    assert set(recs["group"]) <= {"remediation", "prepare", "forward", "contingency"}
    branch = recs["group"].eq("contingency")
    assert recs.loc[branch, "trigger_cmid"].notna().all() and recs.loc[~branch, "trigger_cmid"].isna().all()
    new_learner = recs[recs["userid"].eq(7) & ~branch]
    assert len(new_learner) == 8  # every recommendable activity of the course


def test_learner_update_bundle_names_its_learners(workspace):
    _full_run(workspace)
    run, manifest = _refresh(workspace, [8])
    assert manifest["kind"] == KIND_LEARNER_UPDATE and manifest["learners"] == [8]
    for name in ("profiles.csv", "kc_states.csv", "recommendations.csv", "attempts.csv"):
        assert set(_bundle(run, name)["userid"]) == {8}, name


@pytest.mark.parametrize("learner", sorted(HISTORIES))
def test_a_refresh_gives_the_same_rows_as_a_full_run(workspace, learner):
    """The safety argument of per-learner refresh: no stage depends on other learners."""
    _full_run(workspace)
    run, _ = _refresh(workspace, [learner])
    for name in ("profiles.csv", "kc_states.csv", "skills.csv", "dimensions.csv",
                 "attempts.csv", "recommendations.csv"):
        full = _bundle(workspace, name)
        full = full[full["userid"].eq(learner)].reset_index(drop=True)
        mine = _bundle(run, name).reset_index(drop=True)
        pd.testing.assert_frame_equal(full, mine, check_dtype=False, obj=name)


def test_bundle_refuses_an_unknown_kind(workspace):
    _full_run(workspace)
    with pytest.raises(ValueError, match="kind"):
        build_bundle(workspace.learner_model, workspace.recommendations, workspace.data,
                     workspace.bundle, kind="partial")
    json.loads((workspace.bundle / "manifest.json").read_text())  # earlier bundle intact


def test_a_refreshed_simulated_learner_who_was_away_gets_the_full_runs_list(workspace, monkeypatch):
    """Learner 10 (simulated) stopped two weeks before another simulated
    learner: the full run measures the absence against that cohort's latest
    activity, and a refresh of learner 10 alone must do the same."""
    from tests import course_fixture

    monkeypatch.setitem(course_fixture.HISTORIES, 12, (1, [("view", 101, 1520 + 14 * 24 * 60)]))
    _full_run(workspace)
    full = _bundle(workspace, "recommendations.csv")
    full = full[full["userid"].eq(10)].reset_index(drop=True)
    assert "refresh_after_absence" in set(full["reason_code"])
    run, _ = _refresh(workspace, [10])
    pd.testing.assert_frame_equal(
        full, _bundle(run, "recommendations.csv").reset_index(drop=True), check_dtype=False
    )


def test_challenge_section_does_not_overwrite_home_unit_of_kcs(workspace):
    """A late section whose name sorts before 'Unit 1' (e.g. 'Challenge practice'
    in section 9) must never hijack a KC's home unit in kc_states.csv."""
    write_course_export(workspace.data)
    catalog_path = workspace.data / "activity_catalog.csv"
    topic_map_path = workspace.data / "kc_topic_map.csv"
    catalog = pd.read_csv(catalog_path)
    challenge_row = catalog.iloc[0].copy()
    challenge_row["course_module_id"] = 999
    challenge_row["section_id"] = 99
    challenge_row["section_number"] = 9
    challenge_row["activity_type"] = "quiz"
    challenge_row["activity_id"] = 999
    challenge_row["activity_name"] = "Challenge: KC1"
    challenge_row["topic"] = "Challenge practice"
    challenge_row["quiz_role"] = "challenge"
    pd.concat([catalog, pd.DataFrame([challenge_row])], ignore_index=True).to_csv(catalog_path, index=False)

    tmap = pd.read_csv(topic_map_path)
    extra = pd.DataFrame([{"kc_id": "KC1", "topic": "Challenge practice", "mapping_version": tmap["mapping_version"].iloc[0]}])
    # Put Challenge practice first alphabetically, matching collector output.
    pd.concat([extra, tmap], ignore_index=True).sort_values(["kc_id", "topic"]).to_csv(topic_map_path, index=False)

    run_model_stages(workspace, workspace, generated_at=GENERATED)
    states = _bundle(workspace, "kc_states.csv").set_index(["userid", "kc_id"])
    assert states.loc[(8, "KC1"), "unit_number"] == 1
    assert states.loc[(8, "KC1"), "topic"] == "Unit 1: Routines"


def test_offline_workspace_error_omits_missing_source(tmp_path):
    from moodle_sync.bundle import _refuse_offline_workspace

    data_dir = tmp_path / "frozen"
    data_dir.mkdir()
    (data_dir / "collection_manifest.json").write_text(
        json.dumps({"course_id": 13, "offline_only": True}), encoding="utf-8"
    )
    with pytest.raises(ValueError) as exc_info:
        _refuse_offline_workspace(data_dir)
    message = str(exc_info.value)
    assert "(None)" not in message
    assert "offline replay workspace;" in message

    (data_dir / "collection_manifest.json").write_text(
        json.dumps({"course_id": 2001, "offline_only": True, "source": "ednet-kt3"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"offline replay workspace \(ednet-kt3\);"):
        _refuse_offline_workspace(data_dir)
