import json

import pandas as pd
import pytest

from knowledge_engine import bkt, config, deep, phase, simulator
from knowledge_engine.estimate import EstimatorDecision, estimate, resolve_estimator
from knowledge_engine.schemas import KNOWLEDGE_STATE_COLUMNS, validate_states
from collector.collect_question_answers import ANSWER_EVENT_COLUMNS, ROSTER_COLUMNS


def _course_dir(path, events=(), roster=("7", "8")):
    """A minimal collector export: catalog, roster and (optionally) answers."""
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "kc_id": ["KC-G1", "KC-V1"],
            "kc_name": ["Present simple", "Routine words"],
            "kc_dimension": ["Grammar", "vocabulary"],
            "learning_objective": ["", ""],
        }
    ).to_csv(path / "kc_catalog.csv", index=False)
    pd.DataFrame(
        {"learner_id": list(roster), "course_id": 2, "enrol_start_unix": 0, "enrol_end_unix": 0}
    ).to_csv(path / "learner_roster.csv", index=False)
    if events:
        rows = [
            {
                "learner_id": learner,
                "event_index": index,
                "item_id": f"moodle-qbe:{index}",
                "kc_id": kc,
                "kc_dimension": "grammar" if kc == "KC-G1" else "vocabulary",
                "event_type": "answer",
                "timestamp": timestamp,
                "correct": correct,
                "mapping_version": "map-1",
            }
            for learner, index, kc, timestamp, correct in events
        ]
        pd.DataFrame(rows).to_csv(path / "question_answer_events.csv", index=False)
    return path


# ------------------------------------------------------------------------ BKT
def test_bkt_step_matches_hand_computed_values():
    params = bkt.BKTParams(p_init=0.3, p_learn=0.1, p_slip=0.1, p_guess=0.25)

    predicted, posterior, nxt = bkt.bkt_step(0.3, True, params)
    assert predicted == pytest.approx(0.3 * 0.9 + 0.7 * 0.25)
    assert posterior == pytest.approx(0.27 / 0.445)
    assert nxt == pytest.approx(posterior + (1 - posterior) * 0.1)

    _, wrong_posterior, _ = bkt.bkt_step(0.3, False, params)
    assert wrong_posterior == pytest.approx(0.03 / 0.555)
    assert wrong_posterior < 0.3 < posterior


def test_bkt_prediction_never_uses_the_answer_it_predicts():
    first = bkt.next_answer_predictions(["a", "a", "b"], [1, 1, 0])
    flipped = bkt.next_answer_predictions(["a", "a", "b"], [1, 0, 1])

    prior = bkt.predicted_correct(bkt.DEFAULT_PARAMS.p_init)
    assert first[0] == pytest.approx(prior)  # nothing seen yet on KC a
    assert first[2] == pytest.approx(prior)  # KC b is independent of KC a
    assert first[1] > prior  # one right answer on KC a raised its estimate
    assert first[:2] == flipped[:2]  # changing answer 2 cannot change prediction 2


def test_invalid_bkt_parameters_are_rejected():
    with pytest.raises(ValueError, match="p_slip \\+ p_guess"):
        bkt.BKTParams(p_slip=0.6, p_guess=0.5)


def test_estimate_gives_every_enrolled_learner_a_row_per_kc(tmp_path):
    data_dir = _course_dir(
        tmp_path / "data",
        events=[("7", 1, "KC-G1", 100, 1), ("7", 2, "KC-G1", 200, 1), ("7", 3, "KC-V1", 300, 0)],
    )

    states = estimate(data_dir, tmp_path / "states", active_model_file=tmp_path / "none.json")

    assert list(states.columns) == KNOWLEDGE_STATE_COLUMNS
    assert len(states) == 4  # 2 learners x 2 KCs
    assert states["source_population"].eq(config.MOODLE_POPULATION).all()
    assert states["estimator_phase"].eq(1).all()
    assert states["mapping_version"].eq("map-1").all()
    by_key = states.set_index(["learner_id", "kc_id"])
    grammar = by_key.loc[("7", "KC-G1")]
    assert grammar["attempt_count"] == 2
    assert grammar["observed_accuracy"] == 1.0
    assert grammar["p_mastery"] > bkt.DEFAULT_PARAMS.p_init
    assert grammar["kc_dimension"] == "grammar"  # normalised from the catalog's "Grammar"
    assert by_key.loc[("7", "KC-V1"), "p_mastery"] < bkt.DEFAULT_PARAMS.p_init
    # Learner 8 is enrolled but has answered nothing: priors, flagged as such.
    new_learner = by_key.loc["8"]
    assert new_learner["state_status"].eq("cold_start").all()
    assert new_learner["attempt_count"].eq(0).all()
    assert new_learner["observed_accuracy"].isna().all()
    assert new_learner["p_mastery"].eq(bkt.DEFAULT_PARAMS.p_init).all()
    manifest = json.loads((tmp_path / "states" / config.MANIFEST_FILE_NAME).read_text())
    assert manifest["estimator"] == "bkt"
    assert manifest["state_status_counts"] == {"cold_start": 2, "estimated": 2}


def test_estimate_works_for_a_course_with_no_answers_at_all(tmp_path):
    states = estimate(
        _course_dir(tmp_path / "data"), tmp_path / "states", active_model_file=tmp_path / "none.json"
    )
    assert len(states) == 4
    assert states["state_status"].eq("cold_start").all()


def test_estimate_cutoff_is_inclusive_and_ignores_later_answers(tmp_path):
    data_dir = _course_dir(
        tmp_path / "data",
        events=[("7", 1, "KC-G1", 100, 1), ("7", 2, "KC-G1", 200, 0)],
    )
    states = estimate(
        data_dir, tmp_path / "states", as_of=100, active_model_file=tmp_path / "none.json"
    ).set_index(["learner_id", "kc_id"])

    assert states.loc[("7", "KC-G1"), "attempt_count"] == 1
    assert states.loc[("7", "KC-G1"), "observed_accuracy"] == 1.0
    assert states["as_of"].eq("1970-01-01T00:01:40+00:00").all()


def test_answers_on_a_kc_outside_the_catalog_are_rejected(tmp_path):
    data_dir = _course_dir(tmp_path / "data", events=[("7", 1, "KC-ZZ", 100, 1)])
    with pytest.raises(ValueError, match="absent from the KC catalog"):
        estimate(data_dir, tmp_path / "states", active_model_file=tmp_path / "none.json")


def test_contract_rejects_cold_start_rows_with_evidence(tmp_path):
    states = estimate(
        _course_dir(tmp_path / "data"), tmp_path / "states", active_model_file=tmp_path / "none.json"
    )
    states.loc[0, "observed_accuracy"] = 0.0
    with pytest.raises(ValueError, match="cold-start row"):
        validate_states(states)


# --------------------------------------------------------------- phase / gate
def test_readiness_reports_each_unmet_threshold():
    catalog = pd.DataFrame({"kc_id": ["K1", "K2"], "kc_dimension": ["g", "g"]})
    events = pd.DataFrame({"learner_id": ["a", "a", "b"], "kc_id": ["K1", "K1", "K1"]})
    limits = {
        "min_learners_with_answers": 2,
        "min_answer_events": 3,
        "min_answers_per_kc": 2,
        "min_kc_coverage": 1.0,
    }

    result = phase.readiness(events, catalog, limits)
    assert not result["ready"]
    assert result["counts"]["kc_coverage"] == 0.5  # K2 has no answers
    assert len(result["unmet"]) == 1 and "KCs" in result["unmet"][0]

    assert phase.readiness(events, catalog, {**limits, "min_kc_coverage": 0.5})["ready"]
    empty = phase.readiness(events.iloc[0:0], catalog, limits)
    assert not empty["ready"] and len(empty["unmet"]) == 3


def test_gate_promotes_only_when_both_intervals_are_above_zero():
    def diffs(fitted, logistic):
        return {
            "deep - bkt_fitted": {"difference": 0.02, "ci_95": fitted},
            "deep - logistic": {"difference": 0.01, "ci_95": logistic},
        }

    promoted, reason = phase.decide_promotion(diffs([0.01, 0.03], [0.001, 0.02]))
    assert promoted is True and "bkt_fitted" in reason and "logistic" in reason
    # Beats fitted BKT but ties the logistic baseline: not promoted.
    promoted, reason = phase.decide_promotion(diffs([0.01, 0.03], [-0.004, 0.02]))
    assert promoted is False and "logistic" in reason.split("(beaten")[0]
    assert phase.decide_promotion({})[0] is False
    assert phase.decide_promotion({"deep - bkt_fitted": {"difference": 0.1, "ci_95": [0.05, 0.2]}})[0] is False


def test_training_is_not_started_when_data_is_not_ready(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("no training step may run before the data is ready")

    monkeypatch.setattr(phase, "_run", fail)
    data_dir = _course_dir(tmp_path / "data", events=[("7", 1, "KC-G1", 100, 1)])

    record = phase.train(data_dir, active_model_file=tmp_path / "active.json")

    assert record["phase"] == 1
    assert record["estimator"] == bkt.MODEL_NAME
    assert "not enough answer data" in record["reason"]
    assert phase.load_active_model(tmp_path / "active.json")["phase"] == 1


def test_promoted_model_is_only_used_for_the_data_it_was_trained_on():
    promoted = {
        "phase": 3,
        "training_population": config.SIMULATED_POPULATION,
        "mapping_version": "map-1",
        "reason": "passed the gate",
    }
    assert resolve_estimator(promoted, config.SIMULATED_POPULATION, "map-1") == (
        EstimatorDecision("deep", 3, "passed the gate")
    )
    # Never apply a model trained on simulated learners to real ones.
    real = resolve_estimator(promoted, config.MOODLE_POPULATION, "map-1")
    assert (real.estimator, real.phase) == ("bkt", 1)
    # A changed question bank means the model must be retrained first.
    changed = resolve_estimator(promoted, config.SIMULATED_POPULATION, "map-2")
    assert (changed.estimator, changed.phase) == ("bkt", 1)
    assert "retrain required" in changed.reason
    assert resolve_estimator({"phase": 2, "reason": "gate failed"}, "x", "y") == (
        EstimatorDecision("bkt", 1, "gate failed")
    )
    assert resolve_estimator(phase.load_active_model("/no/such/file.json"), "x", "y").phase == 1
    # Asking for default BKT gives stage 1 even where the deep model is entitled.
    forced = resolve_estimator(promoted, config.SIMULATED_POPULATION, "map-1", force_estimator="bkt")
    assert (forced.estimator, forced.phase) == ("bkt", 1)
    with pytest.raises(ValueError, match="cannot be forced"):
        resolve_estimator(promoted, config.MOODLE_POPULATION, "map-1", force_estimator="deep")


def _mixed_course_dir(path):
    """Two simulated learners (8, 9) and one real learner (7), all with answers."""
    data_dir = _course_dir(
        path,
        events=[
            ("7", 1, "KC-G1", 100, 1),
            ("8", 1, "KC-G1", 100, 0),
            ("9", 1, "KC-V1", 100, 1),
        ],
        roster=("7", "8", "9"),
    )
    pd.DataFrame(
        {
            "learner_id": ["7", "8", "9"],
            "course_id": 2,
            "enrol_start_unix": 0,
            "enrol_end_unix": 0,
            "is_simulated": [0, 1, 1],
        }
    ).to_csv(data_dir / "learner_roster.csv", index=False)
    (data_dir / config.SIMULATION_MANIFEST_NAME).write_text("{}", encoding="utf-8")
    return data_dir


def _promoted(tmp_path, population=config.SIMULATED_POPULATION):
    path = tmp_path / "active.json"
    path.write_text(
        json.dumps(
            {
                "phase": 3,
                "estimator": "akt",
                "training_population": population,
                "mapping_version": "map-1",
                "reason": "passed the gate",
            }
        ),
        encoding="utf-8",
    )
    return path


DEEP_CALLS = []


def _fake_deep_states(
    data_dir, work_dir, kt_dir=None, as_of=None, mapping_version=None, learner_ids=None, **_
):
    """Stand-in for the deep export: like export_states, it scores exactly the
    learners it is given, and records them."""
    DEEP_CALLS.append(list(learner_ids))
    events = phase.load_answer_events(data_dir)
    rows = bkt.estimate_states(
        events[events["learner_id"].astype(str).isin(learner_ids)],
        phase.load_kc_catalog(data_dir),
        list(learner_ids),
        "2026-01-02T00:00:00+00:00",
        mapping_version=mapping_version,
    ).copy()
    rows["model_name"] = "akt"
    rows["estimator_phase"] = deep.ESTIMATOR_PHASE
    rows["p_mastery"] = float("nan")
    return rows


def test_roster_labels_each_learner_and_old_rosters_fall_back_to_the_directory(tmp_path):
    from knowledge_engine.data import detect_population, load_roster_populations

    mixed = _mixed_course_dir(tmp_path / "mixed")
    assert load_roster_populations(mixed) == {
        "7": config.MOODLE_POPULATION,
        "8": config.SIMULATED_POPULATION,
        "9": config.SIMULATED_POPULATION,
    }
    # A roster written before is_simulated existed labels nobody.
    old = _course_dir(tmp_path / "old")
    assert load_roster_populations(old) == {}
    assert detect_population(old) == config.MOODLE_POPULATION
    assert detect_population(mixed) == config.SIMULATED_POPULATION


def test_real_learner_in_a_mixed_cohort_is_not_scored_by_the_simulated_model(
    tmp_path, monkeypatch
):
    """The bug this guards: one SIM- account made every learner 'simulated'."""
    data_dir = _mixed_course_dir(tmp_path / "data")
    monkeypatch.setattr(deep, "estimate_states", _fake_deep_states)
    DEEP_CALLS.clear()

    states = estimate(
        data_dir, tmp_path / "states", active_model_file=_promoted(tmp_path)
    )
    # The real learner 7 is never handed to the simulated-trained model.
    assert DEEP_CALLS == [["8", "9"]]

    assert not states.duplicated(["learner_id", "kc_id"]).any()
    assert len(states) == 6  # 3 learners x 2 KCs, each learner scored once
    real = states[states["learner_id"].eq("7")]
    assert real["source_population"].eq(config.MOODLE_POPULATION).all()
    assert real["estimator_phase"].eq(1).all()
    assert real["model_name"].eq(bkt.MODEL_NAME).all()
    simulated = states[states["learner_id"].isin(["8", "9"])]
    assert simulated["source_population"].eq(config.SIMULATED_POPULATION).all()
    assert simulated["estimator_phase"].eq(3).all()
    assert simulated["model_name"].eq("akt").all()

    manifest = json.loads((tmp_path / "states" / config.MANIFEST_FILE_NAME).read_text())
    assert manifest["source_population"] == config.MIXED_COHORT
    assert manifest["estimator"] == "mixed"
    by_population = manifest["by_population"]
    assert by_population[config.SIMULATED_POPULATION]["estimator"] == "deep"
    assert by_population[config.SIMULATED_POPULATION]["learners"] == 2
    assert by_population[config.MOODLE_POPULATION]["estimator"] == "bkt"
    assert "not 'moodle_collector'" in by_population[config.MOODLE_POPULATION][
        "estimator_reason"
    ]


def test_trained_bkt_rows_carry_the_trained_stage_only_for_their_population(tmp_path):
    """Fitted BKT on simulated learners: stage 2 for them, cold start (1) for
    the real account, which keeps default BKT."""
    data_dir = _mixed_course_dir(tmp_path / "data")
    kt_dir = tmp_path / "kt"
    (kt_dir / "artifacts").mkdir(parents=True)
    (kt_dir / "artifacts" / "bkt_fitted.json").write_text(json.dumps({
        "params_by_kc": {"KC-G1": {"p_init": 0.5, "p_learn": 0.1, "p_slip": 0.1,
                                   "p_guess": 0.2, "p_forget": 0.0}}
    }))
    active = tmp_path / "active.json"
    active.write_text(json.dumps({
        "phase": 2, "estimator": "bkt_fitted",
        "training_population": config.SIMULATED_POPULATION,
        "mapping_version": "map-1", "bkt_parameters_file": "artifacts/bkt_fitted.json",
        "reason": "AKT not promoted; fitted BKT beats default BKT",
    }))

    states = estimate(data_dir, tmp_path / "states", active_model_file=active, kt_dir=kt_dir)
    by_learner = states.groupby("learner_id")["estimator_phase"].unique()
    assert list(by_learner["7"]) == [1]
    assert list(by_learner["8"]) == [2] and list(by_learner["9"]) == [2]
    simulated = states[states["learner_id"].eq("8")]
    assert simulated["model_version"].eq(bkt.FITTED_MODEL_VERSION).all()
    manifest = json.loads((tmp_path / "states" / config.MANIFEST_FILE_NAME).read_text())
    assert manifest["by_population"][config.SIMULATED_POPULATION]["estimator"] == "bkt_fitted"
    assert manifest["by_population"][config.SIMULATED_POPULATION]["estimator_phase"] == 2
    assert manifest["by_population"][config.MOODLE_POPULATION]["estimator_phase"] == 1

    # Default BKT requested explicitly (the offline replay): cold start for all.
    forced = estimate(data_dir, tmp_path / "forced", active_model_file=active,
                      kt_dir=kt_dir, force_estimator="bkt")
    assert forced["estimator_phase"].eq(1).all()


def test_bkt_can_be_forced_over_a_promoted_model(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("the deep model must not run when BKT is forced")

    monkeypatch.setattr(deep, "estimate_states", fail)
    states = estimate(
        _mixed_course_dir(tmp_path / "data"),
        tmp_path / "states",
        active_model_file=_promoted(tmp_path),
        force_estimator="bkt",
    )
    assert states["estimator_phase"].eq(1).all()
    assert set(states["source_population"]) == {
        config.MOODLE_POPULATION,
        config.SIMULATED_POPULATION,
    }
    with pytest.raises(ValueError, match="force_estimator"):
        estimate(tmp_path / "data", tmp_path / "states", force_estimator="dkt")


def test_training_uses_one_population_and_never_pools_real_and_simulated(
    tmp_path, monkeypatch
):
    data_dir = _mixed_course_dir(tmp_path / "data")
    events = phase.load_answer_events(data_dir)
    split = phase.events_by_population(data_dir, events)

    assert set(split) == {config.MOODLE_POPULATION, config.SIMULATED_POPULATION}
    assert set(split[config.SIMULATED_POPULATION]["learner_id"]) == {"8", "9"}
    assert set(split[config.MOODLE_POPULATION]["learner_id"]) == {"7"}
    assert phase.training_population(split) == config.SIMULATED_POPULATION
    assert (
        phase.training_population(split, config.MOODLE_POPULATION)
        == config.MOODLE_POPULATION
    )
    assert phase.training_population([config.MOODLE_POPULATION]) == config.MOODLE_POPULATION
    with pytest.raises(ValueError, match="No 'simulated' learners"):
        phase.training_population([config.MOODLE_POPULATION], config.SIMULATED_POPULATION)

    # The file handed to the deep toolkit holds the training population only.
    training_file = phase._training_events_file(
        data_dir, split[config.SIMULATED_POPULATION], len(events), tmp_path / "prepared"
    )
    assert set(pd.read_csv(training_file, dtype=str)["learner_id"]) == {"8", "9"}
    # With a single population the collector's own file is used unchanged.
    assert (
        phase._training_events_file(data_dir, events, len(events), tmp_path / "prepared")
        == data_dir / "question_answer_events.csv"
    )

    status = phase.status(data_dir, active_model_file=tmp_path / "none.json")
    assert status["population"] == config.MIXED_COHORT
    assert status["training_population"] == config.SIMULATED_POPULATION
    assert (
        status["readiness_by_population"][config.MOODLE_POPULATION]["counts"][
            "learners_with_answers"
        ]
        == 1
    )
    record = phase.train(data_dir, active_model_file=tmp_path / "active.json")
    assert record["phase"] == 1  # not ready: nothing was trained
    assert record["training_population"] == config.SIMULATED_POPULATION
    assert record["readiness"]["counts"]["learners_with_answers"] == 2


def test_deep_export_is_renamed_to_the_same_contract():
    deep_export = pd.DataFrame(
        {
            "learner_id": ["7", "7"],
            "split": ["test", "test"],
            "kc_id": ["KC-G1", "KC-V1"],
            "kc_dimension": ["grammar", "vocabulary"],
            "attempt_count": [3, 0],
            "observed_accuracy": [2 / 3, None],
            "predicted_correctness": [0.7, 0.5],
            "predicted_correctness_10q": [0.7, 0.5],
            "last_attempt_at": ["2026-01-01T00:00:00+00:00", None],
            "model_name": "akt",
            "model_version": "moodle_kt-akt-seed42",
            "checkpoint_id": "moodle_kt-akt-seed42",
            "checkpoint_sha256": "abc",
            "inference_timestamp": "2026-01-02T00:00:00+00:00",
            "as_of": None,
            "evidence_count": [3, 0],
            "evidence_tier": ["moderate", "none"],
            "prediction_question_count": [10, 10],
            "sensitivity_question_count": [10, 10],
            "aggregation_method": "mean",
            "state_status": ["estimated", "cold_start"],
        }
    )

    states = deep.to_contract(deep_export, "map-1", config.MOODLE_POPULATION)

    assert list(states.columns) == KNOWLEDGE_STATE_COLUMNS
    assert states["estimator_phase"].eq(3).all()
    assert states["p_mastery"].isna().all()  # the deep model has no such quantity


# ------------------------------------------------------------------ simulator
def test_simulator_writes_collector_schemas_and_is_reproducible(tmp_path):
    first = simulator.simulate(tmp_path / "a", n_learners=40, seed=3)
    assert 0.5 < first["ceiling_auc"] <= 1.0
    simulator.simulate(tmp_path / "b", n_learners=40, seed=3)
    simulator.simulate(tmp_path / "c", n_learners=40, seed=4)

    events = pd.read_csv(tmp_path / "a" / "question_answer_events.csv")
    roster = pd.read_csv(tmp_path / "a" / "learner_roster.csv")
    assert list(events.columns) == ANSWER_EVENT_COLUMNS
    assert list(roster.columns) == ROSTER_COLUMNS
    assert len(roster) == 40 and first["simulated"] is True
    assert events["learner_id"].str.startswith("sim-").all()
    assert events["correct"].isin([0, 1]).all()
    # Partial credit is never counted as correct, as in the collector.
    assert events.loc[events["raw_fraction"].lt(1.0), "correct"].eq(0).all()
    assert not events.duplicated(["learner_id", "event_index"]).any()
    assert events.groupby("learner_id")["timestamp"].is_monotonic_increasing.all()
    same = (tmp_path / "b" / "question_answer_events.csv").read_bytes()
    assert (tmp_path / "a" / "question_answer_events.csv").read_bytes() == same
    assert (tmp_path / "c" / "question_answer_events.csv").read_bytes() != same


def test_simulated_data_is_labelled_and_never_overwrites_collector_data(tmp_path):
    simulator.simulate(tmp_path / "sim", n_learners=20, seed=1)
    states = estimate(tmp_path / "sim", tmp_path / "states", active_model_file=tmp_path / "none.json")
    assert states["source_population"].eq(config.SIMULATED_POPULATION).all()

    real = _course_dir(tmp_path / "real", events=[("7", 1, "KC-G1", 100, 1)])
    with pytest.raises(ValueError, match="refusing to overwrite"):
        simulator.simulate(real, n_learners=5)
    with pytest.raises(ValueError, match="must differ"):
        simulator.simulate(tmp_path / "sim", course_dir=tmp_path / "sim")


def test_simulator_can_reuse_a_real_course_catalog(tmp_path):
    course = _course_dir(tmp_path / "course")
    pd.DataFrame(
        {
            "question_bank_entry_id": ["10", "11", "20"],
            "kc_id": ["KC-G1", "KC-G1", "KC-V1"],
            "kc_dimension": ["grammar", "grammar", "vocabulary"],
            "mapping_version": "qcat-abc",
            "mapping_source": "moodle_question_category",
        }
    ).to_csv(course / "moodle_question_kc_map.csv", index=False)

    simulator.simulate(tmp_path / "sim", course_dir=course, n_learners=15, seed=2)

    events = pd.read_csv(tmp_path / "sim" / "question_answer_events.csv")
    assert set(events["kc_id"]) <= {"KC-G1", "KC-V1"}
    assert set(events["item_id"]) <= {"moodle-qbe:10", "moodle-qbe:11", "moodle-qbe:20"}
    assert events["mapping_version"].eq("qcat-abc").all()


def test_simulator_never_deletes_a_moodle_export_that_holds_simulated_accounts(tmp_path):
    """The collector writes its own simulation_manifest.json into an export
    with SIM- accounts; that file must not count as the simulator's mark."""
    export = _course_dir(tmp_path / "export", events=[("7", 1, "KC-G1", 100, 1)])
    (export / "simulation_manifest.json").write_text(json.dumps({"simulated": True, "cohort": "mixed"}))
    (export / "collection_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        simulator.simulate(export, n_learners=5)
    assert (export / "collection_manifest.json").exists()
    # Its own output is still replaced on a rerun.
    simulator.simulate(tmp_path / "sim", n_learners=5, seed=1)
    simulator.simulate(tmp_path / "sim", n_learners=6, seed=1)
    assert json.loads((tmp_path / "sim" / "simulation_manifest.json").read_text())["course_source"]


def test_a_promoted_model_scores_only_the_learners_of_this_export(tmp_path, monkeypatch):
    """A per-learner refresh holds one learner: the deep export is asked for
    that learner only, not the rest of its training split."""
    data_dir = _course_dir(tmp_path / "one", events=[("8", 1, "KC-G1", 100, 0)], roster=("8",))
    pd.DataFrame({"learner_id": ["8"], "course_id": 2, "enrol_start_unix": 0,
                  "enrol_end_unix": 0, "is_simulated": [1]}).to_csv(
        data_dir / "learner_roster.csv", index=False)
    (data_dir / config.SIMULATION_MANIFEST_NAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(deep, "estimate_states", _fake_deep_states)
    DEEP_CALLS.clear()

    states = estimate(data_dir, tmp_path / "states", active_model_file=_promoted(tmp_path))
    assert DEEP_CALLS == [["8"]]
    assert set(states["learner_id"]) == {"8"}


def test_a_missing_fitted_bkt_file_fails_instead_of_falling_back_silently(tmp_path):
    active = tmp_path / "active.json"
    active.write_text(json.dumps({
        "phase": 2, "estimator": "bkt_fitted",
        "training_population": config.SIMULATED_POPULATION,
        "mapping_version": "map-1", "bkt_parameters_file": "artifacts/bkt_fitted.json",
    }))
    with pytest.raises(FileNotFoundError, match="bkt_fitted.json"):
        estimate(_mixed_course_dir(tmp_path / "data"), tmp_path / "states",
                 active_model_file=active, kt_dir=tmp_path / "kt")


def test_an_unready_run_on_real_learners_keeps_the_trained_record_and_reports_no_ceiling(tmp_path):
    data_dir = _mixed_course_dir(tmp_path / "data")
    (data_dir / config.SIMULATION_MANIFEST_NAME).write_text(json.dumps({"ceiling_auc": 0.8}))
    active = tmp_path / "active.json"
    trained = {"phase": 2, "estimator": "bkt_fitted", "mapping_version": "map-1",
               "training_population": config.SIMULATED_POPULATION}
    active.write_text(json.dumps(trained))
    with pytest.raises(ValueError, match="kept unchanged"):
        phase.train(data_dir, active, tmp_path / "kt", population=config.MOODLE_POPULATION)
    assert json.loads(active.read_text()) == trained

    fresh = tmp_path / "fresh.json"
    record = phase.train(data_dir, fresh, tmp_path / "kt", population=config.MOODLE_POPULATION)
    assert record["phase"] == 1 and record["oracle_auc_all_answers"] is None
    simulated = phase.train(data_dir, tmp_path / "sim.json", tmp_path / "kt",
                            population=config.SIMULATED_POPULATION)
    assert simulated["oracle_auc_all_answers"] == 0.8


def test_a_retrain_starts_without_the_previous_checkpoints(tmp_path):
    from knowledge_engine.phase import _clear_previous_training

    artifacts = tmp_path / "kt" / "artifacts"
    for stale in ("akt/seed43", "evaluation/predictions"):
        (artifacts / stale).mkdir(parents=True)
        (artifacts / stale / "x.txt").write_text("old")
    (artifacts / "bkt_fitted.json").write_text("{}")
    _clear_previous_training(tmp_path / "kt")
    assert not (artifacts / "akt").exists()
    assert not (artifacts / "evaluation" / "predictions").exists()
    assert (artifacts / "bkt_fitted.json").exists()


def test_a_kc_no_training_learner_answered_is_found_before_promotion(tmp_path):
    """The deep model cannot score such a KC, so the gate must not promote it."""
    import pandas as pd

    from knowledge_engine.phase import kcs_without_training_answers

    (tmp_path / "pykt").mkdir()
    (tmp_path / "processed").mkdir()
    pd.DataFrame({"fold": [0, 1], "questions": ["0,1,-1", "2,-1,-1"]}).to_csv(
        tmp_path / "pykt" / "train_valid.csv", index=False)
    pd.DataFrame({"item_id": ["q0", "q1", "q2"], "questions": [0, 1, 2], "kc_id": ["A", "A", "B"]}).to_csv(
        tmp_path / "processed" / "question_map.csv", index=False)
    pd.DataFrame({"kc_id": ["A", "B"]}).to_csv(tmp_path / "processed" / "concept_map.csv", index=False)
    data_config = {"dpath": str(tmp_path / "pykt"), "train_valid_file": "train_valid.csv",
                   "mapping_dir": str(tmp_path / "processed")}
    # Question 2 (KC B) is answered only by a validation learner (fold 1).
    assert kcs_without_training_answers(data_config) == ["B"]
