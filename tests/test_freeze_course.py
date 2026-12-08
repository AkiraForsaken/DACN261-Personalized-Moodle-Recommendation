"""experiments.freeze_course: the frozen copy holds simulated learners only."""

import json

import pandas as pd
import pytest

from experiments import freeze_course


def _workspace(root):
    source = root / "courses" / "local" / "99"
    (source / "data").mkdir(parents=True)
    (source / "knowledge" / "knowledge_states").mkdir(parents=True)
    (source / "kt").mkdir()
    pd.DataFrame({"learner_id": ["7", "8"], "is_simulated": [0, 1]}).to_csv(
        source / "data" / "learner_roster.csv", index=False)
    pd.DataFrame({"learner_id": ["7", "8"], "correct": [1, 0]}).to_csv(
        source / "data" / "question_answer_events.csv", index=False)
    (source / "data" / "collection_manifest.json").write_text("{}")
    (source / "data" / "simulation_manifest.json").write_text(
        json.dumps({"cohort": "mixed", "real_learners": 1}))
    (source / "course.json").write_text("{}")
    (source / "knowledge" / "active_model.json").write_text("{}")
    pd.DataFrame({"learner_id": ["7", "8"], "source_population": ["moodle_collector", "simulated"]}).to_csv(
        source / "knowledge" / "knowledge_states" / "learner_kc_state.csv", index=False)
    return source


def test_the_frozen_copy_drops_real_learners_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze_course, "ROOT", tmp_path)
    _workspace(tmp_path)
    target = freeze_course.freeze(99)
    # The live knowledge states (which hold real accounts) are not copied:
    # the experiments re-estimate them from data/.
    assert not (target / "knowledge" / "knowledge_states").exists()
    assert (target / "knowledge" / "active_model.json").is_file()
    events = pd.read_csv(target / "data" / "question_answer_events.csv", dtype=str)
    assert events["learner_id"].tolist() == ["8"]
    simulation = json.loads((target / "data" / "simulation_manifest.json").read_text())
    assert simulation["cohort"] == "simulated" and simulation["real_learners"] == 0


def test_freezing_onto_the_source_site_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze_course, "ROOT", tmp_path)
    source = _workspace(tmp_path)
    with pytest.raises(SystemExit, match="must differ"):
        freeze_course.freeze(99, from_site="local", to_site="local")
    assert (source / "data" / "learner_roster.csv").exists()
