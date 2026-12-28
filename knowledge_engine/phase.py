"""Which estimator is in charge: readiness, training, and the promotion gate.

Three estimator stages (stored as ``phase`` 1-3 in the decision record):

    cold start  not enough answers                       -> default BKT
    trained     enough answers: BKT is fitted per KC on  -> fitted BKT
                the training learners and a deep model is   (default BKT if
                trained, but the deep model has not beaten  fitting does not
                both fitted BKT and the logistic baseline   help)
    promoted    the deep model beat both on held-out     -> deep model
                learners: the lower bound of each paired    (probabilities
                learner-bootstrap 95 % interval of the AUC  temperature-scaled
                difference is above zero                    on validation)

All predictors are scored on exactly the deep model's held-out targets
(``opponents.py``).

The decision is recorded in the course workspace's
``knowledge/active_model.json``; the course's deep model lives in its ``kt/``
folder (see course_workspace). Retraining is a
full retrain through the same gate: new questions change the model's
vocabulary, so a promoted model is never patched in place.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .bkt import DEFAULT_PARAMS, MODEL_NAME as BKT_MODEL_NAME, next_answer_predictions
from .data import (
    ANSWER_EVENTS_FILE,
    QUESTION_KC_MAP_FILE,
    cohort_label,
    current_mapping_version,
    detect_population,
    load_answer_events,
    load_kc_catalog,
    load_roster_populations,
    sha256_file,
)


def _write_json_atomic(path, payload):
    """Write JSON atomically via a sibling temp file, fsync, and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

KT_DIR = config.PROJECT_ROOT / "knowledge_tracing"
# Inside a course's kt/ folder: the prepared answer sequences and maps.
PREPARED_SUBDIR = "processed"
DEEP_MODEL = "akt"  # the only model the inference path supports

# Names of the stages stored as ``phase`` 1-3 in the decision record.
STAGE_NAMES = {1: "cold start", 2: "trained", 3: "promoted"}


def stage_name(phase) -> str:
    return STAGE_NAMES.get(phase, f"stage {phase}")


def default_thresholds():
    return {
        "min_learners_with_answers": config.MIN_LEARNERS_WITH_ANSWERS,
        "min_answer_events": config.MIN_ANSWER_EVENTS,
        "min_answers_per_kc": config.MIN_ANSWERS_PER_KC,
        "min_kc_coverage": config.MIN_KC_COVERAGE,
    }


def readiness(events, kc_catalog, thresholds=None):
    """Is there enough answer data to attempt deep-model training?"""
    limits = {**default_thresholds(), **(thresholds or {})}
    per_kc = events.groupby("kc_id").size() if len(events) else {}
    catalog_kcs = kc_catalog["kc_id"].astype(str).tolist()
    covered = sum(
        1
        for kc in catalog_kcs
        if int(dict(per_kc).get(kc, 0)) >= limits["min_answers_per_kc"]
    )
    counts = {
        "learners_with_answers": (
            int(events["learner_id"].nunique()) if len(events) else 0
        ),
        "answer_events": int(len(events)),
        "catalog_kcs": len(catalog_kcs),
        "kcs_with_enough_answers": covered,
        "kc_coverage": round(covered / len(catalog_kcs), 4) if catalog_kcs else 0.0,
    }
    unmet = []
    if counts["learners_with_answers"] < limits["min_learners_with_answers"]:
        unmet.append(
            f"{counts['learners_with_answers']} learners with answers "
            f"(need {limits['min_learners_with_answers']})"
        )
    if counts["answer_events"] < limits["min_answer_events"]:
        unmet.append(
            f"{counts['answer_events']} answer events (need {limits['min_answer_events']})"
        )
    if counts["kc_coverage"] < limits["min_kc_coverage"]:
        unmet.append(
            f"{counts['kc_coverage']:.0%} of KCs have {limits['min_answers_per_kc']}+ "
            f"answers (need {limits['min_kc_coverage']:.0%})"
        )
    return {"ready": not unmet, "counts": counts, "thresholds": limits, "unmet": unmet}


GATE_RULE = (
    "deep model promoted only if the lower bound of the paired learner-bootstrap "
    "95 % interval of its AUC difference is above zero against fitted BKT and "
    "against the logistic baseline"
)


def kcs_without_training_answers(data_config):
    """KC ids of the course map with no question answered in the training fold."""
    import pandas as pd

    sys.path.insert(0, str(KT_DIR))
    from export_states import load_training_question_ids

    mapping_dir = Path(data_config.get("mapping_dir") or Path(data_config["dpath"]).parent)
    questions = pd.read_csv(mapping_dir / "question_map.csv", dtype={"kc_id": str})
    concepts = pd.read_csv(mapping_dir / "concept_map.csv", dtype={"kc_id": str})
    trained = load_training_question_ids(data_config)
    supported = set(questions.loc[questions["questions"].isin(trained), "kc_id"])
    return sorted(set(concepts["kc_id"]) - supported)


def decide_promotion(differences, opponents=("bkt_fitted", "logistic")):
    """Promote the deep model only if it beats every opponent beyond sampling noise.

    ``differences``: {"deep - <opponent>": {"difference", "ci_95": [low, high]}}.
    Returns (promoted, reason).
    """
    if not differences:
        return False, "gate metrics are unavailable"
    failed, passed = [], []
    for opponent in opponents:
        entry = differences.get(f"deep - {opponent}")
        if entry is None:
            return False, f"no comparison with {opponent}"
        if entry.get("ci_95") is None:
            return False, f"no interval against {opponent} (too few test learners)"
        low, high = entry["ci_95"]
        text = f"{opponent}: {entry['difference']:+.4f} [{low:+.4f}, {high:+.4f}]"
        (passed if low > 0 else failed).append(text)
    if not failed:
        return True, "deep model beats every opponent (AUC difference, 95 % CI): " + "; ".join(passed)
    return False, (
        "deep model not promoted; interval not above zero against "
        + "; ".join(failed)
        + (f" (beaten: {'; '.join(passed)})" if passed else "")
    )


def course_kt_dir(active_model_file):
    """The course's ``kt/`` folder next to its ``knowledge/active_model.json``.

    This is the course-workspace layout (``<course>/knowledge/active_model.json``
    and ``<course>/kt/``), so the model a decision refers to is found from the
    decision itself.
    """
    return Path(active_model_file).resolve().parent.parent / "kt"


def load_active_model(path):
    """The current decision; a missing record (or ``path=None``) means cold start (default BKT)."""
    if path is None or not Path(path).is_file():
        return {
            "phase": 1,
            "estimator": BKT_MODEL_NAME,
            "reason": "no training has been run",
        }
    return json.loads(Path(path).read_text(encoding="utf-8"))


def events_by_population(data_dir, events):
    """Split answer events by their learner's population.

    Returns ``{population: events}`` with an entry for every population that
    has a roster learner or an answer; a directory with neither gets one empty
    entry for its default population.
    """
    labelled = load_roster_populations(data_dir)
    default = detect_population(data_dir)
    of_event = events["learner_id"].astype(str).map(lambda lid: labelled.get(lid, default))
    present = set(labelled.values()) | set(of_event.unique()) or {default}
    return {
        population: events[of_event.eq(population).to_numpy()]
        for population in sorted(present)
    }


def training_population(populations, requested=None):
    """Which population ``train`` uses: one model is trained on one population.

    A model is trained on one learner group (real or simulated learners of
    the course), never on both. With both present, the simulated group is the
    default (it is what the pipeline demonstration
    trains on); real learners keep BKT until ``--population moodle_collector``
    passes the readiness check and the gate on their own answers.
    """
    populations = sorted(populations)
    if requested is not None:
        if requested not in populations:
            raise ValueError(
                f"No {requested!r} learners in this data directory "
                f"(populations present: {populations})"
            )
        return requested
    if len(populations) == 1:
        return populations[0]
    return config.SIMULATED_POPULATION


def status(data_dir, active_model_file):
    """Live readiness of ``data_dir`` next to the recorded decision.

    ``readiness`` is that of the population ``train`` would use by default;
    ``readiness_by_population`` lists every population in the directory.
    """
    catalog = load_kc_catalog(data_dir)
    split = events_by_population(data_dir, load_answer_events(data_dir))
    by_population = {
        population: readiness(events, catalog) for population, events in split.items()
    }
    default = training_population(split)
    return {
        "data_dir": str(data_dir),
        "population": cohort_label(split),
        "training_population": default,
        "readiness": by_population[default],
        "readiness_by_population": by_population,
        "active_model": load_active_model(active_model_file),
    }


def deep_test_targets(data_config, params=DEFAULT_PARAMS):
    """The deep model's held-out targets, one row each, with BKT's score.

    Reads the pyKT test file (held-out learners, one row per window) and, like
    ``knowledge_tracing.evaluate.baseline_scores``, skips each row's first
    answer and padded positions. BKT starts from its prior in every window, as
    the deep model starts without earlier context. Rows are in the order pyKT
    dumps its predictions: ``test_row`` (window), then position.

    Columns: test_row, learner_id, position (index among the window's valid
    answers), question, concept, response, bkt.
    """
    import pandas as pd

    sys.path.insert(0, str(KT_DIR))
    from evaluate import seq_lists

    test = pd.read_csv(Path(data_config["dpath"]) / data_config["test_file"])
    rows = []
    for test_row, (_, row) in enumerate(test.iterrows()):
        questions = seq_lists(row, "questions")
        concepts = seq_lists(row, "concepts")
        responses = seq_lists(row, "responses")
        masks = seq_lists(row, "selectmasks")
        valid = [i for i, mask in enumerate(masks) if mask != -1]
        scores = next_answer_predictions(
            [concepts[i] for i in valid], [responses[i] for i in valid], params
        )
        learner = str(row["learner_id"]) if "learner_id" in test.columns else str(row["uid"])
        for position in range(1, len(valid)):
            i = valid[position]
            rows.append((test_row, learner, position, questions[i], concepts[i],
                         responses[i], scores[position]))
    targets = pd.DataFrame(rows, columns=[
        "test_row", "learner_id", "position", "question", "concept", "response", "bkt",
    ])
    targets.attrs["n_test_rows"] = int(len(test))
    return targets


def bkt_metrics_on_deep_test_split(data_config, params=DEFAULT_PARAMS):
    """Score BKT on exactly the targets the deep model is evaluated on."""
    import numpy as np

    sys.path.insert(0, str(KT_DIR))
    from evaluate import metrics_for

    targets = deep_test_targets(data_config, params)
    metrics = metrics_for(targets["response"].to_numpy(), np.asarray(targets["bkt"], dtype=float))
    return {**metrics, "n_targets": len(targets), "n_test_rows": targets.attrs["n_test_rows"]}


def _simulator_ceiling_auc(data_dir):
    """The generator's AUC over *all* its answers, when the simulator recorded one.

    Not comparable with the gate's AUCs (other answers); ``oracle`` computes the
    same-target value. Kept as ``oracle_auc_all_answers`` in the record.
    """
    for name in (config.SIMULATION_MANIFEST_NAME, config.PLAN_MANIFEST_NAME):
        path = Path(data_dir) / name
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8")).get("ceiling_auc")
            if value is not None:
                return value
    return None


def _training_events_file(data_dir, events, total_events, prepared_dir):
    """The answer-event CSV the deep toolkit trains on.

    The collector's own file when every answer belongs to the training
    population. In a mixed cohort, a copy holding only that population's rows
    (same columns), so other learners' answers never reach the training set.
    """
    source = Path(data_dir) / ANSWER_EVENTS_FILE
    if len(events) == total_events:
        return source
    import pandas as pd

    keep = set(events["learner_id"].astype(str))
    raw = pd.read_csv(source, dtype="string", encoding="utf-8-sig")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    target = prepared_dir / "training_answer_events.csv"
    raw[raw["learner_id"].isin(keep)].to_csv(target, index=False)
    return target


BKT_FITTED_NAME = "bkt_fitted"
BKT_FITTED_FILE = "bkt_fitted.json"


def _concept_kc_ids(data_config):
    """pyKT concept index -> the course's kc_id (prepare_data's concept_map.csv)."""
    import pandas as pd

    mapping_dir = Path(data_config.get("mapping_dir") or Path(data_config["dpath"]).parent)
    concepts = pd.read_csv(mapping_dir / "concept_map.csv", dtype={"kc_id": str})
    return dict(zip(concepts["concepts"].astype(int), concepts["kc_id"]))


def _item_kc(data_config):
    import pandas as pd

    mapping_dir = Path(data_config.get("mapping_dir") or Path(data_config["dpath"]).parent)
    questions = pd.read_csv(mapping_dir / "question_map.csv").sort_values("questions")
    return questions["concepts"].to_numpy()


def run_gate(data_config, artifacts_dir, selection, kt_dir, reps=config.GATE_BOOTSTRAP_REPS):
    """Score default BKT, fitted BKT, the logistic baseline and the deep model
    on the deep model's test targets; fit the temperature on validation.

    Writes the fitted BKT parameters (keyed by kc_id) to
    ``<kt_dir>/artifacts/bkt_fitted.json``. Returns the gate numbers.
    """
    import pandas as pd

    from . import opponents

    sys.path.insert(0, str(KT_DIR))
    from evaluate import parse_predictions

    dpath = Path(data_config["dpath"])
    tv = pd.read_csv(dpath / data_config["train_valid_file"])
    test = pd.read_csv(dpath / data_config["test_file"])
    train_rows = tv[tv["fold"] == 0]

    targets = deep_test_targets(data_config)
    y = targets["response"].to_numpy()
    learners = targets["learner_id"].to_numpy()

    fitted = opponents.fit_bkt_on_train(train_rows)
    p_fitted = opponents.bkt_predictions(test, fitted)
    p_logistic, _ = opponents.crossfit_logistic(
        train_rows, test, _item_kc(data_config), data_config["num_q"], data_config["num_c"]
    )
    seed_dir = f"seed{int(selection['seed'])}"
    predictions_dir = Path(artifacts_dir) / "evaluation" / "predictions"
    y_deep, p_deep = parse_predictions(predictions_dir / f"{DEEP_MODEL}_{seed_dir}_test_predictions.txt")
    for name, values in (("fitted BKT", p_fitted), ("logistic", p_logistic), ("deep", p_deep)):
        if len(values) != len(y):
            raise RuntimeError(f"{name}: {len(values)} predictions for {len(y)} targets")
    if not (y_deep == y).all():
        raise RuntimeError("the deep model's test targets are not the gate's targets")

    gate = opponents.paired_auc_intervals(
        y,
        learners,
        {
            "deep": p_deep,
            "bkt_fitted": p_fitted,
            "logistic": p_logistic,
            "bkt_default": targets["bkt"].to_numpy(),
        },
        [("deep", "bkt_fitted"), ("deep", "logistic"), ("bkt_fitted", "bkt_default")],
        reps=reps,
    )

    valid_file = predictions_dir / f"{DEEP_MODEL}_{seed_dir}_valid_predictions.txt"
    if valid_file.is_file():
        y_valid, p_valid = parse_predictions(valid_file)
        temperature = opponents.fit_temperature(y_valid, p_valid)
        calibration = {
            "method": "temperature scaling on the validation learners",
            "temperature": round(temperature, 4),
            "validation_targets": int(len(y_valid)),
        }
        p_calibrated = opponents.apply_temperature(p_deep, temperature)
    else:
        calibration, p_calibrated = None, None
    ece = {
        "deep": round(opponents.expected_calibration_error(y, p_deep), 4),
        "deep_calibrated": (
            None if p_calibrated is None
            else round(opponents.expected_calibration_error(y, p_calibrated), 4)
        ),
        "bkt_fitted": round(opponents.expected_calibration_error(y, p_fitted), 4),
        "logistic": round(opponents.expected_calibration_error(y, p_logistic), 4),
        "bkt_default": round(opponents.expected_calibration_error(y, targets["bkt"]), 4),
    }

    kc_ids = _concept_kc_ids(data_config)
    params_file = Path(kt_dir) / "artifacts" / BKT_FITTED_FILE
    params_file.parent.mkdir(parents=True, exist_ok=True)
    fitted_by_kc = {
        kc_ids[int(concept)]: {k: round(v, 4) for k, v in vars(p).items()}
        for concept, p in fitted.items()
        if int(concept) in kc_ids
    }
    defaults = {k: v for k, v in vars(DEFAULT_PARAMS).items()}
    kcs_fitted = sum(1 for p in fitted_by_kc.values() if p != defaults)
    _write_json_atomic(params_file, {
        "method": "per-KC grid maximum likelihood on the training learners",
        "kcs_fitted": kcs_fitted,
        "kcs_kept_default": sum(1 for p in fitted_by_kc.values() if p == defaults),
        "default": defaults,
        "params_by_kc": fitted_by_kc,
    })
    return {
        **gate,
        "ece": ece,
        "calibration": calibration,
        "kcs_fitted": kcs_fitted,
        "bkt_parameters_file": str(Path("artifacts") / BKT_FITTED_FILE),
    }


def _clear_previous_training(kt_dir):
    """Remove the previous run's deep-model checkpoints and predictions.

    ``evaluate.py`` reads every ``seed*/`` folder it finds: a retrain with
    fewer seeds, or on another population, must not leave old checkpoints
    for it to score. Only folders inside the course's own ``kt/artifacts``.
    """
    artifacts = (Path(kt_dir) / "artifacts").resolve()
    if not artifacts.is_relative_to(Path(kt_dir).resolve()):
        raise ValueError(f"{artifacts} is outside {kt_dir}")
    for stale in (artifacts / DEEP_MODEL, artifacts / "evaluation" / "predictions"):
        if stale.is_dir():
            shutil.rmtree(stale)


def _run(script, *args, kt_dir):
    """Run one knowledge_tracing script for the course whose model lives in ``kt_dir``."""
    command = [sys.executable, str(KT_DIR / script), *map(str, args)]
    print(f"\n[knowledge-engine] $ {' '.join(command)}", flush=True)
    env = {**os.environ, "KT_COURSE_DIR": str(Path(kt_dir).resolve())}
    subprocess.run(command, check=True, cwd=config.PROJECT_ROOT, env=env)


def _selected_deep_run(evaluation, selection):
    """Test metrics of the checkpoint chosen on validation AUC."""
    for run in evaluation["runs"]:
        if str(run.get("model")).lower() == DEEP_MODEL and int(
            run.get("seed", -1)
        ) == int(selection["seed"]):
            return run
    raise RuntimeError("The selected checkpoint has no test evaluation")


def train(
    data_dir,
    active_model_file,
    kt_dir=None,
    epochs=None,
    seeds=(42, 43, 44),
    split_seed=20240116,
    force=False,
    population=None,
):
    """Train the course's models (fitted BKT, a deep model), then apply the gate.

    One model is trained on the answers of one learner population
    (``population``; see ``training_population`` for the default). The record
    names it, and ``estimate`` uses a promoted model for that population only.

    Returns the record written to ``active_model.json``. If the data is not
    ready (and ``force`` is false), nothing is trained and cold start is recorded.
    """
    data_dir = Path(data_dir)
    kt_dir = Path(kt_dir) if kt_dir is not None else course_kt_dir(active_model_file)
    prepared_dir = kt_dir / PREPARED_SUBDIR
    all_events = load_answer_events(data_dir)
    split = events_by_population(data_dir, all_events)
    population = training_population(split, population)
    events = split[population]
    ready = readiness(events, load_kc_catalog(data_dir))
    record = {
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "training_data_dir": str(data_dir),
        "training_population": population,
        "cohort": cohort_label(split),
        "mapping_version": current_mapping_version(data_dir, all_events),
        "readiness": ready,
        "gate_rule": GATE_RULE,
        # The generator's own AUC exists only for simulated answers; for real
        # learners there is no such bound and none is reported.
        "oracle_auc_all_answers": (
            _simulator_ceiling_auc(data_dir)
            if population == config.SIMULATED_POPULATION
            else None
        ),
    }
    if not ready["ready"] and not force:
        previous = load_active_model(active_model_file)
        if (
            int(previous.get("phase") or 1) >= 2
            and previous.get("training_population") not in (None, population)
        ):
            # One record per course: an unready run on another population
            # must not demote the model trained on the first one.
            raise ValueError(
                f"{population} learners are not ready for training ("
                + "; ".join(ready["unmet"])
                + f"); the course's trained record for {previous['training_population']} "
                "learners is kept unchanged"
            )
        record.update(
            phase=1,
            estimator=BKT_MODEL_NAME,
            reason="not enough answer data to train a deep model: "
            + "; ".join(ready["unmet"]),
        )
        _write_json_atomic(active_model_file, record)
        return record

    _clear_previous_training(kt_dir)
    events_file = _training_events_file(data_dir, events, len(all_events), prepared_dir)
    mapping_file = data_dir / QUESTION_KC_MAP_FILE
    _run(
        "prepare_data.py",
        "--dataset-name",
        config.DEEP_DATASET_NAME,
        "--input",
        events_file,
        "--question-mapping",
        mapping_file,
        "--output-dir",
        prepared_dir,
        "--seed",
        split_seed,
        kt_dir=kt_dir,
    )
    _run(
        "init_pykt_dataset.py",
        "--dataset-name",
        config.DEEP_DATASET_NAME,
        "--input",
        prepared_dir / "pykt_formatted_sequences.csv",
        kt_dir=kt_dir,
    )
    train_args = [
        "--dataset-name",
        config.DEEP_DATASET_NAME,
        "--models",
        DEEP_MODEL,
        "--seeds",
        *seeds,
    ]
    if epochs is not None:
        train_args += ["--epochs", epochs]
    _run("train.py", *train_args, kt_dir=kt_dir)
    _run(
        "evaluate.py",
        "--dataset-name",
        config.DEEP_DATASET_NAME,
        "--models",
        DEEP_MODEL,
        "--valid-dumps",
        kt_dir=kt_dir,
    )

    from knowledge_tracing.kt_common import (
        dataset_artifacts_dir,
        load_data_config,
        selected_model_path,
        use_course_kt_dir,
    )

    with use_course_kt_dir(kt_dir):
        selection = json.loads(
            selected_model_path(config.DEEP_DATASET_NAME).read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            (
                dataset_artifacts_dir(config.DEEP_DATASET_NAME)
                / "evaluation"
                / "test_comparison.json"
            ).read_text()
        )
        deep = _selected_deep_run(evaluation, selection)
        bkt = bkt_metrics_on_deep_test_split(load_data_config(config.DEEP_DATASET_NAME))
    if bkt["n_targets"] != evaluation["n_targets"]:
        raise RuntimeError(
            f"BKT was scored on {bkt['n_targets']} targets but the deep model on "
            f"{evaluation['n_targets']}; the gate needs identical targets"
        )
    with use_course_kt_dir(kt_dir):
        gate = run_gate(
            load_data_config(config.DEEP_DATASET_NAME),
            dataset_artifacts_dir(config.DEEP_DATASET_NAME),
            selection,
            kt_dir,
        )
    promoted, reason = decide_promotion(gate["differences"])
    if promoted:
        with use_course_kt_dir(kt_dir):
            unsupported = kcs_without_training_answers(load_data_config(config.DEEP_DATASET_NAME))
        if unsupported:
            # The deep model cannot score a KC none of its training learners answered:
            # promoting it would stop every later estimate of the course.
            promoted = False
            reason = (f"deep model not promoted: {len(unsupported)} KC(s) have no question answered "
                      f"by a training learner, so it could not score them ({', '.join(unsupported[:10])})")
    # Fitted BKT takes charge only if fitting changed at least one KC and its
    # unrounded held-out AUC is higher than default BKT's.
    exact = gate.get("auc_exact", gate["auc"])
    fitted_wins = gate.get("kcs_fitted", 1) > 0 and exact["bkt_fitted"] > exact["bkt_default"]
    if promoted:
        estimator = DEEP_MODEL
    else:
        estimator = BKT_FITTED_NAME if fitted_wins else BKT_MODEL_NAME
        reason += (
            "; fitted BKT is in charge (its held-out AUC is higher than default BKT's)"
            if fitted_wins
            else "; default BKT stays in charge (fitting did not raise its held-out AUC)"
        )
    record.update(
        phase=3 if promoted else 2,
        estimator=estimator,
        reason=reason,
        training_data_sha256=sha256_file(events_file),
        bkt_parameters_file=(
            gate["bkt_parameters_file"] if estimator == BKT_FITTED_NAME else None
        ),
        calibration=gate["calibration"],
        gate={
            "n_test_learners": evaluation["n_test_learners"],
            "n_targets": evaluation["n_targets"],
            "rule": GATE_RULE,
            # "bkt" stays default BKT (the engine dashboard reads it).
            "bkt": {k: bkt[k] for k in ("auc", "accuracy", "log_loss")},
            "deep": {k: deep[k] for k in ("auc", "accuracy", "log_loss")},
            "auc": gate["auc"],
            "kcs_fitted": gate.get("kcs_fitted"),
            "auc_ci_95": gate["auc_ci_95"],
            "differences": gate["differences"],
            "bootstrap": gate["bootstrap"],
            "ece": gate["ece"],
            "other_baselines": evaluation.get("baselines", []),
        },
        deep_model={
            "model_name": selection["model_name"],
            "checkpoint_id": selection["checkpoint_id"],
            "checkpoint": selection["checkpoint"],
            "validation_metrics": selection["validation_metrics"],
        },
    )
    _write_json_atomic(active_model_file, record)
    return record
