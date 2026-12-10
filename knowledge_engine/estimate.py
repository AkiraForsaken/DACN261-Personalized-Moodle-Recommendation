"""Produce the learner-by-KC knowledge states for one data directory."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import bkt, config, deep
from .data import (
    cohort_label,
    current_mapping_version,
    detect_population,
    load_answer_events,
    load_kc_catalog,
    load_roster_ids,
    load_roster_populations,
    normalize_as_of,
    write_json,
)
from .phase import course_kt_dir, load_active_model
from .schemas import KNOWLEDGE_STATE_COLUMNS, validate_states

ESTIMATORS = ("bkt", "deep")


@dataclass(frozen=True)
class EstimatorDecision:
    """How the learners of one population are scored.

    ``estimator`` is ``deep``, ``bkt_fitted`` or ``bkt``; ``phase`` is the
    stage written to every row (1 cold start, 2 trained, 3 promoted);
    ``bkt_params`` holds the fitted per-KC parameters of ``bkt_fitted``.
    """

    estimator: str
    phase: int
    reason: str
    bkt_params: dict | None = None


def _same_mapping(active_model, mapping_version):
    """Was the record made on this question mapping? An unknown version on
    either side never counts as the same mapping."""
    recorded = active_model.get("mapping_version")
    return recorded is not None and mapping_version is not None and recorded == mapping_version


def _load_fitted_params(active_model, kt_dir):
    relative = active_model.get("bkt_parameters_file")
    if not relative or kt_dir is None:
        raise ValueError(
            "active_model.json puts fitted BKT in charge but names no parameters "
            "file or kt/ folder; retrain or restore the course's kt/ folder"
        )
    path = Path(kt_dir) / relative
    if not path.is_file():
        # The decision record says fitted BKT is in charge: scoring these
        # learners with default BKT while reporting stage 2 would be silent.
        raise FileNotFoundError(
            f"active_model.json names fitted BKT parameters {relative!r}, "
            f"but {path} is missing; retrain or restore the course's kt/ folder"
        )
    return bkt.load_fitted_params(path)


def resolve_estimator(
    active_model, population, mapping_version, kt_dir=None, force_estimator=None
):
    """The :class:`EstimatorDecision` for the learners of one population.

    Whatever training produced (a promoted deep model, fitted BKT, or default
    BKT because fitting did not raise the held-out AUC) applies only to the
    population and question mapping it was trained on. Everyone else gets
    default BKT at stage 1, so a model trained on simulated learners is never
    applied to real ones, and a changed question bank forces a retrain instead
    of silent mis-scoring.

    ``force_estimator="bkt"`` asks for default BKT at stage 1; ``"deep"``
    raises unless the deep model is entitled to this population.
    """
    if force_estimator is not None and force_estimator not in ESTIMATORS:
        raise ValueError(
            f"force_estimator must be one of {ESTIMATORS}, got {force_estimator!r}"
        )
    recorded = int(active_model.get("phase") or 1)
    trained_on = active_model.get("training_population")
    trained_here = (
        recorded >= 2
        and trained_on == population
        and _same_mapping(active_model, mapping_version)
    )
    if trained_here:
        why = active_model.get("reason", "trained on this course")
    elif recorded >= 2 and trained_on is not None and trained_on != population:
        why = f"the course's estimator was trained on {trained_on!r} data, not {population!r}"
    elif recorded >= 2 and trained_on == population:
        why = "the question-to-KC mapping changed since training; retrain required"
    else:
        why = active_model.get("reason", "no promoted deep model")

    if force_estimator == "bkt":
        return EstimatorDecision("bkt", 1, "BKT was requested explicitly (force_estimator)")
    if trained_here and recorded == 3:
        return EstimatorDecision("deep", 3, why)
    if force_estimator == "deep":
        raise ValueError(f"The deep model cannot be forced for {population!r} learners: {why}")
    if not trained_here:
        return EstimatorDecision("bkt", 1, why)
    if active_model.get("estimator") == "bkt_fitted":
        return EstimatorDecision(
            "bkt_fitted", 2, why, _load_fitted_params(active_model, kt_dir)
        )
    return EstimatorDecision("bkt", 2, why)


def estimate(
    data_dir,
    output_dir,
    as_of=None,
    active_model_file=None,
    inference_timestamp=None,
    force_estimator=None,
    kt_dir=None,
):
    """Write ``learner_kc_state.csv`` and its manifest; return the states.

    The estimator is chosen per learner population (see ``resolve_estimator``).
    In a cohort that mixes real and simulated learners, each learner is scored
    by the estimator its own population is entitled to, and every row carries
    that learner's ``source_population``.

    ``force_estimator="bkt"`` ignores a promoted deep model. Offline
    evaluation uses it for a variant whose estimates cannot have seen the
    future through trained weights.

    ``active_model_file`` is the course's decision record (None: no promoted
    model, BKT for everyone). A promoted deep model is loaded from ``kt_dir``,
    by default the course's ``kt/`` folder next to that record.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    cutoff = normalize_as_of(as_of)
    as_of_iso = None if cutoff is None else cutoff.isoformat()
    inference_timestamp = inference_timestamp or datetime.now(timezone.utc).isoformat()
    events = load_answer_events(data_dir, as_of_iso)
    mapping_version = current_mapping_version(data_dir, events)
    active = load_active_model(active_model_file)

    learner_ids = sorted(
        set(load_roster_ids(data_dir, as_of_iso))
        | set(events["learner_id"].astype(str))
    )
    labelled = load_roster_populations(data_dir)
    default_population = detect_population(data_dir)

    def population_of(learner_id):
        """The roster's label for the learner, else the directory's."""
        return labelled.get(str(learner_id), default_population)

    course_kt = (
        kt_dir if kt_dir is not None
        else (course_kt_dir(active_model_file) if active_model_file is not None else None)
    )
    # A course with no learner yet still gets a (default-population) decision.
    present = {population_of(learner_id) for learner_id in learner_ids} or {
        default_population
    }
    decisions = {
        group: resolve_estimator(active, group, mapping_version, course_kt, force_estimator)
        for group in sorted(present)
    }
    deep_populations = {p for p, d in decisions.items() if d.estimator == "deep"}

    frames = []
    if deep_populations:
        # Only the learners of this export whose population the model was
        # promoted for are scored (one learner in a per-learner refresh).
        deep_states = deep.estimate_states(
            data_dir,
            output_dir / "deep_export",
            course_kt,
            as_of=as_of_iso,
            mapping_version=mapping_version,
            learner_ids=[lid for lid in learner_ids if population_of(lid) in deep_populations],
        )
        temperature = (active.get("calibration") or {}).get("temperature")
        if temperature:
            # Temperature scaling fitted on the validation learners (phase.run_gate).
            # Applied to the KC-level probability, which for an item-aware model is
            # the mean over the KC's questions: an approximation of scaling each
            # question's probability first.
            from .opponents import apply_temperature

            deep_states["predicted_correctness"] = apply_temperature(
                deep_states["predicted_correctness"].astype(float), temperature
            ).round(6)
        frames.append(deep_states)
    bkt_learners = [
        learner_id
        for learner_id in learner_ids
        if population_of(learner_id) not in deep_populations
    ]
    if bkt_learners or not deep_populations:
        catalog = load_kc_catalog(data_dir)
        for bkt_population in sorted({population_of(lid) for lid in bkt_learners} or {default_population}):
            decision = decisions[bkt_population]
            members = [lid for lid in bkt_learners if population_of(lid) == bkt_population]
            bkt_states = bkt.estimate_states(
                events[events["learner_id"].astype(str).isin(members)],
                catalog,
                members,
                inference_timestamp,
                as_of=as_of_iso,
                mapping_version=mapping_version,
                params_by_kc=decision.bkt_params,
            )
            bkt_states["estimator_phase"] = decision.phase
            frames.append(bkt_states)

    frames = [frame for frame in frames if len(frame)] or frames[:1]
    if len(frames) == 1:
        states = frames[0].copy()
    else:
        # Two estimators: one stable order (learner, then each frame's KC order).
        states = pd.concat(frames, ignore_index=True)
        states = states.sort_values("learner_id", kind="mergesort").reset_index(
            drop=True
        )
    states["source_population"] = states["learner_id"].map(population_of)
    states = validate_states(states[KNOWLEDGE_STATE_COLUMNS])

    output_dir.mkdir(parents=True, exist_ok=True)
    states.to_csv(output_dir / config.STATE_FILE_NAME, index=False)

    by_population = {}
    for population, decision in decisions.items():
        rows = states[states["source_population"].eq(population)]
        by_population[population] = {
            "estimator": decision.estimator,
            "estimator_reason": decision.reason,
            "estimator_phase": (
                int(rows["estimator_phase"].iloc[0]) if len(rows) else None
            ),
            "model_names": sorted(rows["model_name"].dropna().unique().tolist()),
            "learners": int(rows["learner_id"].nunique()),
            "rows": int(len(rows)),
        }
    estimators = sorted({entry["estimator"] for entry in by_population.values()})
    phases = sorted(
        {
            entry["estimator_phase"]
            for entry in by_population.values()
            if entry["estimator_phase"] is not None
        }
    )
    manifest = {
        "generated_at": inference_timestamp,
        "data_dir": str(data_dir),
        "active_model_file": None if active_model_file is None else str(active_model_file),
        # One population, or "mixed"; the per-learner value is in the CSV.
        "source_population": cohort_label(decisions),
        "by_population": by_population,
        "as_of": as_of_iso,
        "mapping_version": mapping_version,
        # Kept as single values when every learner shares them.
        "estimator": estimators[0] if len(estimators) == 1 else "mixed",
        "estimator_reason": "; ".join(
            f"{population}: {entry['estimator_reason']}"
            for population, entry in by_population.items()
        )
        if len(by_population) > 1
        else next(iter(by_population.values()))["estimator_reason"],
        "recorded_phase": active.get("phase", 1),
        "estimator_phase": phases[0] if len(phases) == 1 else None,
        "estimator_phases": phases,
        "forced_estimator": force_estimator,
        "calibration": active.get("calibration") if deep_populations else None,
        "model_names": sorted(states["model_name"].dropna().unique().tolist()),
        "learners": int(states["learner_id"].nunique()),
        "kcs": int(states["kc_id"].nunique()),
        "rows": int(len(states)),
        "state_status_counts": {
            str(k): int(v) for k, v in states["state_status"].value_counts().items()
        },
        "bkt_parameters": (
            {
                "p_init": bkt.DEFAULT_PARAMS.p_init,
                "p_learn": bkt.DEFAULT_PARAMS.p_learn,
                "p_slip": bkt.DEFAULT_PARAMS.p_slip,
                "p_guess": bkt.DEFAULT_PARAMS.p_guess,
                "p_forget": bkt.DEFAULT_PARAMS.p_forget,
                "note": "fixed, uncalibrated configuration values (defaults; "
                "fitted per-KC values replace them where by_population says bkt_fitted)",
            }
            if any(name.startswith("bkt") for name in estimators)
            else None
        ),
        "semantics": {
            "predicted_correctness": "probability of answering the next question on the KC correctly",
            "p_mastery": "BKT latent probability that the KC is known; null for the deep model",
            "cold_start": "prior only: no answer on that KC, not individual evidence",
        },
    }
    write_json(output_dir / config.MANIFEST_FILE_NAME, manifest)
    return states
