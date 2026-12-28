"""The promoted estimator: the deep KT model trained on this course's answers.

A thin adapter. All model code lives in ``knowledge_tracing``; this module only
runs its export for the Moodle-format dataset and renames the result to the
knowledge-state contract. PyTorch and pyKT are imported only when it is called.
"""

import os
from pathlib import Path

import numpy as np

from . import config
from .data import ANSWER_EVENTS_FILE, ROSTER_FILE
from .schemas import KNOWLEDGE_STATE_COLUMNS, validate_states

ESTIMATOR_PHASE = 3
PROBE_ENV_VAR = "ENGINE_AKT_PROBE_PER_KC"


def _resolve_probe_questions_per_kc(probe_questions_per_kc: int | None) -> int | None:
    if probe_questions_per_kc is None:
        raw = os.environ.get(PROBE_ENV_VAR, "").strip()
        if not raw:
            return None
        try:
            probe_questions_per_kc = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"{PROBE_ENV_VAR} must be a positive integer; got {raw!r}"
            ) from exc
    if isinstance(probe_questions_per_kc, bool) or probe_questions_per_kc < 1:
        raise ValueError(
            f"probe_questions_per_kc must be positive; got {probe_questions_per_kc!r}"
        )
    return int(probe_questions_per_kc)


def to_contract(deep_states, mapping_version, source_population):
    """Rename the deep export's rows to the shared knowledge-state contract."""
    states = deep_states.copy()
    states["p_mastery"] = np.nan  # the deep model has no latent-mastery quantity
    states["estimator_phase"] = ESTIMATOR_PHASE
    states["mapping_version"] = mapping_version
    states["source_population"] = source_population
    return validate_states(states[KNOWLEDGE_STATE_COLUMNS])


def estimate_states(
    data_dir,
    work_dir,
    kt_dir,
    as_of=None,
    mapping_version=None,
    source_population=config.MOODLE_POPULATION,
    device=None,
    learner_ids=None,
    probe_questions_per_kc: int | None = None,
):
    """Run the course's selected checkpoint (in ``kt_dir``) over the learners' KCs.

    ``learner_ids``: the learners to score (those of the current export whose
    population the model was promoted for); None scores the model's split
    learners and the active roster.

    ``probe_questions_per_kc``: optional fast stratified probe subset size per
    KC. When ``None``, checks ``ENGINE_AKT_PROBE_PER_KC``; leaving both unset
    scores all supported questions.
    """
    from knowledge_tracing.export_states import export_states
    from knowledge_tracing.kt_common import use_course_kt_dir

    resolved_probe = _resolve_probe_questions_per_kc(probe_questions_per_kc)
    data_dir = Path(data_dir)
    roster = data_dir / ROSTER_FILE
    with use_course_kt_dir(kt_dir):
        deep_states = export_states(
            input_path=data_dir / ANSWER_EVENTS_FILE,
            output_dir=Path(work_dir),
            dataset_name=config.DEEP_DATASET_NAME,
            learner_roster_path=roster if roster.is_file() else None,
            as_of=as_of,
            device=device,
            learner_ids=learner_ids,
            probe_questions_per_kc=resolved_probe,
        )
    return to_contract(deep_states, mapping_version, source_population)
