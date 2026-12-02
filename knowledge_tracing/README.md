# Knowledge tracing library

The deep knowledge-tracing toolkit (pyKT 0.0.38) that the knowledge engine uses
to train and run a course's deep model. The Chapter 4 benchmark uses the same
steps on public data; its scripts, notebooks and results are in
[`experiments/kt_benchmark/`](../experiments/kt_benchmark/README.md).

A KT model depends on the items and KCs it was trained on, so a model trained
on one dataset cannot score another: a benchmark checkpoint never scores a
Moodle course, and nothing under `learner_model/` or `knowledge_engine/` reads
benchmark files. `configs/` and `artifacts/` hold the curated benchmark
configuration and checkpoint and are read-only.

| Dataset name | Use |
| --- | --- |
| `moodle_kt` | a Moodle course's own answers, trained and gated by `knowledge_engine` |
| `english_kt`, `english_bench`, `ednet_kt1` | the Chapter 4 benchmark (synthetic English log; EdNet-KT1 cohorts) |

## The steps

| Step | Module | Does |
| --- | --- | --- |
| prepare | `prepare_data.py` | answer log → question and concept maps, per-learner sequences, learner-level train / validation / test folds |
| pyKT format | `init_pykt_dataset.py` | writes the files pyKT's dataset loader reads, keeping the folds exactly |
| train | `train.py` | trains one or more models over several seeds (AKT only for a course; `--skip-existing` reuses a finished run with the same configuration) |
| evaluate | `evaluate.py` | scores the trained models on the held-out test fold only (`--valid-dumps` also scores the validation fold, for calibration) |
| select / infer | `inference.py`, `export_states.py` | loads the selected checkpoint and exports learner-by-KC estimates |

Folds are assigned per learner, so no learner's answers are split between
training and testing. Model selection uses the validation learners only.

## Course model (driven by knowledge_engine)

Do not run these scripts by hand for a course. `knowledge_engine` drives them,
checks that enough answers exist, and decides whether the trained model may
replace BKT:

```bash
python -m knowledge_engine status   --course <id>   # readiness and the active estimator
.venv-kt/bin/python -m knowledge_engine train --course <id>   # prepare -> train -> evaluate -> gate
python -m knowledge_engine estimate --course <id>   # learner-by-KC states for the learner model
```

Inputs come from the Moodle collector: `question_answer_events.csv`,
`learner_roster.csv`, and the question-to-KC mapping
`moodle_question_kc_map.csv`, which the collector derives from the course's
question categories. `correct` is 1 only for full credit; the raw Moodle
fraction is preserved. Unmapped graded responses are counted in
`question_answer_mapping_report.csv` and excluded.

The course maps, processed sequences, checkpoints and selection metadata use
separate paths, inside the course's workspace (`courses/<site>/<course_id>/kt/`:
`data_config.json`, `processed/`, `pykt/`, `artifacts/`,
`artifacts/selected_model.json`), named by `$KT_COURSE_DIR`, which
`knowledge_engine` sets; benchmark artifacts are not
overwritten. `configs/selected_model.json` is the hand-curated benchmark
selection only: `train.py` never writes it, and the course model's selection is
a generated file that is rewritten on every retrain. Training needs at least three learners with answers for distinct
train, validation and test folds, and far more for trustworthy metrics; the
readiness thresholds live in `knowledge_engine/config.py`.

## Knowledge-state extraction

The extractor loads the selected AKT checkpoint and produces one record per
learner and Knowledge Component. It preserves observed accuracy separately
from the model-estimated probability of answering representative questions
correctly; `predicted_correctness` is not a mastery probability. Assigned
learners with no valid answer history remain cold-start rows; the prediction
does not fabricate historical evidence.

### Run

From the repository root, use an environment with pandas, NumPy, PyTorch, and
`pykt-toolkit==0.0.38` installed:

```bash
python knowledge_tracing/export_states.py
```

By default, the command reads `data/raw/english_learning_events.csv`, scores
every question mapped to each KC, prints progress by stage and learner, and
writes the following files under `knowledge_tracing/artifacts/knowledge_states/`:

- `learner_skill_state.csv`
- `inference_manifest.json`
- `knowledge_state_validation_report.md`

Use `--input`, `--output-dir`, `--questions-per-kc`, `--batch-size`, `--device`,
or `--as-of` to override defaults. `--questions-per-kc` controls the
deterministic sensitivity estimate (default 10); it does not limit primary
scoring, which always uses all questions. `--as-of` is an inclusive,
timezone-aware ISO-8601 cutoff, such as `2023-11-01T00:00:00Z`. Without it, the
script uses all answer events in the input.

Inference verifies that the current question and concept maps match the hashes
recorded with the selected checkpoint, checks that their contiguous indices
match the trained vocabulary sizes, and fails if output validation detects
inconsistent evidence or incomplete learner-KC coverage. Each state includes
the learner's split, as-of cutoff, and an evidence tier: none (0 attempts), low
(1-2), moderate (3-5), or high (6 or more).

`predicted_correctness` averages probabilities across every question mapped to
the KC for the English benchmark. For Moodle, it averages only questions
observed in the training fold; untrained question embeddings are not used to
produce KC estimates. The export fails if any mapped KC has no training-exposed
question. `predicted_correctness_10q` preserves a deterministic 10-question
sensitivity estimate from the same supported questions. The Moodle preparation
manifest records mapping version, file hash, and question coverage, including
mapped questions without training exposure and validation/test questions with
no training exposure. Review these coverage counts before interpreting
validation or test metrics: pyKT scores held-out events even when that
question's embedding had no training evidence. Neither field is a mastery
probability, and comparisons with historical accuracy in the report are
descriptive rather than calibration or error estimates.
