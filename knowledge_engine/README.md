# Knowledge engine

Estimates, for every learner of a course and every Knowledge Component (KC) of
that course, how likely the learner is to answer the KC's next question
correctly. It works from the course's own graded answers only, and it is the
only source of knowledge states for `learner_model`.

The central problem it solves: a new course has no data, but every learner
needs a profile from the first day, and a stronger model should take over only
when the course's own data shows that it is better.

## Estimator stages

| Stage (`phase` in the record) | Estimator in charge | Condition |
| --- | --- | --- |
| Cold start (1) | Item-level BKT with fixed default parameters | Default. Works with zero answers. |
| Trained (2) | **Fitted BKT** (per-KC parameters fitted on the course's training learners), or default BKT if fitting did not raise its held-out AUC; a deep model is trained but not promoted | Readiness thresholds met; the deep model did not beat both fitted BKT and the logistic baseline. |
| Promoted (3) | Deep KT model (AKT), probabilities temperature-scaled | The deep model beat fitted BKT **and** the logistic baseline on held-out learners, each with a 95 % interval above zero. |

**BKT** (Bayesian Knowledge Tracing) treats each KC as known or not known and
updates that belief after every answer, with four parameters per KC: prior
knowledge, learning rate, slip and guess. At cold start they are the fixed
defaults of `config.py`; once trained, fitted values replace them. It needs no training,
so it works from the first answer, and an unanswered KC simply keeps its
prior.

**AKT** (attention-based knowledge tracing) is a deep model that learns from
the sequence of all a learner's answers, across KCs. It needs many learners
and answers. It is trained with the `knowledge_tracing` toolkit on the
course's own answers, never on the benchmark.

**Readiness.** `status` reports whether the course has enough data to train:
by default at least 100 learners with answers, 5,000 answer events, and 80 %
of the KCs with at least 20 answers each (`config.py`).

**The promotion gate** (`phase.run_gate`, `opponents.py`). `train` splits learners into
train, validation and test folds and trains the deep model. Then four
predictors are scored on exactly the deep model's held-out test targets:

| Predictor | Fitted on |
| --- | --- |
| default BKT | nothing (fixed parameters) |
| fitted BKT | per-KC grid maximum likelihood on the training learners; KCs with fewer than 30 training answers keep the defaults |
| logistic baseline | 4 features (item and KC difficulty, running accuracy, position), cross-fitted on the training learners (5 groups) |
| deep model (AKT) | training learners; seed chosen on validation AUC |

The deep model is promoted only if the lower bound of the paired
learner-bootstrap 95 % interval of AUC(deep) − AUC(fitted BKT) **and** of
AUC(deep) − AUC(logistic) is above zero (1,000 resamples of test learners).
Otherwise fitted BKT is in charge, or default BKT if fitting did not raise
BKT's held-out AUC. A temperature is fitted on the deep model's validation
predictions; `estimate` applies it to a promoted model's probabilities, which
the weak-area threshold (0.60) uses directly. The record
(`knowledge/active_model.json`) keeps all AUCs, intervals, ECEs and the
temperature; fitted parameters are in `kt/artifacts/bkt_fitted.json`. Fitted
BKT, like the deep model, scores only the learners (real or simulated) and the
question mapping it was fitted on. Retraining repeats the whole training step,
including the gate.

## Commands

Run from the repository root. `python knowledge-engine.py <command>` is the
same as `python -m knowledge_engine <command>`.

```bash
python -m knowledge_engine status   --course <id> [--data-dir DIR]
python -m knowledge_engine estimate --course <id> [--data-dir DIR] [--as-of 2026-12-01T00:00:00Z] [--estimator bkt]
python -m knowledge_engine train    --course <id> [--data-dir DIR] [--epochs N] [--force] [--population simulated|moodle_collector]
python -m knowledge_engine simulate [--output-dir data/simulated] [--course-dir DIR] [--learners 300]
python -m knowledge_engine oracle   --course <id> [--reps 2000]   # simulated learners only, see "Oracle AUC"
```

`estimate` and `status` need only pandas. `train`, and `estimate` once a deep
model is promoted, also need `requirements-kt.txt` (`.venv-kt`). `--as-of`
estimates from the answers before a cutoff, which the offline evaluation uses
to replay the past. Training is never part of `run_pipeline.sh` or a refresh:
run it deliberately when `status` says the data is ready.

## Inputs (collector format, in `--data-dir`)

| File                         | Required    | Use                                                    |
| ---------------------------- | ----------- | ------------------------------------------------------ |
| `kc_catalog.csv`             | yes         | The course's Knowledge Components                      |
| `learner_roster.csv`         | no          | Enrolled learners, so new learners get cold-start rows |
| `question_answer_events.csv` | no          | Graded answers; absent or empty means no evidence yet  |
| `moodle_question_kc_map.csv` | for `train` | Question to KC mapping and its version                 |

## Output

`knowledge/knowledge_states/learner_kc_state.csv` in the course workspace
(one row per learner and KC; columns and meaning in `schemas.py`) and
`knowledge_state_manifest.json`.

- `predicted_correctness`: probability of answering the next question on the
  KC correctly. Produced by every estimator; the gate compares it.
- `p_mastery`: BKT's probability that the KC is known. Null for the deep model.
- `state_status = cold_start`: no answer on that KC. The row is a prior, not
  evidence about the learner.

## Safeguards

- A promoted model is used only for the learner group (real or simulated) and
  question mapping it was trained on. Otherwise `estimate` falls back to BKT and records why. A model
  trained on simulated learners is therefore never applied to real ones, and a
  changed question bank requires a retrain.
- Whether a learner is real or simulated is recorded per learner
  (`is_simulated` in `learner_roster.csv`). In a course with both, `estimate`
  chooses the estimator per group: simulated learners can have a promoted
  model while a real learner of the same course is at cold start. The
  manifest lists the decision under `by_population`.
- `train` uses the answers of one group and records it as
  `training_population`. With both present the default is `simulated`; pass
  `--population moodle_collector` once the real learners meet the readiness
  thresholds themselves.
- The gate scores every opponent on exactly the prediction targets of the
  deep model's held-out test split; a learner-bootstrap interval, not a fixed
  margin, decides.
- Simulator output carries `simulation_manifest.json` and `is_simulated = 1`
  on every roster row; everything derived from those learners is labelled
  `source_population = simulated`. The simulator refuses to write into a
  directory holding collector data.
- Simulated learners can also be injected into Moodle itself
  (`moodle-setup.py simulate-learners`, see
  [moodle_setup/README.md](../moodle_setup/README.md)). They reach the engine
  through the collector, which writes the same manifest when an export holds
  simulated accounts (Moodle ID number starting with `SIM-`). `train` records the generator's AUC over *all* its answers
  (`oracle_auc_all_answers`, from `simulation_plan_manifest.json`); it is not
  comparable with the gate's AUCs, which cover the held-out targets only.

## Oracle AUC (simulated learners)

How good could any model be on a simulated cohort? For simulated learners the
generator's probability P(correct | every hidden parameter) is the
Bayes-optimal score: ranking by it dominates any score built from less
information (Neyman-Pearson), so no model's *expected* AUC exceeds it **on the
same answers**. The oracle AUC therefore shows how much of the reachable
headroom the deep model and BKT achieve.

```bash
python moodle-setup.py annotate-plan --plan courses/<site>/<id>/data/<plan>.json   # once per plan
python knowledge-engine.py oracle --course <id>      # -> kt/artifacts/evaluation/oracle_report.md
```

`oracle` scores the oracle, the selected deep model and BKT on exactly the
gate's held-out targets (`phase.deep_test_targets`), with 95 % intervals from a
bootstrap over the held-out learners and for the paired gaps, plus the
oracle's own spread when outcomes are redrawn from its probabilities. It
refuses to report silently on inconsistent inputs; the report lists four
checks:

| Check | What it proves |
| --- | --- |
| `plan_matches_moodle` | every planned answer is in Moodle with the same outcome, and nothing else |
| `targets_match_answers` | each target's question and response equal the Moodle answer it is tied to; the prediction dump agrees |
| `oracle_all_answers_reproduced` | the probabilities are the ones the plan was drawn with (all-answer AUC = recorded value) |
| `gate_reproduced` | deep and BKT AUC recomputed here equal the gate record |

`annotate-plan` regenerates a plan from its seed and the course structure,
requires it to be identical to the stored plan, then adds `p_correct` per
answer and `moodle_userid` per learner. New plans record `p_correct` and all
generator settings directly.

Report the oracle on the gate's targets, never the all-answer value next to
the gate's AUCs.

## Limits to state when reporting results

- The oracle AUC exists for simulated learners only. It bounds what the
  models could reach *on this generator*; for real learners there is no such
  bound, and none may be reported.
- Default BKT parameters (cold start) are fixed configuration values, not
  calibrated. Fitted BKT replaces them only after `train`, per KC with enough
  training answers, and only for the learner group and mapping it was fitted on.
- Readiness thresholds, the 95 % interval level and the 1,000 bootstrap
  resamples of the gate are configuration choices.
- The simulator's answer model is not BKT, so the gate is not rigged, but
  results on simulated learners show only that the pipeline works. They are
  not evidence that the estimates are valid for real learners.
