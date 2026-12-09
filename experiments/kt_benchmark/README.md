# Knowledge-tracing benchmark (Chapter 4)

Which knowledge-tracing model predicts the next answer best, how many learners
a deep model needs, and whether the comparison is fair. Two datasets, both
separate from any Moodle course:

- **EdNet-KT1**: nested cohorts of 300 to 20,000 real TOEIC learners. The
  full description, protocol, results and limits are in
  [`EDNET_KT1_BENCHMARK.md`](EDNET_KT1_BENCHMARK.md).
- **English Learning Events**: a synthetic log of 1,200 generated learners
  (`english_kt`; `english_bench` is the same log and split, used to train all
  five deep models).

Models: DKT, SAKT, AKT, DKVMN, SAINT (pyKT 0.0.38, seeds 42–44), against BKT
(default and fitted per KC), a logistic baseline, item and KC means.

## Notebooks (in `experiments/notebooks/`)

| Notebook | Runs on | Content |
| --- | --- | --- |
| `01_kt_benchmark_data` | CPU | source, field mapping, sampling funnel, nested cohorts, split |
| `02_kt_benchmark_eda` | CPU | descriptive statistics, TOEIC parts, position effect, unseen items |
| `03_kt_benchmark_training` | GPU | `run_benchmark.sh` for either dataset, resumable, locally or on Colab |
| `04_kt_benchmark_results` | CPU | model tables, baselines, paired differences, learning curve, calibration, AUC by position / part / unseen item, cost |
| `05_kt_benchmark_fairness` | CPU | cross-fitted logistic baseline, AKT without question ids, AKT calibration; shows the result tables |
| `A1_synthetic_english_log` | CPU | appendix: the synthetic English log, identical-split check, search table, five models, reproduction of the curated run |

This folder holds the code they call (`eda.py`, `analysis.py`, `kt_results.py`,
`report_utils.py` and the scripts below). The notebooks are edited directly;
their figures and LaTeX tables go to `data/benchmarks/report/`. The executed
notebooks, with their saved outputs, are the record of the benchmark results.

## Run

```bash
# EdNet-KT1 (data/external/ednet/EdNet-KT1.zip + questions.csv, not in git)
.venv-kt/bin/python experiments/kt_benchmark/datasets/ednet_kt1.py --sizes 300 1000 2000 5000 10000 20000
DATASET=ednet_kt1 experiments/kt_benchmark/run_benchmark.sh          # GPU, resumable
DATASET=english_bench experiments/kt_benchmark/run_benchmark.sh      # the synthetic log, five models

# Colab instead of a local machine (see ../COLAB.md)
.venv-kt/bin/python experiments/make_colab_bundle.py kt_benchmark   # -> data/colab/kt_benchmark.zip
#   upload to Drive as MyDrive/DACN261/kt_benchmark.zip, open the notebook in Colab (File > Open notebook > GitHub)

# Fairness checks, then the tables
.venv-kt/bin/python experiments/kt_benchmark/fairness.py crossfit
.venv-kt/bin/python experiments/kt_benchmark/fairness.py ablation --sizes 1000 5000
.venv-kt/bin/python experiments/kt_benchmark/fairness.py report --sizes 1000 5000
.venv-kt/bin/jupyter nbconvert --to notebook --execute --inplace experiments/notebooks/05_kt_benchmark_fairness.ipynb
```

Per-cohort workspaces (checkpoints, predictions) stay in `data/benchmarks/`
and are not in git. Nothing here writes to `knowledge_tracing/configs/` or
`knowledge_tracing/artifacts/`.

## Results

Notebooks 04 and 05 show the tables. Notebook 05 also writes these aggregate
tables to `experiments/results/kt_benchmark/`, a local copy that is not in git:

| File | Content |
| --- | --- |
| `ednet_kt1_<N>_metrics.csv` | per cohort N: every model and baseline, AUC, accuracy, log loss, Brier, ECE |
| `ednet_kt1_<N>_auc_ci.csv`, `ednet_kt1_<N>_paired_auc.csv` | 95 % learner-bootstrap intervals, paired AUC differences |
| `ednet_kt1_learning_curve.csv` | test AUC by cohort size |
| `english_log_*.csv` | the same three tables for the synthetic English log |
| `crossfit_logistic.csv` | logistic baseline fitted on validation vs cross-fitted on training learners, and AKT against the cross-fitted one |
| `akt_without_question_ids.csv` | AKT with and without question ids, against DKT and the logistic baseline |
| `akt_calibration.csv` | temperature and ECE before and after |

## The knowledge-state extraction checkpoint

For the synthetic English log, AKT seed 43 was selected by validation AUC
(0.86697 at epoch 25); its test metrics were not used for selection. This is
the curated selection in `knowledge_tracing/configs/selected_model.json`.
