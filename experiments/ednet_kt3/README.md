# Offline evaluation on real learners (EdNet-KT3)

The system's knowledge model and recommendations, evaluated on 1,000 real
learners of a public English-learning log. Open
[`06_real_learners_ednet_kt3.ipynb`](../notebooks/06_real_learners_ednet_kt3.ipynb)
for the full experiment: every table and chart is in its saved outputs. This
folder holds the code that converts EdNet-KT3 into a course export.

## Data (not in the repository)

EdNet (Choi et al., AIED 2020, CC BY-NC 4.0) is the log of Santa, a TOEIC
preparation app. Download into `data/external/ednet/`:

| File | Source | Content |
| --- | --- | --- |
| `EdNet-KT3.zip` | `https://bit.ly/ednet-kt3` (Google Drive) | one CSV per user: answers, lecture and explanation views (297,915 users) |
| `contents/questions.csv`, `contents/lectures.csv` | `https://bit.ly/ednet-content` (`EdNet-Contents.zip`, folder `contents/`) | correct answers, TOEIC part and skill tags |

The SHA-256 of the archive used is shown in the notebook's data section.

## What the conversion does

`python -m experiments.ednet_kt3 convert --learners 1000` writes the files a
Moodle course export would contain into `courses/ednet/2001/data/`, so the
unchanged system runs on them:

| Course concept | From EdNet |
| --- | --- |
| skill (KC) | first tag of a question; untagged questions: one KC per TOEIC part |
| unit / dimension | TOEIC part (1–7) |
| lesson of a skill | its tagged video lectures; a lecture `enter` is a lesson view |
| practice quiz of a skill | its questions; each bundle submission is one attempt per skill it answered |
| answer | the last response to a question before its bundle is submitted |
| course order | synthetic: part, then skills by answer count |

Learners are read in a seeded random order (seed 20261201) and kept if they
have at least 50 answers over at least 7 days, so that a 7-day horizon has
something to score. The workspace is marked `offline_only` and is never sent to
Moodle.

## Run

The executed notebook in the repository is the record of these results; its
saved outputs show every table. To rerun it, open the notebook and run all cells
(`.venv-kt`, or optionally Colab: [../COLAB.md](../COLAB.md)).
`RUN = "saved"` shows the stored results; `"recompute"` redoes the promotion
gate from the saved predictions and the replay on CPU, without training;
`"retrain"` trains AKT again (GPU). The conversion runs only when the workspace
is missing (it needs the EdNet-KT3 archive). The same steps by hand:

```bash
.venv-kt/bin/python -m experiments.ednet_kt3 convert --learners 1000
.venv-kt/bin/python knowledge-engine.py train --site ednet --course 2001
.venv-kt/bin/python recommend.py evaluate --site ednet --course 2001
.venv-kt/bin/python -m experiments.context_rules.absence --site ednet --course 2001
```

## Results

The notebook shows all of them. Running it also writes these aggregate
tables to `experiments/results/ednet_kt3/`, a local copy that is not in git:

| File | Content |
| --- | --- |
| `dataset.json` | the sample: learners, answers, skills, lecture views, sources, seed, archive hash |
| `gate.json` | promotion gate: AUC of default BKT, fitted BKT, logistic regression and AKT with 95 % intervals, the decision, calibration |
| `gate_5000.json` | promotion gate positive control on 5,000 EdNet-KT3 learners (AKT promoted) |
| `replay_summary.csv` | per policy: weak-skill coverage@5, later accuracy on flagged skills, hit@5, MRR, NDCG@5, personalised share |
| `replay_rules_vs_baselines.csv` | rules minus each other policy, 95 % learner-bootstrap intervals |
| `replay_per_cutoff.csv`, `replay_report.md`, `replay_manifest.json` | the replay per cutoff, its report and settings |
| `robustness_within_kc.json` | within-KC fixed-effect check on flagged vs non-flagged skills |
| `robustness_future_error.csv`, `robustness_future_error_diff.csv` | future-error coverage@5 (future-only target) and paired rules-minus-baseline intervals |
| `robustness_sensitivity.csv` | threshold sensitivity sweep across `(low_accuracy, min_attempts)` settings |
| `absence.csv` | accuracy by time since the last answer on the same skill |

## Reproduction check

The whole experiment was rerun from the raw archive into a fresh workspace
(conversion, training, replay) and compared with the notebook's results:

- the converted answer and event files are byte-identical (SHA-256);
- default BKT, fitted BKT and the logistic baseline have identical AUCs and
  intervals, and the replay summary (with default and with fitted BKT) is
  identical;
- AKT differs only by GPU nondeterminism: AUC 0.6898 against 0.6899,
  AKT − logistic −0.0004 [−0.0033, 0.0026] against −0.0002 [−0.0033, 0.0028],
  temperature 1.66 against 1.46. The gate's decision (fitted BKT in charge)
  is the same.
