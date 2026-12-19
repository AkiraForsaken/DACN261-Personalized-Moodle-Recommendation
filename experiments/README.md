# Experiments

Everything that evaluates the system offline. **To review the experiments, open
the notebooks in [`notebooks/`](notebooks/) in order.** Each one has been run,
and its saved outputs show every table and chart, so you can read it on GitHub
without running anything. Nothing in this folder runs when Moodle asks for a
list of recommendations.

## The three questions, and where each is answered

The evaluation answers three questions in turn. The answer to each one shapes
how the next is set up.

1. **Which knowledge-tracing (KT) model should estimate what a learner knows,
   and how much data does a deep model need?** The KT benchmark, run on public
   data from real learners, compares five deep models with simple baselines.
   It picks AKT as the deep candidate and shows that a logistic baseline is the
   bar a deep model must clear. This is why the promotion gate compares AKT
   against fitted BKT *and* the logistic baseline.
2. **On a course's own learners, which estimator should be in charge?** The
   promotion gate runs on the real-learner course (EdNet-KT3) and on the
   reference Moodle course.
3. **Do the knowledge-based rules recommend the right things?** An offline
   replay rebuilds the system at past moments and compares the rules with five
   simpler recommenders on what happened next.

| # | Notebook | Question | Data | Runs on |
| --- | --- | --- | --- | --- |
| 01 | [`01_kt_benchmark_data`](notebooks/01_kt_benchmark_data.ipynb) | Where the benchmark data comes from and how it is sampled | EdNet-KT1 (real) | CPU |
| 02 | [`02_kt_benchmark_eda`](notebooks/02_kt_benchmark_eda.ipynb) | What the answer data looks like | EdNet-KT1 | CPU |
| 03 | [`03_kt_benchmark_training`](notebooks/03_kt_benchmark_training.ipynb) | Trains the five deep models for every cohort size | EdNet-KT1 | **GPU** (local or Colab) |
| 04 | [`04_kt_benchmark_results`](notebooks/04_kt_benchmark_results.ipynb) | Q1: which model predicts best, and from how many learners | EdNet-KT1, 300–20,000 learners | CPU |
| 05 | [`05_kt_benchmark_fairness`](notebooks/05_kt_benchmark_fairness.ipynb) | Q1: is the comparison fair? (baseline fitting, AKT without question ids, calibration) | EdNet-KT1, 1,000 and 5,000 | CPU |
| 06 | [`06_real_learners_ednet_kt3`](notebooks/06_real_learners_ednet_kt3.ipynb) | **Q2 and Q3 on real learners (the headline)**: gate, replay against five baselines, forgetting after a break | EdNet-KT3, 1,000 real learners | CPU (GPU only to retrain) |
| 07 | [`07_reference_course`](notebooks/07_reference_course.ipynb) | Q2 and Q3 inside Moodle, where every rule can fire; which rules fire | Reference Moodle course (frozen copy), 300 simulated learners | CPU (GPU only to retrain) |
| 08 | [`08_kt_colab_verification`](notebooks/08_kt_colab_verification.ipynb) | Entry floor (`N = 100`) and higher-capacity pyKT check (`d_model=128`, 8 heads, 200 epochs) | EdNet-KT1 | GPU (Colab) / CPU |
| A1 | [`A1_synthetic_english_log`](notebooks/A1_synthetic_english_log.ipynb) | Appendix: the same five models on a generated log; hyperparameter search | 1,200 generated learners | CPU |

Notebooks 01–05 and 06–07 are independent: you can read 06 first.

## How each experiment is run

### KT benchmark (01–05, A1)

- **Data.** EdNet-KT1, the answer log of a TOEIC preparation app. Nested
  cohorts of 300, 1,000, 2,000, 5,000, 10,000 and 20,000 learners: every
  smaller cohort is a subset of the next larger one, so a change in AUC comes
  from the extra learners, not from a different sample.
- **Split.** By learner: 70 % train, 10 % validation, 20 % test. No learner
  appears in two parts. Models are chosen on validation; test learners are
  scored once.
- **Models.** DKT, SAKT, DKVMN, SAINT, AKT (pyKT, one fixed configuration,
  seeds 42–44) against default BKT, fitted BKT, a logistic baseline, and the
  item and KC mean correct rates.
- **Measure.** AUC on every test answer except each learner's first, with 95 %
  intervals from 1,000 resamples of test learners. Differences between two
  models are *paired*: both are scored on the same resampled learners.
- **Fairness checks (05).** The logistic baseline refitted by cross-fitting on
  training learners; AKT with question ids replaced by KC ids; AKT's
  calibration before and after temperature scaling.

### Real learners (06)

- **Data.** EdNet-KT3, 1,000 learners drawn with a fixed seed among those with
  at least 50 answers over at least 7 days. They are converted into the same
  files a Moodle course export contains (skill = question tag, lesson = the
  tag's video lectures, practice quiz = its questions), so the **unchanged**
  system runs on them.
- **Gate.** Train AKT and fit BKT on 70 % of the learners. Score all four
  predictors on the same 200 held-out learners and apply the promotion rule.
  The same gate, unchanged, also runs on 5,000 learners (same conversion and
  seed; the 1,000 are a subset; workspace `courses/ednet/2005`) as a positive
  control: does it promote a deep model when there are enough learners?
- **Replay.** At 6 past moments (cutoffs), rebuild knowledge states, profiles
  and lists from what happened before that moment only. Compare each policy's
  top 5 with the next 7 days. Policies: the rules, the rules without the
  context rules, course order, popularity, random, content-based and item-based
  collaborative filtering.
- **Three replay measures.** (a) Were the KCs the rules flagged really weaker
  later? (b) How many of a learner's weak KCs does the top 5 reach (weak-KC
  coverage@5)? (c) How often does the top 5 contain what the learner did next
  (hit@5, MRR, NDCG@5)? Every "rules minus baseline" comes with a 95 %
  interval from resampling learners.
- **Absence.** Accuracy by time since the learner's last answer on the same KC,
  compared with the learner's own mean.

### Reference course (07)

The reference Moodle course (a placement quiz per unit; per KC a lesson,
practice and check quiz; challenge quizzes), with 300 simulated learners whose
attempts Moodle itself stored, goes through the same gate and replay, plus an
oracle AUC (the simulator's own answer probabilities) and a count of which
rules fire in the learners' top five. It is the only place where the placement
and check-quiz rules can fire (placement, skip to the check, practice before a
retry, retry cap, prerequisites, challenge). Its numbers describe the
simulator, so treat it as a **system test**, not as evidence about learners.

The live course workspace changes with every refresh Moodle requests, so the
experiment reads a **frozen copy** made once after training:
`python -m experiments.freeze_course --course <id>` copies the collected data
(simulated learners only, like the gate), the trained models and the decision
into `courses/frozen/<id>/`, marked `offline_only` so it can never reach
Moodle.

## Weak points, and what would make each experiment stronger

Ordered by how much each weak point limits what can be claimed.

| Weak point | Why it matters | Improvement |
| --- | --- | --- |
| **No learning gain.** Nobody followed the recommendations. | The replay can show the rules *target* weak KCs; it cannot show they *help*. | A study in which real learners receive the lists (Phase 2): compare later check scores with a course-order group. |
| **hit@5 rewards imitation.** EdNet-KT3 learners followed the app's own recommender. | Popularity and item-CF score highest because they copy the crowd. Agreement is not benefit. | Report hit@5 as a description of behaviour only; make coverage and later accuracy the main measures (already the case in the text). |
| **"Flagged KCs were weaker later" is partly KC difficulty.** A KC is flagged for low past accuracy; hard KCs get flagged more often. | The raw 0.610 vs 0.685 gap (default BKT; 0.565 vs 0.692 under fitted BKT) mixes KC difficulty with learner weakness. | **Checked in Notebook 06 (`experiments/replay/robustness.py`):** within the *same* KC (94 comparable KCs), flagged learners still score −0.059 [−0.095, −0.024] lower (KC-FE logit OR 0.773; under held-out `bkt_fitted` −0.108 [−0.173, −0.018], OR 0.599). About 77 % of the gap is within-KC learner weakness; offline data still cannot prove causal benefit. |
| **Weak-KC coverage uses the rules' own definition of "weak".** | Rules score well on a target they define. | **Checked in Notebook 06 (`experiments/replay/robustness.py`):** on future-error coverage@5 (KCs where the learner actually errs in the next 7 days), `rules` (0.117 default BKT / 0.147 `bkt_fitted`) beats `item_cf` (0.048), `popularity` (0.047), `random` (0.031) and `course_order` (0.021) by 2.4–5.6×; under default BKT `content_based` edges `rules` (0.134 vs 0.117, −0.018) by using all 5 slots, while under `bkt_fitted` `rules` matches `content_based` (0.147 vs 0.143, +0.005 [−0.031, +0.039]). |
| **Most rules are untested on real learners.** EdNet has no check quizzes and its course order is synthetic. | Retry, retry cap, prerequisites and challenge are tested only on simulated learners. | A Moodle course with real learners (Phase 2), or a public dataset with course structure and graded quizzes. |
| **Simulated learners (07) share the rules' assumptions.** | Results describe the simulator; agreement is partly circular. | 07 is presented as a system test and counts how often each rule fires; checking that each firing is correct (per persona) would complete it. |
| **One real dataset of one kind.** EdNet is a mobile TOEIC app with multiple-choice items. | How well the KT ranking carries over to Moodle courses is unknown. | Repeat 04 on a second public dataset supported by pyKT (for example ASSISTments) at matching cohort sizes. |
| **Deep models untuned on EdNet.** One configuration was used for all cohorts; the search (A1) ran only on the synthetic log. | AKT's tie with the logistic baseline at 1,000 learners could shift with tuning. | A validation-only search for AKT at 1,000 and 2,000 learners (the sizes where the decision changes). |
| **Small held-out groups.** The gate on EdNet-KT3 uses 200 test learners; the reference course 57. | Intervals are wide; one split. | Repeat the gate over several learner splits and report how often each decision is reached. |
| **The absence effect is an association.** | Learners who return after a long break may differ from others. | Model accuracy within learner and KC, with the item's difficulty, and fit a forgetting half-life. That half-life could then replace the fixed 7 days. |
| **Data not in the repository.** | An outsider can read every result but cannot rerun a notebook without the data. | The data zips for Colab ([COLAB.md](COLAB.md)) could be published as a dataset release (EdNet is CC BY-NC 4.0, so a non-commercial copy with attribution is allowed); the reference course can be rebuilt with `moodle_setup`. |

## Folder map

| Folder | What it is | Do you need to open it? |
| --- | --- | --- |
| `notebooks/` | The experiments, run, with outputs | **Yes: start here** |
| `results/` | Local copies of the aggregate tables the notebooks write, by experiment (`kt_benchmark/`, `ednet_kt3/`, `reference_course/`). Git-ignored | Only to quote a number |
| `replay/` | The offline replay (`recommend.py evaluate` runs it) | No: the code behind 06 and 07 |
| `ednet_kt3/` | Converts EdNet-KT3 into a course export ([README](ednet_kt3/README.md): download links) | No |
| `context_rules/` | Accuracy by time since the last answer (`absence.py`) | No |
| `course_gate/` | Oracle AUC on a simulated course (the best any model could reach on the simulator's answers) | No |
| `kt_benchmark/` | Benchmark pipeline: cohort sampling, training runner, baselines, fairness checks ([README](kt_benchmark/README.md), [full write-up](kt_benchmark/EDNET_KT1_BENCHMARK.md)) | No |
| `results.py` | Helpers the notebooks share | No |
| `freeze_course.py` | Makes the frozen copy of a Moodle course that notebook 07 reads | No |
| `colab.py`, `make_colab_bundle.py`, [`COLAB.md`](COLAB.md) | Running the notebooks on Google Colab: the shared first-cell setup, the data zips, the steps | Only to run on Colab |

Raw data (`data/`) and course workspaces (`courses/`) are not in the
repository.

## Running a notebook

From the repository root, with the `.venv-kt` environment:

```bash
.venv-kt/bin/jupyter nbconvert --to notebook --execute --inplace experiments/notebooks/06_real_learners_ednet_kt3.ipynb
```

Notebooks 05–07 have a switch in their first cell: `RUN = "saved"` shows the
stored results, `"recompute"` recomputes every number on CPU from the saved
data and model predictions (no training), `"retrain"` trains again (GPU).
Notebook 03 trains only when `DRY_RUN = False`. Notebooks 01–04 and A1 also
copy their figures and LaTeX tables into the report folder when it exists;
tables edited by hand there are never overwritten.

**The record.** For Phase 1 the executed notebooks in this repository, with
their saved outputs, are the published record of every result; reading them
needs no external link and no data.

**On Google Colab (optional):** a notebook opened in Colab (File > Open
notebook > GitHub) runs as it is: its first cell clones this repository and
unpacks the experiment's data zip from your Google Drive; nothing is retrained.
Setup: [COLAB.md](COLAB.md).
