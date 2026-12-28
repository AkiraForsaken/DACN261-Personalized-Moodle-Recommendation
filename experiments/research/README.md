# Research Experiments (Phase 2 / Capstone Extensions)

Standalone, reproducible experiments extending the Phase 1 thesis evaluation (`Final_report.pdf` §6.3–6.4) without modifying any existing course workspace, notebook, or curated benchmark artifact.

All source workspaces (`courses/frozen/13/`, `courses/ednet/2001/`, `courses/ednet/2005/`) are read strictly read-only. Temporary working directories live under `/tmp/afk_exp_*` and are deleted on exit. Results are written under `experiments/results/afk_2026_12_27/` (git-ignored).

## Prerequisites

- Run with the KT virtualenv (`.venv-kt`, Python 3.11, PyTorch + CUDA, `pykt-toolkit==0.0.38`, `scipy`, `scikit-learn`).
- When running CUDA experiments (E1, E2, E5), set `TRITON_CACHE_DIR=/tmp/afk_exp_triton` (each script sets or passes this automatically) and remove `/tmp/afk_exp_triton` when finished.

## Scripts

| ID | Script | Dataset (read-only) | Output files (`experiments/results/afk_2026_12_27/`) | Purpose |
|---|---|---|---|---|
| E1 | `akt_probing_study.py` | `courses/ednet/2005/` (25 held-out test learners, 11,410 supported questions) | `e1_akt_probing.{csv,json}` | Compares naive all-question AKT scoring (timed on 3 learners) vs exact prefix-cached all-question scoring vs stratified probing (`k in {1, 3, 5, 10, 20}` via `choose_representative_questions`) on speed, KC-level MAE/p95/max error, Spearman rank correlation, and weak-KC screening agreement at `0.60` (F1, Jaccard, Cohen's kappa). |
| E2 | `multisplit_gate_stability.py` | `courses/ednet/2001/` (1,000 real learners) | `e2_multisplit_stability.{csv,json}` | Repeats the promotion gate across 5 independent learner splits (seeds `101, 102, 103, 104, 105`, using the repo's 70/10/20 `SPLIT_RATIOS` from `knowledge_tracing/prepare_data.py`), comparing Default BKT, Fitted per-KC BKT, Cross-fitted 4-feature Logistic baseline, and AKT (`seed=42`, temperature-scaled on validation) with paired learner-bootstrap 95% CIs (1,000 reps). Includes a CPU sanity check on original split seed `20240116`. |
| E3 | `forgetting_and_uncertainty_replay.py` | `courses/ednet/2001/` | `e3_forgetting_bkt.{csv,json}`, `e3_beta_screening.{csv,json}` | (a) Time-decay forgetting BKT (`p_eff = p_init + (p - p_init) * exp(-ln(2) * dt_days / half_life_days)`) across `half_life_days in {14, 30, 60, 90, inf}` on held-out test targets, overall and post-break (`<7d`, `7-30d`, `>30d`). (b) Beta-posterior weak-KC screening (`P(theta < 0.60) > gamma` for uniform `Beta(1,1)` and causal-prior `Beta(2*p0, 2*(1-p0))`, `gamma in {0.70, 0.80, 0.85, 0.90}`) vs finalized `(n >= 3, p < 0.60)` across 6 temporal cutoffs and a 7-day horizon. |
| E4 | `contingency_compaction_study.py` | `courses/frozen/13/` (300 simulated learners) | `e4_contingency_compaction.{csv,json}` | Sweeps `recommender.generate.generate(..., max_contingency_quizzes=K)` across `K in {0, 1, 2, 3, 5, 8, None}` for row counts, CSV/ZIP payload sizes, compression ratio, and zero-leakage temporal failure-branch hit rate over 6 cutoffs (7-day and all-future failed check-quiz attempts). |
| E5 | `pipeline_benchmark.py` | `courses/frozen/13/`, `courses/ednet/2001/`, `courses/ednet/2005/` | `e5_before_after.{csv,json}` | Benchmarks the optimized codebase against the recorded pre-optimization baseline (Course 13 1-learner warm/cold/persistent `WarmStageClient`, Course 13 300-learner BKT, EdNet-2001 1,000-learner BKT, and EdNet-2005 3-learner AKT CUDA cold/warm cache/export), including parity checks when `/tmp/afk_baseline_refs/` is present. |

## Running

```bash
.venv-kt/bin/python experiments/research/akt_probing_study.py
.venv-kt/bin/python experiments/research/multisplit_gate_stability.py --seeds 101 102 103 104 105
.venv-kt/bin/python experiments/research/forgetting_and_uncertainty_replay.py
.venv-kt/bin/python experiments/research/contingency_compaction_study.py
.venv-kt/bin/python experiments/research/pipeline_benchmark.py
rm -rf /tmp/afk_exp_*
```

For a fast CPU-only check of E2 without AKT retraining, pass `--skip-akt`.

## Methodological Notes

- **E2 split ratio:** Uses `70/10/20` train/valid/test to match `knowledge_tracing/prepare_data.py:SPLIT_RATIOS` and stay directly comparable with `courses/ednet/2001/knowledge/active_model.json`.
- **E3(b) prior:** `Beta(2*p0, 2*(1-p0))` sets `p0` to the causal global accuracy of all answers strictly before each cutoff `T` (no future leakage).
- **E5 offline-only handling:** `courses/frozen/13/data/collection_manifest.json` sets `offline_only: true`. E5 strips that key only inside a temporary copy under `/tmp/afk_exp_e5/` so `build_bundle` can be timed; the workspace itself is never modified.
- **E4 failure definition:** Uses `mastery_threshold_reached == 0` on finished `quiz_role == "check"` attempts. Even at `K=all`, hit rate is below 100% because check quizzes already marked stuck (retry cap reached) intentionally omit contingency branches.
