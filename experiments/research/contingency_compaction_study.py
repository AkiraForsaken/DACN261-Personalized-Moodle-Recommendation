#!/usr/bin/env python3
"""E4: Failure-branch storage compaction study on courses/frozen/13/.

Measures how limiting precomputed failure-branch ("contingency") quizzes per
learner via ``recommender.generate.generate(..., max_contingency_quizzes=K)``
affects row counts, CSV/ZIP payload size, and failure-branch hit rate on real
failed check-quiz attempts in the simulated 300-learner reference course.

Strictly read-only on ``courses/frozen/13/``. Temporary outputs live under
``/tmp/afk_exp_e4/`` and are removed on exit.

Outputs (under ``experiments/results/afk_2026_12_27/``):
  - ``e4_contingency_compaction.csv``
  - ``e4_contingency_compaction.json``
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.replay.evaluate import DAY, choose_cutoffs, load_activity_log
from knowledge_engine.estimate import estimate
from learner_model.builder import build_complete_learner_model
from recommender import schemas
from recommender.generate import generate

SOURCE_COURSE = ROOT / "courses" / "frozen" / "13"
OUT_DIR = ROOT / "experiments" / "results" / "afk_2026_12_27"
TMP_ROOT = Path("/tmp/afk_exp_e4")
GENERATED_AT = "2026-12-27T00:00:00+00:00"
K_VALUES = [0, 1, 2, 3, 5, 8, None]


def _k_label(k: int | None) -> str:
    return "all" if k is None else str(k)


def _zip_size_bytes(csv_path: Path, zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(csv_path, arcname=csv_path.name)
    return zip_path.stat().st_size


def _load_check_quiz_failures(data_dir: Path) -> pd.DataFrame:
    """Return failed finished check-quiz attempts mapped to course_module_id."""
    catalog = pd.read_csv(data_dir / "activity_catalog.csv")
    checks = catalog[
        catalog["activity_type"].eq("quiz") & catalog["quiz_role"].eq("check")
    ][["activity_id", "course_module_id", "pass_fraction"]].copy()
    checks["quiz_id"] = pd.to_numeric(checks["activity_id"], errors="raise").astype(int)
    checks["course_module_id"] = pd.to_numeric(checks["course_module_id"], errors="raise").astype(int)
    checks["pass_fraction"] = pd.to_numeric(checks["pass_fraction"], errors="coerce")

    qa = pd.read_csv(data_dir / "quiz_attempts.csv", dtype={"learner_id": str})
    qa = qa[qa["state"].eq("finished")].copy()
    qa["quiz_id"] = pd.to_numeric(qa["quiz_id"], errors="coerce").astype("Int64")
    merged = qa.merge(checks[["quiz_id", "course_module_id", "pass_fraction"]], on="quiz_id", how="inner")
    merged["normalized_score"] = pd.to_numeric(merged["normalized_score"], errors="coerce")
    merged["finish_time_unix"] = pd.to_numeric(merged["finish_time_unix"], errors="coerce")
    merged["mastery_threshold_reached"] = pd.to_numeric(
        merged["mastery_threshold_reached"], errors="coerce"
    )
    # Fail definition matches mastery_threshold_reached == 0 (consistent with Moodle pass rule).
    failed = merged[merged["mastery_threshold_reached"].eq(0)].copy()
    failed = failed.dropna(subset=["finish_time_unix", "course_module_id"])
    failed["course_module_id"] = failed["course_module_id"].astype(int)
    failed["finish_time_unix"] = failed["finish_time_unix"].astype(np.int64)
    return failed.sort_values(["learner_id", "finish_time_unix"], kind="mergesort").reset_index(drop=True)


def _branch_triggers_by_learner(rec_csv: Path) -> dict[str, set[int]]:
    df = pd.read_csv(
        rec_csv,
        usecols=["learner_id", "group", "trigger_cmid"],
        dtype={"learner_id": str},
    )
    cont = df[df["group"].eq(schemas.GROUP_CONTINGENCY)].copy()
    if cont.empty:
        return {}
    cont["trigger_cmid"] = pd.to_numeric(cont["trigger_cmid"], errors="coerce").dropna().astype(int)
    return cont.groupby("learner_id")["trigger_cmid"].apply(set).to_dict()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        data_dir = SOURCE_COURSE / "data"
        final_lm_dir = SOURCE_COURSE / "learner_model"
        failed_checks = _load_check_quiz_failures(data_dir)
        log = load_activity_log(data_dir)
        cutoffs = choose_cutoffs(log, n_cutoffs=6)
        horizon_s = 7 * DAY

        print(
            f"Course 13 check-quiz failures: {len(failed_checks)} attempts across "
            f"{failed_checks['learner_id'].nunique()} learners; "
            f"6 temporal cutoffs: {cutoffs}"
        )

        # 1) Final-snapshot compaction measurements (300 learners, full state).
        snapshot_stats: dict[str, dict] = {}
        baseline_total_rows = None
        baseline_branch_rows = None
        baseline_csv_bytes = None
        baseline_zip_bytes = None

        for k in K_VALUES:
            label = _k_label(k)
            out_dir = TMP_ROOT / f"final_k_{label}"
            t0 = time.perf_counter()
            generate(
                final_lm_dir,
                data_dir,
                out_dir,
                full_queue=True,
                max_contingency_quizzes=k,
                generated_at=GENERATED_AT,
            )
            wall_s = time.perf_counter() - t0
            rec_csv = out_dir / "recommendations.csv"
            zip_path = out_dir / "recommendations.zip"
            csv_bytes = rec_csv.stat().st_size
            zip_bytes = _zip_size_bytes(rec_csv, zip_path)

            meta = pd.read_csv(rec_csv, usecols=["learner_id", "group"], dtype={"learner_id": str})
            total_rows = int(len(meta))
            branch_rows = int(meta["group"].eq(schemas.GROUP_CONTINGENCY).sum())
            queue_rows = total_rows - branch_rows
            n_learners = int(meta["learner_id"].nunique())

            if k is None:
                baseline_total_rows = total_rows
                baseline_branch_rows = branch_rows
                baseline_csv_bytes = csv_bytes
                baseline_zip_bytes = zip_bytes

            snapshot_stats[label] = {
                "max_contingency_quizzes": label,
                "k_value": k,
                "learners": n_learners,
                "total_rows": total_rows,
                "queue_rows": queue_rows,
                "branch_rows": branch_rows,
                "rows_per_learner": round(total_rows / max(n_learners, 1), 2),
                "branch_rows_per_learner": round(branch_rows / max(n_learners, 1), 2),
                "csv_bytes": csv_bytes,
                "zip_bytes": zip_bytes,
                "csv_mb": round(csv_bytes / (1024 * 1024), 4),
                "zip_mb": round(zip_bytes / (1024 * 1024), 4),
                "compression_ratio": round(csv_bytes / max(zip_bytes, 1), 2),
                "generate_wall_s": round(wall_s, 4),
            }
            print(
                f"  final K={label:>3}: total={total_rows:>6} (queue={queue_rows:>5}, "
                f"branch={branch_rows:>5}), csv={csv_bytes/1048576:.2f} MB, "
                f"zip={zip_bytes/1048576:.2f} MB, time={wall_s:.2f}s"
            )

        # Fill reduction % relative to K=None.
        for label, st in snapshot_stats.items():
            st["row_reduction_pct"] = round(
                100.0 * (baseline_total_rows - st["total_rows"]) / baseline_total_rows, 2
            )
            st["branch_reduction_pct"] = round(
                100.0 * (baseline_branch_rows - st["branch_rows"]) / max(baseline_branch_rows, 1), 2
            )
            st["csv_reduction_pct"] = round(
                100.0 * (baseline_csv_bytes - st["csv_bytes"]) / baseline_csv_bytes, 2
            )
            st["zip_reduction_pct"] = round(
                100.0 * (baseline_zip_bytes - st["zip_bytes"]) / baseline_zip_bytes, 2
            )

        # 2) Temporal failure-branch hit rate across 6 cutoffs (zero leakage!).
        # For each cutoff T, rebuild BKT state up to T-1 and learner model strictly before T.
        # Then for each failed check-quiz attempt in [T, T + 7 days), check whether its
        # course_module_id had a precomputed failure branch in recommendations.csv.
        # Also evaluate the FIRST failed check-quiz attempt per learner in [T, T + 7 days),
        # and ALL remaining failed check-quiz attempts in [T, inf).
        hit_counts = {
            _k_label(k): {
                "failures_7d": 0,
                "hits_7d": 0,
                "first_fail_7d": 0,
                "first_fail_hits_7d": 0,
                "failures_all_future": 0,
                "hits_all_future": 0,
                "unique_quiz_fail_7d": 0,
                "unique_quiz_hits_7d": 0,
                "total_rows_sum": 0,
                "branch_rows_sum": 0,
            }
            for k in K_VALUES
        }

        per_cutoff_records = []
        for idx, cutoff in enumerate(cutoffs, start=1):
            c_dir = TMP_ROOT / f"cutoff_{idx}_{cutoff}"
            ks_dir = c_dir / "ks"
            lm_dir = c_dir / "lm"
            estimate(
                data_dir,
                ks_dir,
                as_of=cutoff - 1,
                active_model_file=SOURCE_COURSE / "knowledge" / "active_model.json",
                force_estimator="bkt",
            )
            build_complete_learner_model(
                data_dir=data_dir,
                output_dir=lm_dir,
                knowledge_state_file=ks_dir / "learner_kc_state.csv",
                as_of=cutoff,
            )
            fut_all = failed_checks[failed_checks["finish_time_unix"] >= cutoff]
            fut_7d = fut_all[fut_all["finish_time_unix"] < cutoff + horizon_s]
            first_7d = fut_7d.groupby("learner_id", sort=False).first().reset_index()
            uniq_7d = fut_7d[["learner_id", "course_module_id"]].drop_duplicates()

            for k in K_VALUES:
                label = _k_label(k)
                out_dir = c_dir / f"rec_k_{label}"
                generate(
                    lm_dir,
                    data_dir,
                    out_dir,
                    full_queue=True,
                    max_contingency_quizzes=k,
                    generated_at=GENERATED_AT,
                )
                triggers = _branch_triggers_by_learner(out_dir / "recommendations.csv")
                meta = pd.read_csv(out_dir / "recommendations.csv", usecols=["group"])
                b_rows = int(meta["group"].eq(schemas.GROUP_CONTINGENCY).sum())
                t_rows = int(len(meta))

                hits_7d = sum(
                    1
                    for lid, cmid in zip(fut_7d["learner_id"], fut_7d["course_module_id"])
                    if cmid in triggers.get(lid, ())
                )
                first_hits = sum(
                    1
                    for lid, cmid in zip(first_7d["learner_id"], first_7d["course_module_id"])
                    if cmid in triggers.get(lid, ())
                )
                uniq_hits = sum(
                    1
                    for lid, cmid in zip(uniq_7d["learner_id"], uniq_7d["course_module_id"])
                    if cmid in triggers.get(lid, ())
                )
                hits_all = sum(
                    1
                    for lid, cmid in zip(fut_all["learner_id"], fut_all["course_module_id"])
                    if cmid in triggers.get(lid, ())
                )

                hc = hit_counts[label]
                hc["failures_7d"] += int(len(fut_7d))
                hc["hits_7d"] += int(hits_7d)
                hc["first_fail_7d"] += int(len(first_7d))
                hc["first_fail_hits_7d"] += int(first_hits)
                hc["unique_quiz_fail_7d"] += int(len(uniq_7d))
                hc["unique_quiz_hits_7d"] += int(uniq_hits)
                hc["failures_all_future"] += int(len(fut_all))
                hc["hits_all_future"] += int(hits_all)
                hc["total_rows_sum"] += t_rows
                hc["branch_rows_sum"] += b_rows

                per_cutoff_records.append(
                    {
                        "cutoff_idx": idx,
                        "cutoff_unix": int(cutoff),
                        "max_contingency_quizzes": label,
                        "failures_7d": int(len(fut_7d)),
                        "hits_7d": int(hits_7d),
                        "first_fail_7d": int(len(first_7d)),
                        "first_fail_hits_7d": int(first_hits),
                        "total_rows": t_rows,
                        "branch_rows": b_rows,
                    }
                )
            print(
                f"  cutoff {idx}/6 ({cutoff}): fut_7d_fails={len(fut_7d)}, "
                f"first_7d_learners={len(first_7d)}, fut_all_fails={len(fut_all)}"
            )

        rows = []
        for k in K_VALUES:
            label = _k_label(k)
            st = dict(snapshot_stats[label])
            hc = hit_counts[label]
            st["temporal_failures_7d"] = hc["failures_7d"]
            st["temporal_hits_7d"] = hc["hits_7d"]
            st["failure_hit_rate_7d"] = round(
                hc["hits_7d"] / max(hc["failures_7d"], 1), 4
            )
            st["temporal_first_fail_7d"] = hc["first_fail_7d"]
            st["temporal_first_fail_hits_7d"] = hc["first_fail_hits_7d"]
            st["first_failure_hit_rate_7d"] = round(
                hc["first_fail_hits_7d"] / max(hc["first_fail_7d"], 1), 4
            )
            st["temporal_unique_quiz_fail_7d"] = hc["unique_quiz_fail_7d"]
            st["temporal_unique_quiz_hits_7d"] = hc["unique_quiz_hits_7d"]
            st["unique_quiz_hit_rate_7d"] = round(
                hc["unique_quiz_hits_7d"] / max(hc["unique_quiz_fail_7d"], 1), 4
            )
            st["temporal_failures_all_future"] = hc["failures_all_future"]
            st["temporal_hits_all_future"] = hc["hits_all_future"]
            st["failure_hit_rate_all_future"] = round(
                hc["hits_all_future"] / max(hc["failures_all_future"], 1), 4
            )
            st["cutoff_avg_total_rows"] = round(hc["total_rows_sum"] / len(cutoffs), 1)
            st["cutoff_avg_branch_rows"] = round(hc["branch_rows_sum"] / len(cutoffs), 1)
            rows.append(st)

        df_out = pd.DataFrame(rows)
        csv_out = OUT_DIR / "e4_contingency_compaction.csv"
        json_out = OUT_DIR / "e4_contingency_compaction.json"
        df_out.to_csv(csv_out, index=False)

        payload = {
            "experiment": "E4_contingency_compaction",
            "source_course": str(SOURCE_COURSE.relative_to(ROOT)),
            "generated_at": GENERATED_AT,
            "n_learners": 300,
            "n_check_quiz_failures_total": int(len(failed_checks)),
            "n_learners_with_check_failure": int(failed_checks["learner_id"].nunique()),
            "cutoffs_unix": [int(c) for c in cutoffs],
            "horizon_days": 7,
            "hit_rate_definition": (
                "Zero-leakage temporal replay across 6 cutoffs (20%-80% quantiles of activity). "
                "At each cutoff T, BKT states use answers <= T-1 and learner profiles use events < T. "
                "A failed check-quiz attempt (mastery_threshold_reached == 0) in [T, T+7d) is a hit if "
                "its course_module_id appears as trigger_cmid in that learner's contingency rows. "
                "First-failure hit rate restricts to each learner's first failed check quiz in [T, T+7d)."
            ),
            "results": rows,
            "per_cutoff": per_cutoff_records,
        }
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        print("\n=== E4 Summary ===")
        cols = [
            "max_contingency_quizzes",
            "total_rows",
            "queue_rows",
            "branch_rows",
            "rows_per_learner",
            "csv_mb",
            "zip_mb",
            "compression_ratio",
            "row_reduction_pct",
            "failure_hit_rate_7d",
            "first_failure_hit_rate_7d",
            "failure_hit_rate_all_future",
        ]
        print(df_out[cols].to_string(index=False))
        print(f"\nSaved {csv_out} and {json_out}")
    finally:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)


if __name__ == "__main__":
    main()
