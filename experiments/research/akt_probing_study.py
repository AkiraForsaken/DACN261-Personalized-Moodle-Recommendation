#!/usr/bin/env python3
"""E1: AKT inference optimization — exact prefix caching vs stratified probing.

Evaluates on 25 held-out test learners from ``courses/ednet/2005/`` (promoted
AKT checkpoint, CUDA) across all training-supported questions:
  - Naive all-question scoring (``use_prefix_cache=False``), timed on 3
    learners for reference (and parity-checked against exact prefix caching).
  - Exact prefix-cached all-question scoring (``use_prefix_cache=True``) on
    all 25 held-out learners (exact reference).
  - Stratified question probing with ``k in {1, 3, 5, 10, 20}`` questions per
    KC via ``choose_representative_questions`` (prefix-cached).

Reports speedups, KC-level probability error (MAE, p95, max), Spearman rank
correlation, and downstream weak-KC screening agreement at threshold ``0.60``
(F1, Jaccard, Cohen's kappa).

Strictly read-only on ``courses/ednet/2005/``.

Outputs (under ``experiments/results/afk_2026_12_27/``):
  - ``e1_akt_probing.csv``
  - ``e1_akt_probing.json``
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/afk_exp_triton")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, jaccard_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge_tracing.export_states import (
    choose_representative_questions,
    load_answer_events,
    load_training_question_ids,
    training_supported_questions,
)
from knowledge_tracing.inference import (
    clear_model_cache,
    load_selected_model_cached,
    score_akt_questions,
)
from knowledge_engine import config as ke_config
from knowledge_tracing.kt_common import load_data_config, resolve_from_base, use_course_kt_dir

DATASET_NAME = ke_config.DEEP_DATASET_NAME

COURSE_DIR = ROOT / "courses" / "ednet" / "2005"
KT_DIR = COURSE_DIR / "kt"
DATA_DIR = COURSE_DIR / "data"
OUT_DIR = ROOT / "experiments" / "results" / "afk_2026_12_27"
AS_OF = "2026-12-27T00:00:00+00:00"
N_LEARNERS = 25
NAIVE_TIMED_LEARNERS = 3
PROBE_KS = [1, 3, 5, 10, 20]
WEAK_THRESHOLD = 0.60
BATCH_SIZE = 128
DEVICE = "cuda"


def _select_test_learners(split_csv: Path, n: int) -> list[str]:
    splits = pd.read_csv(split_csv, dtype={"learner_id": str})
    test = splits[splits["split"].eq("test")].sort_values("learner_id").reset_index(drop=True)
    # Deterministic evenly spaced slice across sorted test learners (reproducible, diverse lengths).
    positions = np.linspace(0, len(test) - 1, n, dtype=int)
    return test.iloc[positions]["learner_id"].tolist()


def _kc_means(questions_df: pd.DataFrame, scores: np.ndarray, kc_order: list[str]) -> np.ndarray:
    tmp = pd.DataFrame({"kc_id": questions_df["kc_id"].to_numpy(), "score": scores})
    grouped = tmp.groupby("kc_id")["score"].mean()
    return np.array([float(grouped[kc]) for kc in kc_order], dtype=float)


def _screening_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n_flagged_exact": int(y_true.sum()),
        "n_flagged_method": int(y_pred.sum()),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "jaccard": round(float(jaccard_score(y_true, y_pred, zero_division=0)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
    }


def _compare_to_exact(
    exact_mat: np.ndarray,
    cand_mat: np.ndarray,
    threshold: float = WEAK_THRESHOLD,
) -> dict:
    diff = np.abs(cand_mat - exact_mat).ravel()
    exact_flat = exact_mat.ravel()
    cand_flat = cand_mat.ravel()
    rho_all = float(spearmanr(exact_flat, cand_flat).statistic)
    per_learner_rho = [
        float(spearmanr(exact_mat[i], cand_mat[i]).statistic)
        for i in range(exact_mat.shape[0])
    ]
    exact_weak = (exact_flat < threshold).astype(int)
    cand_weak = (cand_flat < threshold).astype(int)
    screen = _screening_metrics(exact_weak, cand_weak)
    return {
        "mae": round(float(diff.mean()), 6),
        "p95_abs_err": round(float(np.percentile(diff, 95)), 6),
        "max_abs_err": round(float(diff.max()), 6),
        "spearman_rho": round(rho_all, 6),
        "mean_learner_spearman_rho": round(float(np.mean(per_learner_rho)), 6),
        **screen,
    }


def main() -> None:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("/tmp/afk_exp_triton").mkdir(parents=True, exist_ok=True)

    with use_course_kt_dir(KT_DIR):
        data_cfg = load_data_config(DATASET_NAME)
        mapping_dir = Path(data_cfg.get("mapping_dir", resolve_from_base("data/processed", DATASET_NAME)))
        question_map = pd.read_csv(mapping_dir / "question_map.csv")
        concept_map = pd.read_csv(mapping_dir / "concept_map.csv")
        split_csv = mapping_dir / "split_assignments.csv"

        supported = training_supported_questions(
            question_map, concept_map, load_training_question_ids(data_cfg)
        )
        kc_order = sorted(concept_map["kc_id"].astype(str).tolist())
        maxlen = int(data_cfg["maxlen"])

        learner_ids = _select_test_learners(split_csv, N_LEARNERS)
        if not all(lid.startswith("u") for lid in learner_ids):
            raise RuntimeError(f"Expected EdNet learner IDs, got {learner_ids[:5]}")
        print(
            f"EdNet-2005: {len(supported):,} supported questions, {len(kc_order)} KCs, "
            f"{len(learner_ids)} held-out test learners (naive timed on first {NAIVE_TIMED_LEARNERS})"
        )

        # Read only the 25 selected learners' answer events (memory-friendly on 328 MB CSV).
        selected_set = set(learner_ids)
        events = load_answer_events(DATA_DIR / "question_answer_events.csv", as_of=AS_OF)
        events = events[events["learner_id"].isin(selected_set)].copy()
        q_lookup = question_map.set_index("item_id")["questions"]
        c_lookup = concept_map.set_index("kc_id")["concepts"]
        events["question_idx"] = events["item_id"].map(q_lookup).astype(int)
        events["concept_idx"] = events["kc_id"].map(c_lookup).astype(int)
        histories = {
            lid: (
                g["concept_idx"].tolist(),
                g["correct"].tolist(),
                g["question_idx"].tolist(),
            )
            for lid, g in events.groupby("learner_id", sort=False)
        }
        hist_lens = {lid: len(histories.get(lid, ([], [], []))[0]) for lid in learner_ids}
        print(f"History lengths: min={min(hist_lens.values())}, median={int(np.median(list(hist_lens.values())))}, max={max(hist_lens.values())}")

        clear_model_cache()
        t_load0 = time.perf_counter()
        model, target_device, selection, digest = load_selected_model_cached(DEVICE, DATASET_NAME)
        model_load_s = time.perf_counter() - t_load0
        print(f"Loaded AKT checkpoint on {target_device} in {model_load_s:.2f}s (device={torch.cuda.get_device_name(0)})")

        all_q_ids = supported["questions"].astype(int).tolist()
        all_c_ids = supported["concepts"].astype(int).tolist()

        # GPU warmup
        w_c, w_r, w_q = histories[learner_ids[0]]
        _ = score_akt_questions(
            model, target_device, w_c, w_r, w_q,
            all_q_ids[:128], all_c_ids[:128], maxlen=maxlen, batch_size=BATCH_SIZE, use_prefix_cache=True,
        )
        torch.cuda.synchronize()

        # 1) Naive all-question on first 3 learners (reference timing + exact parity check).
        naive_times = []
        naive_kc_mat = np.zeros((NAIVE_TIMED_LEARNERS, len(kc_order)), dtype=float)
        for i, lid in enumerate(learner_ids[:NAIVE_TIMED_LEARNERS]):
            c_seq, r_seq, q_seq = histories[lid]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            scores = score_akt_questions(
                model, target_device, c_seq, r_seq, q_seq,
                all_q_ids, all_c_ids, maxlen=maxlen, batch_size=BATCH_SIZE, use_prefix_cache=False,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            naive_times.append(dt)
            naive_kc_mat[i] = _kc_means(supported, scores, kc_order)
            print(f"  naive  {lid} (len={len(c_seq):3d}): {dt:.3f}s")
        naive_sec_per_learner = float(np.mean(naive_times))

        # 2) Exact prefix-cached all-question on all 25 held-out learners.
        cached_times = []
        exact_mat = np.zeros((len(learner_ids), len(kc_order)), dtype=float)
        for i, lid in enumerate(learner_ids):
            c_seq, r_seq, q_seq = histories[lid]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            scores = score_akt_questions(
                model, target_device, c_seq, r_seq, q_seq,
                all_q_ids, all_c_ids, maxlen=maxlen, batch_size=BATCH_SIZE, use_prefix_cache=True,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            cached_times.append(dt)
            exact_mat[i] = _kc_means(supported, scores, kc_order)
        cached_sec_per_learner = float(np.mean(cached_times))
        cached_3_sec_per_learner = float(np.mean(cached_times[:NAIVE_TIMED_LEARNERS]))
        parity_3 = _compare_to_exact(naive_kc_mat, exact_mat[:NAIVE_TIMED_LEARNERS])
        print(
            f"  cached-all (25 learners): {cached_sec_per_learner:.4f}s/learner "
            f"(first 3: {cached_3_sec_per_learner:.4f}s/learner, speedup vs naive={naive_sec_per_learner/cached_3_sec_per_learner:.1f}x, "
            f"max_abs_diff_vs_naive={parity_3['max_abs_err']:.2e})"
        )

        rows = [
            {
                "method": "naive_all_question",
                "k_per_kc": "all",
                "n_questions_scored": len(supported),
                "n_learners_timed": NAIVE_TIMED_LEARNERS,
                "seconds_per_learner": round(naive_sec_per_learner, 4),
                "total_25_learners_est_s": round(naive_sec_per_learner * len(learner_ids), 2),
                "speedup_vs_naive": 1.0,
                "speedup_vs_cached_all": round(cached_3_sec_per_learner / naive_sec_per_learner, 4),
                "mae": 0.0,
                "p95_abs_err": 0.0,
                "max_abs_err": 0.0,
                "spearman_rho": 1.0,
                "mean_learner_spearman_rho": 1.0,
                "n_flagged_exact": int((exact_mat[:NAIVE_TIMED_LEARNERS] < WEAK_THRESHOLD).sum()),
                "n_flagged_method": int((naive_kc_mat < WEAK_THRESHOLD).sum()),
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "jaccard": 1.0,
                "cohen_kappa": 1.0,
                "note": "timed on first 3 held-out learners (exact reference for parity)",
            },
            {
                "method": "cached_all_question",
                "k_per_kc": "all",
                "n_questions_scored": len(supported),
                "n_learners_timed": len(learner_ids),
                "seconds_per_learner": round(cached_sec_per_learner, 4),
                "total_25_learners_est_s": round(float(np.sum(cached_times)), 3),
                "speedup_vs_naive": round(naive_sec_per_learner / cached_sec_per_learner, 2),
                "speedup_vs_cached_all": 1.0,
                **_compare_to_exact(exact_mat, exact_mat),
                "note": f"exact prefix-cached parity vs naive (first 3): max_abs_err={parity_3['max_abs_err']:.2e}",
            },
        ]

        # 3) Stratified probing k in {1, 3, 5, 10, 20} (prefix-cached).
        for k in PROBE_KS:
            subset = choose_representative_questions(supported, k)
            sub_q = subset["questions"].astype(int).tolist()
            sub_c = subset["concepts"].astype(int).tolist()
            probe_times = []
            probe_mat = np.zeros((len(learner_ids), len(kc_order)), dtype=float)
            for i, lid in enumerate(learner_ids):
                c_seq, r_seq, q_seq = histories[lid]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                scores = score_akt_questions(
                    model, target_device, c_seq, r_seq, q_seq,
                    sub_q, sub_c, maxlen=maxlen, batch_size=BATCH_SIZE, use_prefix_cache=True,
                )
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                probe_times.append(dt)
                probe_mat[i] = _kc_means(subset, scores, kc_order)
            sec_per = float(np.mean(probe_times))
            metrics = _compare_to_exact(exact_mat, probe_mat)
            rows.append(
                {
                    "method": f"stratified_probe_k{k}",
                    "k_per_kc": str(k),
                    "n_questions_scored": len(subset),
                    "n_learners_timed": len(learner_ids),
                    "seconds_per_learner": round(sec_per, 4),
                    "total_25_learners_est_s": round(float(np.sum(probe_times)), 3),
                    "speedup_vs_naive": round(naive_sec_per_learner / sec_per, 2),
                    "speedup_vs_cached_all": round(cached_sec_per_learner / sec_per, 2),
                    **metrics,
                    "note": "choose_representative_questions + exact prefix cache",
                }
            )
            print(
                f"  probe k={k:2d} ({len(subset):4d} q): {sec_per:.4f}s/learner "
                f"({naive_sec_per_learner/sec_per:6.1f}x vs naive, {cached_sec_per_learner/sec_per:4.2f}x vs cached-all), "
                f"MAE={metrics['mae']:.4f}, p95={metrics['p95_abs_err']:.4f}, "
                f"rho={metrics['spearman_rho']:.4f}, F1={metrics['f1']:.4f}, kappa={metrics['cohen_kappa']:.4f}"
            )

    df_out = pd.DataFrame(rows)
    csv_out = OUT_DIR / "e1_akt_probing.csv"
    json_out = OUT_DIR / "e1_akt_probing.json"
    df_out.to_csv(csv_out, index=False)

    payload = {
        "experiment": "E1_akt_probing",
        "course": "courses/ednet/2005",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "checkpoint_sha256": digest,
        "as_of": AS_OF,
        "n_supported_questions": len(supported),
        "n_kcs": len(kc_order),
        "n_held_out_learners": len(learner_ids),
        "learner_ids": learner_ids,
        "history_lengths": hist_lens,
        "naive_timed_learners": learner_ids[:NAIVE_TIMED_LEARNERS],
        "naive_times_s": [round(t, 4) for t in naive_times],
        "cached_3_sec_per_learner": round(cached_3_sec_per_learner, 4),
        "speedup_cached_vs_naive_same_3": round(naive_sec_per_learner / cached_3_sec_per_learner, 2),
        "parity_cached_vs_naive_first_3": parity_3,
        "model_load_s": round(model_load_s, 4),
        "weak_threshold": WEAK_THRESHOLD,
        "batch_size": BATCH_SIZE,
        "results": rows,
    }
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== E1 Summary ===")
    cols = [
        "method", "n_questions_scored", "seconds_per_learner",
        "speedup_vs_naive", "speedup_vs_cached_all",
        "mae", "p95_abs_err", "max_abs_err", "spearman_rho", "f1", "jaccard", "cohen_kappa",
    ]
    print(df_out[cols].to_string(index=False))
    print(f"\nSaved {csv_out} and {json_out}")


if __name__ == "__main__":
    main()
