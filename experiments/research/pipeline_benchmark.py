#!/usr/bin/env python3
"""E5: End-to-end BEFORE vs AFTER performance benchmark.

Re-runs the exact benchmark matrix from the baseline audit (``#5``) on the
optimized codebase, with pinned ``generated_at`` / ``as_of`` =
``2026-12-27T00:00:00+00:00``. All temp outputs live under ``/tmp/afk_exp_e5/``
and are removed on exit.

Each benchmark row runs in an isolated subprocess (where appropriate) so peak
RSS reflects only that workload and is directly comparable to the baseline.

Outputs (under ``experiments/results/afk_2026_12_27/``):
  - ``e5_before_after.csv``
  - ``e5_before_after.json``
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "experiments" / "results" / "afk_2026_12_27"
TMP_ROOT = Path("/tmp/afk_exp_e5")
TRITON_CACHE = Path("/tmp/afk_exp_triton")
PINNED_TS = "2026-12-27T00:00:00+00:00"
PYTHON_KT = str(ROOT / ".venv-kt" / "bin" / "python")
REF_DIR = Path("/tmp/afk_baseline_refs")

# Exact BEFORE baseline measurements from board #5 (auditor).
BEFORE = {
    "course13_1_warm": {
        "label": "Course 13 · 1 learner warm (619)",
        "estimate_s": 0.0272,
        "learner_model_s": 0.1739,
        "recommender_s": 0.0513,
        "bundle_s": 0.0550,
        "total_s": 0.3074,
        "peak_rss_mb": 83.95,
    },
    "course13_1_cold": {
        "label": "Course 13 · 1 learner cold (moodle_sync stages)",
        "estimate_s": None,
        "learner_model_s": None,
        "recommender_s": None,
        "bundle_s": None,
        "total_s": 0.6811,
        "peak_rss_mb": None,
    },
    "course13_300": {
        "label": "Course 13 · 300 learners (BKT)",
        "estimate_s": 0.5862,
        "learner_model_s": 5.1046,
        "recommender_s": 2.1368,
        "bundle_s": 0.9644,
        "total_s": 8.7920,
        "peak_rss_mb": 225.64,
    },
    "ednet2001_1000": {
        "label": "EdNet-2001 · 1,000 learners (BKT)",
        "estimate_s": 9.2558,
        "learner_model_s": 31.8850,
        "recommender_s": 8.1632,
        "bundle_s": None,
        "total_s": 49.3040,
        "peak_rss_mb": 877.88,
    },
    "ednet2005_akt_3": {
        "label": "EdNet-2005 · 3 learners (AKT CUDA)",
        "estimate_s": None,
        "learner_model_s": None,
        "recommender_s": None,
        "bundle_s": None,
        "model_load_s": 2.9984,
        "score_and_export_s": 25.8338,
        "total_s": 28.9964,
        "peak_rss_mb": 1089.72,
    },
}


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(TRITON_CACHE)
    return env


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_course_data_no_offline(src: Path, dst: Path) -> Path:
    """Copy data/ dir into temp and remove offline_only so build_bundle can time."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    manifest_path = dst / "collection_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.pop("offline_only", None)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dst


def _subset_learner_data(src_data: Path, dst_data: Path, learner_id: str) -> Path:
    if dst_data.exists():
        shutil.rmtree(dst_data)
    dst_data.mkdir(parents=True, exist_ok=True)
    for item in src_data.iterdir():
        if not item.is_file():
            continue
        if item.suffix == ".csv":
            df = pd.read_csv(item, dtype={"learner_id": str})
            if "learner_id" in df.columns:
                df = df[df["learner_id"].eq(learner_id)]
            df.to_csv(dst_data / item.name, index=False)
        elif item.name == "collection_manifest.json":
            manifest = json.loads(item.read_text(encoding="utf-8"))
            manifest.pop("offline_only", None)
            (dst_data / item.name).write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
        else:
            shutil.copy2(item, dst_data / item.name)
    return dst_data


def _run_worker_script(code: str) -> dict:
    TRITON_CACHE.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [PYTHON_KT, "-c", code],
        cwd=str(ROOT),
        env=_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def bench_course13_1_warm(data_1: Path, run_dir: Path) -> dict:
    code = f"""
import json, resource, time
from pathlib import Path
from knowledge_engine.estimate import estimate
from learner_model.builder import build_complete_learner_model
from recommender.generate import generate
from moodle_sync.bundle import build_bundle, KIND_LEARNER_UPDATE

data = Path({str(data_1)!r})
out = Path({str(run_dir)!r})
active = Path({str(ROOT / 'courses/frozen/13/knowledge/active_model.json')!r})
kt = Path({str(ROOT / 'courses/frozen/13/kt')!r})
ts = {PINNED_TS!r}

t0 = time.perf_counter()
estimate(data, out / 'ks', active_model_file=active, kt_dir=kt, inference_timestamp=ts)
t1 = time.perf_counter()
build_complete_learner_model(data_dir=data, output_dir=out / 'lm', knowledge_state_file=out / 'ks' / 'learner_kc_state.csv', generated_at=ts)
t2 = time.perf_counter()
generate(out / 'lm', data, out / 'rec', generated_at=ts)
t3 = time.perf_counter()
build_bundle(out / 'lm', out / 'rec', data, out / 'bundle', KIND_LEARNER_UPDATE)
t4 = time.perf_counter()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({{
    'estimate_s': round(t1 - t0, 4),
    'learner_model_s': round(t2 - t1, 4),
    'recommender_s': round(t3 - t2, 4),
    'bundle_s': round(t4 - t3, 4),
    'total_s': round(t4 - t0, 4),
    'peak_rss_mb': round(rss, 2),
}}))
"""
    # Run once as warmup (OS page cache + pyc), then measure in fresh subprocess.
    _run_worker_script(code)
    shutil.rmtree(run_dir, ignore_errors=True)
    return _run_worker_script(code)


def bench_course13_1_cold(data_1: Path, run_dir: Path) -> dict:
    # Build a minimal temp run directory for `python -m moodle_sync stages`.
    # Wait: moodle_sync stages reads CourseWorkspace.of(13, "frozen").
    # To avoid writing to courses/, pass a temp run_dir outside courses/ with data/ symlinked or copied.
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(data_1, run_dir / "data")
    # Note: courses/frozen/13 is NOT modified; only --run-dir under /tmp is written.
    cmd = [
        PYTHON_KT, "-m", "moodle_sync", "stages",
        "--site", "frozen", "--course", "13",
        "--run-dir", str(run_dir),
        "--kind", "learner_update",
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), env=_env(), capture_output=True, text=True, check=True)
    elapsed = time.perf_counter() - t0
    return {"total_s": round(elapsed, 4), "peak_rss_mb": None}


def bench_course13_1_warm_worker(data_1: Path, base_dir: Path, n_reps: int = 5) -> dict:
    from course_workspace import CourseWorkspace
    from moodle_sync.bundle import KIND_LEARNER_UPDATE
    from moodle_sync.stage_worker import WarmStageClient

    ws = CourseWorkspace.of(13, "frozen")
    client = WarmStageClient(python=PYTHON_KT)
    try:
        # 1 warmup call (includes subprocess start + imports)
        warm_dir = base_dir / "warmup"
        if warm_dir.exists():
            shutil.rmtree(warm_dir)
        shutil.copytree(data_1, warm_dir / "data")
        t_boot0 = time.perf_counter()
        client.run(ws, warm_dir, KIND_LEARNER_UPDATE, generated_at=PINNED_TS)
        warmup_s = time.perf_counter() - t_boot0

        rep_times = []
        for i in range(n_reps):
            rep_dir = base_dir / f"rep_{i}"
            if rep_dir.exists():
                shutil.rmtree(rep_dir)
            shutil.copytree(data_1, rep_dir / "data")
            t0 = time.perf_counter()
            client.run(ws, rep_dir, KIND_LEARNER_UPDATE, generated_at=PINNED_TS)
            rep_times.append(round(time.perf_counter() - t0, 4))

        avg_s = sum(rep_times) / len(rep_times)
        return {
            "warmup_s": round(warmup_s, 4),
            "rep_times_s": rep_times,
            "total_s": round(avg_s, 4),
            "min_s": min(rep_times),
            "max_s": max(rep_times),
            "peak_rss_mb": None,
        }
    finally:
        client.close()


def bench_course13_300(data_300: Path, run_dir: Path) -> dict:
    code = f"""
import json, resource, time
from pathlib import Path
from knowledge_engine.estimate import estimate
from learner_model.builder import build_complete_learner_model
from recommender.generate import generate
from moodle_sync.bundle import build_bundle, KIND_SNAPSHOT

data = Path({str(data_300)!r})
out = Path({str(run_dir)!r})
active = Path({str(ROOT / 'courses/frozen/13/knowledge/active_model.json')!r})
kt = Path({str(ROOT / 'courses/frozen/13/kt')!r})
ts = {PINNED_TS!r}

t0 = time.perf_counter()
estimate(data, out / 'ks', active_model_file=active, kt_dir=kt, inference_timestamp=ts)
t1 = time.perf_counter()
build_complete_learner_model(data_dir=data, output_dir=out / 'lm', knowledge_state_file=out / 'ks' / 'learner_kc_state.csv', generated_at=ts)
t2 = time.perf_counter()
generate(out / 'lm', data, out / 'rec', generated_at=ts)
t3 = time.perf_counter()
build_bundle(out / 'lm', out / 'rec', data, out / 'bundle', KIND_SNAPSHOT)
t4 = time.perf_counter()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({{
    'estimate_s': round(t1 - t0, 4),
    'learner_model_s': round(t2 - t1, 4),
    'recommender_s': round(t3 - t2, 4),
    'bundle_s': round(t4 - t3, 4),
    'total_s': round(t4 - t0, 4),
    'peak_rss_mb': round(rss, 2),
}}))
"""
    result = _run_worker_script(code)
    # Parity check against /tmp/afk_baseline_refs/course13_300 if available
    ref = REF_DIR / "course13_300"
    if ref.is_dir():
        mismatches = []
        for csv_file in sorted(ref.glob("*.csv")):
            cand = run_dir / "rec" / csv_file.name if csv_file.name == "recommendations.csv" else run_dir / "lm" / csv_file.name
            if not cand.is_file():
                mismatches.append(f"missing:{csv_file.name}")
            elif _sha256(cand) != _sha256(csv_file):
                mismatches.append(f"diff:{csv_file.name}")
        result["parity_ok"] = len(mismatches) == 0
        result["parity_mismatches"] = mismatches
    return result


def bench_ednet2001_1000(run_dir: Path) -> dict:
    code = f"""
import json, resource, time
from pathlib import Path
from knowledge_engine.estimate import estimate
from learner_model.builder import build_complete_learner_model
from recommender.generate import generate

data = Path({str(ROOT / 'courses/ednet/2001/data')!r})
out = Path({str(run_dir)!r})
active = Path({str(ROOT / 'courses/ednet/2001/knowledge/active_model.json')!r})
kt = Path({str(ROOT / 'courses/ednet/2001/kt')!r})
ts = {PINNED_TS!r}

t0 = time.perf_counter()
estimate(data, out / 'ks', active_model_file=active, kt_dir=kt, inference_timestamp=ts)
t1 = time.perf_counter()
build_complete_learner_model(data_dir=data, output_dir=out / 'lm', knowledge_state_file=out / 'ks' / 'learner_kc_state.csv', generated_at=ts)
t2 = time.perf_counter()
generate(out / 'lm', data, out / 'rec', generated_at=ts)
t3 = time.perf_counter()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({{
    'estimate_s': round(t1 - t0, 4),
    'learner_model_s': round(t2 - t1, 4),
    'recommender_s': round(t3 - t2, 4),
    'bundle_s': None,
    'total_s': round(t3 - t0, 4),
    'peak_rss_mb': round(rss, 2),
}}))
"""
    result = _run_worker_script(code)
    ref = REF_DIR / "ednet2001_1000"
    if ref.is_dir():
        mismatches = []
        for csv_file in sorted(ref.glob("*.csv")):
            cand = run_dir / "rec" / csv_file.name if csv_file.name == "recommendations.csv" else run_dir / "lm" / csv_file.name
            if not cand.is_file():
                mismatches.append(f"missing:{csv_file.name}")
            elif _sha256(cand) != _sha256(csv_file):
                mismatches.append(f"diff:{csv_file.name}")
        result["parity_ok"] = len(mismatches) == 0
        result["parity_mismatches"] = mismatches
    return result


def bench_ednet2005_akt_3(out_dir: Path) -> dict:
    # Exact match to baseline meta: u10026, u10032, u10045; as_of=2026-12-27T00:00:00+00:00;
    # max_questions_per_kc=10; batch_size=128; device="cuda".
    code = f"""
import hashlib, json, resource, time
from pathlib import Path
import pandas as pd
import knowledge_tracing.export_states as es
import knowledge_tracing.inference as inf
from knowledge_tracing.kt_common import use_course_kt_dir

kt_dir = Path({str(ROOT / 'courses/ednet/2005/kt')!r})
ans = Path({str(ROOT / 'courses/ednet/2005/data/question_answer_events.csv')!r})
roster = Path({str(ROOT / 'courses/ednet/2005/data/learner_roster.csv')!r})
out_cold = Path({str(out_dir / 'cold')!r})
out_warm = Path({str(out_dir / 'warm')!r})
learners = ['u10026', 'u10032', 'u10045']
ts = {PINNED_TS!r}

# Time model load separately (cold)
with use_course_kt_dir(kt_dir):
    inf.clear_model_cache()
    t_l0 = time.perf_counter()
    inf.load_selected_model_cached('cuda', 'moodle_kt')
    cold_load_s = time.perf_counter() - t_l0

    # Time warm cache hit load
    t_w0 = time.perf_counter()
    inf.load_selected_model_cached('cuda', 'moodle_kt')
    warm_load_s = time.perf_counter() - t_w0

    # Run full export_states with warm in-process model (measures score+export alone)
    t_s0 = time.perf_counter()
    df_cold_export = es.export_states(
        input_path=ans,
        output_dir=out_cold,
        max_questions_per_kc=10,
        batch_size=128,
        device='cuda',
        as_of=ts,
        show_progress=False,
        dataset_name='moodle_kt',
        learner_roster_path=roster,
        learner_ids=learners,
        use_model_cache=True,
    )
    score_export_s = time.perf_counter() - t_s0

    # Now measure end-to-end call from completely cleared cache
    inf.clear_model_cache()
    t_e0 = time.perf_counter()
    df_e2e = es.export_states(
        input_path=ans,
        output_dir=out_warm,
        max_questions_per_kc=10,
        batch_size=128,
        device='cuda',
        as_of=ts,
        show_progress=False,
        dataset_name='moodle_kt',
        learner_roster_path=roster,
        learner_ids=learners,
        use_model_cache=True,
    )
    cold_e2e_s = time.perf_counter() - t_e0

# Also compute max abs diff vs baseline ref if present
csv_files = list(out_cold.glob('*.csv'))
ref_csv = Path({str(REF_DIR / 'ednet2005_akt_3learners.csv')!r})
max_diff = None
sha = None
if csv_files:
    cand = sorted(csv_files)[0]
    sha = hashlib.sha256(cand.read_bytes()).hexdigest()
    if ref_csv.is_file():
        a = pd.read_csv(ref_csv).sort_values(['learner_id', 'kc_id']).reset_index(drop=True)
        b = pd.read_csv(cand).sort_values(['learner_id', 'kc_id']).reset_index(drop=True)
        max_diff = float((a['predicted_correctness'] - b['predicted_correctness']).abs().max())

rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({{
    'model_load_s': round(cold_load_s, 4),
    'warm_cache_load_s': round(warm_load_s, 6),
    'score_and_export_s': round(score_export_s, 4),
    'total_s': round(cold_load_s + score_export_s, 4),
    'cold_e2e_s': round(cold_e2e_s, 4),
    'rows': int(len(df_cold_export)),
    'max_abs_diff_vs_ref': max_diff,
    'candidate_sha256': sha,
    'peak_rss_mb': round(rss, 2),
}}))
"""
    return _run_worker_script(code)


def _ratio(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or after <= 0:
        return None
    return round(before / after, 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        print("Preparing temp Course 13 copies in /tmp/afk_exp_e5/ ...")
        data_300 = _copy_course_data_no_offline(
            ROOT / "courses/frozen/13/data", TMP_ROOT / "data_c13_300"
        )
        data_1 = _subset_learner_data(data_300, TMP_ROOT / "data_c13_1", "619")

        results = {}

        print("1/6 Course 13 · 1 learner warm (619)...")
        results["course13_1_warm"] = bench_course13_1_warm(data_1, TMP_ROOT / "run_c13_1_warm")
        print("   ", results["course13_1_warm"])

        print("2/6 Course 13 · 1 learner cold (moodle_sync stages)...")
        results["course13_1_cold"] = bench_course13_1_cold(data_1, TMP_ROOT / "run_c13_1_cold")
        print("   ", results["course13_1_cold"])

        print("3/6 Course 13 · 1 learner persistent WarmStageClient (1 warmup + 5 reps)...")
        results["course13_1_warm_worker"] = bench_course13_1_warm_worker(
            data_1, TMP_ROOT / "run_c13_1_worker", n_reps=5
        )
        print("   ", results["course13_1_warm_worker"])

        print("4/6 Course 13 · 300 learners (BKT)...")
        results["course13_300"] = bench_course13_300(data_300, TMP_ROOT / "run_c13_300")
        print("   ", results["course13_300"])

        print("5/6 EdNet-2001 · 1,000 learners (BKT)...")
        results["ednet2001_1000"] = bench_ednet2001_1000(TMP_ROOT / "run_e2001_1000")
        print("   ", results["ednet2001_1000"])

        print("6/6 EdNet-2005 · 3 learners (AKT CUDA)...")
        results["ednet2005_akt_3"] = bench_ednet2005_akt_3(TMP_ROOT / "run_e2005_akt")
        print("   ", results["ednet2005_akt_3"])

        # Build side-by-side table
        table_rows = []
        for key in ("course13_1_warm", "course13_1_cold", "course13_300", "ednet2001_1000", "ednet2005_akt_3"):
            b = BEFORE[key]
            a = results[key]
            table_rows.append(
                {
                    "benchmark": b["label"],
                    "key": key,
                    "before_estimate_s": b.get("estimate_s"),
                    "after_estimate_s": a.get("estimate_s"),
                    "before_learner_model_s": b.get("learner_model_s"),
                    "after_learner_model_s": a.get("learner_model_s"),
                    "before_recommender_s": b.get("recommender_s"),
                    "after_recommender_s": a.get("recommender_s"),
                    "before_bundle_s": b.get("bundle_s"),
                    "after_bundle_s": a.get("bundle_s"),
                    "before_model_load_s": b.get("model_load_s"),
                    "after_model_load_s": a.get("model_load_s"),
                    "after_warm_cache_load_s": a.get("warm_cache_load_s"),
                    "before_score_export_s": b.get("score_and_export_s"),
                    "after_score_export_s": a.get("score_and_export_s"),
                    "before_total_s": b["total_s"],
                    "after_total_s": a["total_s"],
                    "speedup_x": _ratio(b["total_s"], a["total_s"]),
                    "before_peak_rss_mb": b.get("peak_rss_mb"),
                    "after_peak_rss_mb": a.get("peak_rss_mb"),
                    "parity_ok": a.get("parity_ok"),
                    "max_abs_diff_vs_ref": a.get("max_abs_diff_vs_ref"),
                }
            )
        # Add persistent WarmStageClient row compared against cold subprocess baseline
        ww = results["course13_1_warm_worker"]
        table_rows.append(
            {
                "benchmark": "Course 13 · 1 learner persistent WarmStageClient (avg of 5 warm vs cold baseline)",
                "key": "course13_1_warm_worker",
                "before_total_s": BEFORE["course13_1_cold"]["total_s"],
                "after_total_s": ww["total_s"],
                "speedup_x": _ratio(BEFORE["course13_1_cold"]["total_s"], ww["total_s"]),
            }
        )

        df_out = pd.DataFrame(table_rows)
        csv_out = OUT_DIR / "e5_before_after.csv"
        json_out = OUT_DIR / "e5_before_after.json"
        df_out.to_csv(csv_out, index=False)

        payload = {
            "experiment": "E5_before_after_benchmark",
            "pinned_timestamp": PINNED_TS,
            "before_source": "auditor baseline board message #5",
            "before": BEFORE,
            "after": results,
            "comparison_table": table_rows,
        }
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        print("\n=== E5 BEFORE vs AFTER ===")
        print(df_out[["benchmark", "before_total_s", "after_total_s", "speedup_x", "before_peak_rss_mb", "after_peak_rss_mb"]].to_string(index=False))
        print(f"\nSaved {csv_out} and {json_out}")
    finally:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)


if __name__ == "__main__":
    main()
