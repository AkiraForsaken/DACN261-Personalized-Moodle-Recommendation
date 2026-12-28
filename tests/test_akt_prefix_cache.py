"""Tests for exact prefix-cached AKT scoring, model cache, probing, and atomic writes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import knowledge_engine.deep as deep_module
import knowledge_engine.phase as phase_module
import knowledge_tracing.export_states as export_module
import knowledge_tracing.inference as inference_module
import knowledge_tracing.kt_common  # noqa: F401 - installs turtle import guard for pyKT

EDNET_2005_KT = Path("courses/ednet/2005/kt")
EDNET_2005_DATA = Path("courses/ednet/2005/data")


def _make_tiny_akt(
    *,
    n_question: int = 8,
    n_pid: int = 24,
    d_model: int = 16,
    n_blocks: int = 2,
    num_attn_heads: int = 4,
    kq_same: int = 1,
    separate_qa: bool = False,
    emb_type: str = "qid",
    seed: int = 7,
    double: bool = False,
):
    torch = pytest.importorskip("torch")
    pykt_akt = pytest.importorskip("pykt.models.akt")
    AKT = pykt_akt.AKT

    torch.manual_seed(seed)
    model = AKT(
        n_question=n_question,
        n_pid=n_pid,
        d_model=d_model,
        n_blocks=n_blocks,
        dropout=0.2,
        d_ff=32,
        kq_same=kq_same,
        final_fc_dim=32,
        num_attn_heads=num_attn_heads,
        separate_qa=separate_qa,
        emb_type=emb_type,
    )
    if double:
        model = model.double()
    model.eval()
    return model


@pytest.mark.parametrize(
    "separate_qa,kq_same,n_pid",
    [
        (False, 1, 24),
        (True, 0, 24),
        (False, 1, 0),
    ],
)
@pytest.mark.parametrize("history_len", [0, 1, 15, 199, 320])
def test_prefix_cache_matches_naive_akt_exact_fp64(
    separate_qa, kq_same, n_pid, history_len
):
    torch = pytest.importorskip("torch")
    pykt_akt = pytest.importorskip("pykt.models.akt")

    pykt_akt.device = torch.device("cpu")
    model = _make_tiny_akt(
        n_question=8,
        n_pid=n_pid,
        separate_qa=separate_qa,
        kq_same=kq_same,
        double=True,
    )
    rng = np.random.default_rng(100 + history_len)
    hc = rng.integers(0, 8, size=history_len).tolist()
    hr = rng.integers(0, 2, size=history_len).tolist()
    hq = rng.integers(0, max(n_pid, 1), size=history_len).tolist()
    target_q = rng.integers(0, max(n_pid, 1), size=37).tolist()
    target_c = rng.integers(0, 8, size=37).tolist()

    naive = inference_module.score_akt_questions(
        model, "cpu", hc, hr, hq, target_q, target_c,
        maxlen=200, batch_size=8, use_prefix_cache=False,
    )
    cached = inference_module.score_akt_questions(
        model, "cpu", hc, hr, hq, target_q, target_c,
        maxlen=200, batch_size=8, use_prefix_cache=True,
    )
    assert np.allclose(cached, naive, atol=1e-7, rtol=0.0), (
        f"max_abs_diff={np.max(np.abs(cached - naive)):.3e}"
    )


@pytest.mark.parametrize("history_len", [0, 1, 15, 199, 320])
def test_prefix_cache_fp32_matches_naive_on_tiny_akt(history_len):
    torch = pytest.importorskip("torch")
    pykt_akt = pytest.importorskip("pykt.models.akt")

    pykt_akt.device = torch.device("cpu")
    model = _make_tiny_akt(n_question=8, n_pid=24, double=False)
    rng = np.random.default_rng(200 + history_len)
    hc = rng.integers(0, 8, size=history_len).tolist()
    hr = rng.integers(0, 2, size=history_len).tolist()
    hq = rng.integers(0, 24, size=history_len).tolist()
    target_q = rng.integers(0, 24, size=37).tolist()
    target_c = rng.integers(0, 8, size=37).tolist()

    naive = inference_module.score_akt_questions(
        model, "cpu", hc, hr, hq, target_q, target_c,
        maxlen=200, batch_size=8, use_prefix_cache=False,
    )
    cached = inference_module.score_akt_questions(
        model, "cpu", hc, hr, hq, target_q, target_c,
        maxlen=200, batch_size=8, use_prefix_cache=True,
    )
    assert np.allclose(cached, naive, atol=1e-5, rtol=0.0), (
        f"max_abs_diff={np.max(np.abs(cached - naive)):.3e}"
    )


def test_prefix_cache_falls_back_for_mocks_training_and_unsupported_emb_types():
    model = _make_tiny_akt(emb_type="qid")
    assert inference_module._is_prefix_cacheable_akt(model) is True

    model.train()
    assert inference_module._is_prefix_cacheable_akt(model) is False

    for emb_type in ("qid_pdiff", "qid_avgpool", "qid_linear", "other"):
        m = _make_tiny_akt(emb_type="qid")
        m.emb_type = emb_type
        assert inference_module._is_prefix_cacheable_akt(m) is False

    class MockModel:
        def __call__(self, concepts, responses, questions):
            import torch

            return torch.full((concepts.shape[0], concepts.shape[1]), 0.42), None

    assert inference_module._is_prefix_cacheable_akt(MockModel()) is False
    scores = inference_module.score_akt_questions(
        MockModel(), "cpu", [1], [0], [2], [3, 4], [1, 1], use_prefix_cache=True
    )
    np.testing.assert_allclose(scores, [0.42, 0.42])


def test_prefix_cache_restores_pykt_global_device():
    torch = pytest.importorskip("torch")
    pykt_akt = pytest.importorskip("pykt.models.akt")

    sentinel = torch.device("meta")
    pykt_akt.device = sentinel
    model = _make_tiny_akt()
    inference_module.score_akt_questions_cached(
        model, "cpu", [1, 2], [1, 0], [3, 4], [5, 6], [1, 2], maxlen=200
    )
    assert pykt_akt.device == sentinel


def test_prefix_cache_real_ednet2005_short_and_full_if_present():
    if not (EDNET_2005_KT / "artifacts" / "selected_model.json").is_file():
        pytest.skip("courses/ednet/2005 checkpoint not available")
    torch = pytest.importorskip("torch")
    pytest.importorskip("pykt.models.akt")

    rng = np.random.default_rng(12345)
    with knowledge_tracing.kt_common.use_course_kt_dir(EDNET_2005_KT):
        cfg = knowledge_tracing.kt_common.load_data_config("moodle_kt")
        num_q, num_c, maxlen = int(cfg["num_q"]), int(cfg["num_c"]), int(cfg["maxlen"])
        q_map = pd.read_csv(Path(cfg["mapping_dir"]) / "question_map.csv")
        q_to_c = dict(zip(q_map["questions"].astype(int), q_map["concepts"].astype(int)))
        target_q = rng.integers(0, num_q, size=100).tolist()
        target_c = [q_to_c[q] for q in target_q]

        model_cpu, dev_cpu, _, _ = inference_module.load_selected_model("cpu", "moodle_kt")
        model_fp64 = model_cpu.double()
        for length in (0, 1, 15, 199, 320):
            hc = rng.integers(0, num_c, size=length).tolist()
            hr = rng.integers(0, 2, size=length).tolist()
            hq = rng.integers(0, num_q, size=length).tolist()
            pn = inference_module.score_akt_questions(
                model_fp64, dev_cpu, hc, hr, hq, target_q, target_c,
                maxlen=maxlen, batch_size=32, use_prefix_cache=False,
            )
            pc = inference_module.score_akt_questions(
                model_fp64, dev_cpu, hc, hr, hq, target_q, target_c,
                maxlen=maxlen, batch_size=32, use_prefix_cache=True,
            )
            assert np.allclose(pc, pn, atol=1e-7, rtol=0.0)

        # Float32 empty/len=1 histories pass strict 1e-5 on CPU and CUDA.
        for length in (0, 1):
            pn = inference_module.score_akt_questions(
                model_cpu, dev_cpu, [0] * length, [1] * length, [0] * length,
                target_q, target_c, maxlen=maxlen, batch_size=32, use_prefix_cache=False,
            )
            pc = inference_module.score_akt_questions(
                model_cpu, dev_cpu, [0] * length, [1] * length, [0] * length,
                target_q, target_c, maxlen=maxlen, batch_size=32, use_prefix_cache=True,
            )
            assert np.allclose(pc, pn, atol=1e-5, rtol=0.0)

        if torch.cuda.is_available():
            model_gpu, dev_gpu, _, _ = inference_module.load_selected_model("cuda", "moodle_kt")
            for length in (0, 1):
                pn = inference_module.score_akt_questions(
                    model_gpu, dev_gpu, [0] * length, [1] * length, [0] * length,
                    target_q, target_c, maxlen=maxlen, batch_size=32, use_prefix_cache=False,
                )
                pc = inference_module.score_akt_questions(
                    model_gpu, dev_gpu, [0] * length, [1] * length, [0] * length,
                    target_q, target_c, maxlen=maxlen, batch_size=32, use_prefix_cache=True,
                )
                assert np.allclose(pc, pn, atol=1e-5, rtol=0.0)


def test_load_selected_model_cached_hit_invalidation_and_clear(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    inference_module.clear_model_cache()
    sel_path = tmp_path / "selected_model.json"
    ckpt_path = tmp_path / "model.ckpt"
    qmap_path = tmp_path / "question_map.csv"
    cmap_path = tmp_path / "concept_map.csv"

    sel_path.write_text(json.dumps({"model_name": "akt", "checkpoint": str(ckpt_path)}))
    ckpt_path.write_bytes(b"v1")
    qmap_path.write_text("item_id,questions\nQ1,0\n")
    cmap_path.write_text("kc_id,concepts\nK1,0\n")

    monkeypatch.setattr(inference_module, "selected_model_path", lambda _ds: sel_path)
    monkeypatch.setattr(
        inference_module, "load_data_config", lambda _ds: {"mapping_dir": str(tmp_path)}
    )
    monkeypatch.setattr(inference_module, "resolve_from_base", lambda p, _ds: Path(p))

    calls = []

    def fake_load(device=None, dataset_name="english_kt"):
        calls.append((device, dataset_name))
        return (object(), device or "cpu", {"model_name": "akt", "call": len(calls)}, f"sha{len(calls)}")

    monkeypatch.setattr(inference_module, "load_selected_model", fake_load)

    first = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    second = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    assert len(calls) == 1
    assert first[0] is second[0]
    assert first[3] == second[3] == "sha1"
    # Mutating returned selection dict must not corrupt cached metadata.
    first[2]["mutated"] = True
    third = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    assert "mutated" not in third[2]

    # Updating checkpoint invalidates cache entry.
    ckpt_path.write_bytes(b"v2-changed")
    fourth = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    assert len(calls) == 2
    assert fourth[3] == "sha2"

    # Updating mapping CSV invalidates cache entry.
    qmap_path.write_text("item_id,questions\nQ1,0\nQ2,1\n")
    fifth = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    assert len(calls) == 3
    assert fifth[3] == "sha3"

    # Clearing cache forces reload.
    inference_module.clear_model_cache()
    sixth = inference_module.load_selected_model_cached("cpu", "moodle_kt")
    assert len(calls) == 4
    assert sixth[3] == "sha4"
    inference_module.clear_model_cache()


def test_probe_questions_per_kc_subsets_and_records_metadata(tmp_path, monkeypatch):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    pd.DataFrame(
        {
            "item_id": ["Q0", "Q1", "Q2", "Q3", "Q4"],
            "questions": [0, 1, 2, 3, 4],
            "kc_id": ["KC1", "KC1", "KC1", "KC1", "KC2"],
            "concepts": [0, 0, 0, 0, 1],
            "kc_dimension": ["grammar", "grammar", "grammar", "grammar", "reading"],
        }
    ).to_csv(processed_dir / "question_map.csv", index=False)
    pd.DataFrame(
        {
            "kc_id": ["KC1", "KC2"],
            "concepts": [0, 1],
            "kc_dimension": ["grammar", "reading"],
        }
    ).to_csv(processed_dir / "concept_map.csv", index=False)
    pd.DataFrame({"learner_id": ["L1"], "split": ["test"]}).to_csv(
        processed_dir / "split_assignments.csv", index=False
    )
    input_path = tmp_path / "events.csv"
    pd.DataFrame(
        [
            {
                "learner_id": "L1",
                "event_index": 1,
                "item_id": "Q0",
                "kc_id": "KC1",
                "kc_dimension": "grammar",
                "event_type": "answer",
                "timestamp": 100,
                "correct": 1,
            }
        ]
    ).to_csv(input_path, index=False)

    monkeypatch.setattr(export_module, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(
        export_module,
        "load_data_config",
        lambda _ds="english_kt": {"num_q": 5, "num_c": 2, "maxlen": 200},
    )
    monkeypatch.setattr(
        export_module,
        "load_selected_model",
        lambda *_: (
            object(),
            "cpu",
            {"model_name": "akt", "model_version": "v1", "checkpoint_id": "c1"},
            "abc",
        ),
    )
    seen_targets = []

    def fake_score(**kwargs):
        seen_targets.append(kwargs["target_questions"])
        return np.linspace(0.2, 0.8, len(kwargs["target_questions"]))

    monkeypatch.setattr(export_module, "score_akt_questions", fake_score)

    states = export_module.export_states(
        input_path=input_path,
        output_dir=tmp_path / "out",
        max_questions_per_kc=10,
        show_progress=False,
        probe_questions_per_kc=2,
    )
    # KC1 has 4 questions -> evenly spaced [0, 3]; KC2 has 1 -> [4].
    assert seen_targets == [[0, 3, 4]]
    assert states["aggregation_method"].eq("stratified_2_questions_per_kc").all()
    by_kc = states.set_index("kc_id")
    assert by_kc.loc["KC1", "prediction_question_count"] == 2
    assert by_kc.loc["KC2", "prediction_question_count"] == 1
    manifest = json.loads((tmp_path / "out" / "inference_manifest.json").read_text())
    assert manifest["aggregation_method"] == "stratified_2_questions_per_kc"
    assert manifest["n_questions_scored_per_learner"] == 3

    with pytest.raises(ValueError, match="positive"):
        export_module.export_states(
            input_path=input_path,
            output_dir=tmp_path / "bad",
            show_progress=False,
            probe_questions_per_kc=0,
        )
    with pytest.raises(ValueError, match="positive"):
        export_module.export_states(
            input_path=input_path,
            output_dir=tmp_path / "bad_bool",
            show_progress=False,
            probe_questions_per_kc=True,
        )


def test_deep_env_var_probe_resolution(monkeypatch):
    monkeypatch.delenv(deep_module.PROBE_ENV_VAR, raising=False)
    assert deep_module._resolve_probe_questions_per_kc(None) is None
    assert deep_module._resolve_probe_questions_per_kc(5) == 5

    monkeypatch.setenv(deep_module.PROBE_ENV_VAR, "7")
    assert deep_module._resolve_probe_questions_per_kc(None) == 7
    assert deep_module._resolve_probe_questions_per_kc(3) == 3

    monkeypatch.setenv(deep_module.PROBE_ENV_VAR, "0")
    with pytest.raises(ValueError, match="positive"):
        deep_module._resolve_probe_questions_per_kc(None)

    monkeypatch.setenv(deep_module.PROBE_ENV_VAR, "abc")
    with pytest.raises(ValueError, match="positive integer"):
        deep_module._resolve_probe_questions_per_kc(None)
    with pytest.raises(ValueError, match="positive"):
        deep_module._resolve_probe_questions_per_kc(True)


def test_phase_write_json_atomic_replaces_without_truncation(tmp_path, monkeypatch):
    target = tmp_path / "active_model.json"
    phase_module._write_json_atomic(target, {"phase": 2, "estimator": "bkt_fitted"})
    assert json.loads(target.read_text()) == {"estimator": "bkt_fitted", "phase": 2}
    assert list(tmp_path.glob("*.tmp")) == []

    # Verify os.replace is used (atomic rename in same directory).
    replace_calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        assert Path(src).parent == Path(dst).parent
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    phase_module._write_json_atomic(target, {"phase": 3, "estimator": "akt"})
    assert len(replace_calls) == 1
    assert json.loads(target.read_text()) == {"estimator": "akt", "phase": 3}

    # Unserializable payload must leave the previous file intact and remove temp file.
    with pytest.raises(TypeError):
        phase_module._write_json_atomic(target, {"bad": object()})
    assert json.loads(target.read_text()) == {"estimator": "akt", "phase": 3}
    assert list(tmp_path.glob("*.tmp")) == []
