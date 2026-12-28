#!/usr/bin/env python3
"""Load the selected pyKT checkpoint and score AKT target questions."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

if __package__:
    from .kt_common import (
        DATASET_NAME,
        EMB_TYPE,
        load_data_config,
        resolve_from_base,
        selected_model_path,
    )
else:
    from kt_common import (
        DATASET_NAME,
        EMB_TYPE,
        load_data_config,
        resolve_from_base,
        selected_model_path,
    )

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple, tuple] = {}


def clear_model_cache() -> None:
    """Drop all in-process cached AKT checkpoints."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def _file_signature(path: Path) -> tuple[str, int, int]:
    """Fast cache-key signature for a file (resolved path, mtime_ns, size)."""
    resolved = path.resolve()
    stat = resolved.stat()
    return (str(resolved), stat.st_mtime_ns, stat.st_size)


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_selected_model_cached(
    device: str | None = None, dataset_name: str = DATASET_NAME
):
    """Load the selected checkpoint, reusing an in-process copy when unchanged.

    Keyed by dataset name, target device, and file metadata (resolved path,
    mtime_ns, size) for ``selected_model.json``, the checkpoint, and both
    mapping CSVs so replaced files automatically invalidate the cache.
    """
    import torch

    selection_path = selected_model_path(dataset_name)
    if not selection_path.exists():
        raise FileNotFoundError(f"Selected model config not found: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("model_name") != "akt":
        raise ValueError("This inference implementation currently supports AKT only")

    data_config = load_data_config(dataset_name)
    mapping_dir = Path(
        data_config.get("mapping_dir", resolve_from_base("data/processed", dataset_name))
    )
    question_map_path = mapping_dir / "question_map.csv"
    concept_map_path = mapping_dir / "concept_map.csv"
    if not question_map_path.is_file():
        raise FileNotFoundError(f"Training question_map not found: {question_map_path}")
    if not concept_map_path.is_file():
        raise FileNotFoundError(f"Training concept_map not found: {concept_map_path}")

    checkpoint = resolve_from_base(selection["checkpoint"], dataset_name)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Selected checkpoint not found: {checkpoint}")

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (
        dataset_name,
        target_device,
        _file_signature(selection_path),
        _file_signature(checkpoint),
        _file_signature(question_map_path),
        _file_signature(concept_map_path),
    )
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            model, cached_device, cached_selection, digest = cached
            import pykt.models.akt as pykt_akt

            pykt_akt.device = torch.device(cached_device)
            return model, cached_device, dict(cached_selection), digest

    loaded = load_selected_model(device=target_device, dataset_name=dataset_name)
    model, loaded_device, loaded_selection, digest = loaded
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[cache_key] = (
            model,
            loaded_device,
            dict(loaded_selection),
            digest,
        )
    return model, loaded_device, dict(loaded_selection), digest


def load_selected_model(device: str | None = None, dataset_name: str = DATASET_NAME):
    """Load model, checkpoint, and selection metadata without training."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise RuntimeError(
                "Inference requires PyTorch. Install it in the active Python environment."
            ) from exc
        raise

    try:
        from pykt.models import init_model
    except ModuleNotFoundError as exc:
        if exc.name in {"pykt", "pykt.models"}:
            raise RuntimeError(
                "Inference requires pykt-toolkit==0.0.38. Install it in the active "
                "Python environment."
            ) from exc
        raise

    selection_path = selected_model_path(dataset_name)
    if not selection_path.exists():
        raise FileNotFoundError(f"Selected model config not found: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("model_name") != "akt":
        raise ValueError("This inference implementation currently supports AKT only")
    try:
        runtime_pykt_version = version("pykt-toolkit")
    except PackageNotFoundError as exc:
        raise RuntimeError("The installed pyKT package has no version metadata") from exc
    expected_pykt_version = selection.get("pykt_toolkit_version")
    if expected_pykt_version and runtime_pykt_version != expected_pykt_version:
        raise RuntimeError(
            f"Selected checkpoint requires pykt-toolkit=={expected_pykt_version}; "
            f"found {runtime_pykt_version}"
        )

    data_config = load_data_config(dataset_name)
    mapping_dir = Path(
        data_config.get("mapping_dir", resolve_from_base("data/processed", dataset_name))
    )
    mapping_paths = {
        "question_map": mapping_dir / "question_map.csv",
        "concept_map": mapping_dir / "concept_map.csv",
    }
    expected_mapping_hashes = selection.get("mapping_sha256", {})
    for mapping_name, mapping_path in mapping_paths.items():
        if not mapping_path.is_file():
            raise FileNotFoundError(f"Training {mapping_name} not found: {mapping_path}")
        expected_hash = expected_mapping_hashes.get(mapping_name)
        if not expected_hash or sha256_file(mapping_path) != expected_hash:
            raise ValueError(
                f"{mapping_name} differs from the mapping used to select this "
                "checkpoint; retrain or restore the matching Milestone 1 maps."
            )

    checkpoint = resolve_from_base(selection["checkpoint"], dataset_name)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Selected checkpoint not found: {checkpoint}")
    model = init_model("akt", selection["model_config"], data_config, EMB_TYPE)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state = torch.load(checkpoint, map_location=target_device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=target_device)
    model.load_state_dict(state)
    model.to(target_device)
    model.eval()
    # pyKT's AKT builds its attention masks on a module-level ``device`` chosen
    # at import time (CUDA when present); keep it on the model's device, or a
    # CPU run on a GPU machine fails at the first forward pass.
    import pykt.models.akt as pykt_akt

    pykt_akt.device = torch.device(target_device)

    digest = sha256_file(checkpoint)
    selection = dict(selection)
    selection["runtime_versions"] = {
        "pykt_toolkit_version": runtime_pykt_version,
        "torch_version": torch.__version__,
    }
    return model, target_device, selection, digest


def _is_prefix_cacheable_akt(model) -> bool:
    """Return True when ``model`` is an eval-mode pyKT AKT with standard qid attention."""
    if getattr(model, "model_name", None) != "akt":
        return False
    if getattr(model, "training", True):
        return False
    emb_type = getattr(model, "emb_type", "")
    if (
        not isinstance(emb_type, str)
        or not emb_type.startswith("qid")
        or emb_type.endswith(("avgpool", "linear"))
        or "pdiff" in emb_type
    ):
        return False
    arch = getattr(model, "model", None)
    if arch is None:
        return False
    if not all(hasattr(model, attr) for attr in ("base_emb", "out", "n_pid")):
        return False
    if not all(hasattr(arch, attr) for attr in ("blocks_1", "blocks_2")):
        return False
    if getattr(model, "n_pid", 0) > 0:
        if not all(
            hasattr(model, attr)
            for attr in ("q_embed_diff", "difficult_param", "qa_embed_diff", "separate_qa")
        ):
            return False
    if len(arch.blocks_2) % 2 != 0:
        return False
    for block in arch.blocks_2:
        attn = getattr(block, "masked_attn_head", None)
        if attn is None or not all(
            hasattr(attn, attr)
            for attr in (
                "k_linear",
                "v_linear",
                "out_proj",
                "gammas",
                "h",
                "d_k",
                "d_model",
                "kq_same",
            )
        ):
            return False
        if not attn.kq_same and not hasattr(attn, "q_linear"):
            return False
    return True


def _validate_akt_probabilities(result: np.ndarray) -> np.ndarray:
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("AKT returned invalid correctness probabilities")
    return result


def score_akt_questions_cached(
    model,
    device: str,
    concepts: list[int],
    responses: list[int],
    history_questions: list[int],
    target_questions: list[int],
    target_concepts: list[int],
    maxlen: int = 200,
    batch_size: int = 128,
) -> np.ndarray:
    """Exact prefix-cached candidate scoring for pyKT's standard ``qid`` AKT.

    Because pyKT AKT's ``blocks_1`` uses causal attention (``mask=1``) and
    ``blocks_2`` alternates causal self-attention (``mask=1``) with strictly
    past cross-attention to ``y`` (``mask=0``), prefix hidden states and their
    K/V projections at positions ``0..L-1`` are identical for every candidate
    item at position ``L``, and ``qa_embed`` at position ``L`` is never read.
    Encoding the prefix once with batch size 1 and scoring all candidates in
    large vectorized batches yields mathematically identical predictions.
    """
    import torch
    import torch.nn.functional as F
    import pykt.models.akt as pykt_akt

    if not (len(concepts) == len(responses) == len(history_questions)):
        raise ValueError("History concept, response, and question sequences must align")
    if len(target_questions) != len(target_concepts):
        raise ValueError("Target question and concept sequences must align")
    if not target_questions:
        return np.asarray([], dtype=float)
    if maxlen < 1 or batch_size < 1:
        raise ValueError("maxlen and batch_size must be positive")

    history_limit = maxlen - 1
    concepts = concepts[-history_limit:] if history_limit else []
    responses = responses[-history_limit:] if history_limit else []
    history_questions = history_questions[-history_limit:] if history_limit else []
    prefix_len = len(concepts)
    torch_device = torch.device(device)
    arch = model.model
    cand_batch_size = max(batch_size, 1024)

    previous_akt_device = pykt_akt.device
    pykt_akt.device = torch_device
    try:
        with torch.inference_mode():
            kv_cache = []
            if prefix_len > 0:
                c_hist = torch.tensor([concepts], dtype=torch.long, device=torch_device)
                r_hist = torch.tensor([responses], dtype=torch.long, device=torch_device)
                q_hist = torch.tensor(
                    [history_questions], dtype=torch.long, device=torch_device
                )
                q_emb_p, qa_emb_p = model.base_emb(c_hist, r_hist)
                if model.n_pid > 0:
                    q_diff_p = model.q_embed_diff(c_hist)
                    pid_p = model.difficult_param(q_hist)
                    q_emb_p = q_emb_p + pid_p * q_diff_p
                    qa_diff_p = model.qa_embed_diff(r_hist)
                    if model.separate_qa:
                        qa_emb_p = qa_emb_p + pid_p * qa_diff_p
                    else:
                        qa_emb_p = qa_emb_p + pid_p * (qa_diff_p + q_diff_p)

                y_p = qa_emb_p
                for block in arch.blocks_1:
                    y_p = block(mask=1, query=y_p, key=y_p, values=y_p, pdiff=None)

                x_p = q_emb_p
                flag_first = True
                for block in arch.blocks_2:
                    attn = block.masked_attn_head
                    h, d_k = attn.h, attn.d_k
                    gamma = -F.softplus(attn.gammas).unsqueeze(0)
                    if flag_first:
                        k_p = (
                            attn.k_linear(x_p)
                            .view(1, prefix_len, h, d_k)
                            .transpose(1, 2)
                        )
                        v_p = (
                            attn.v_linear(x_p)
                            .view(1, prefix_len, h, d_k)
                            .transpose(1, 2)
                        )
                        kv_cache.append((True, block, k_p.transpose(-2, -1), v_p, gamma))
                        x_p = block(
                            mask=1,
                            query=x_p,
                            key=x_p,
                            values=x_p,
                            apply_pos=False,
                            pdiff=None,
                        )
                        flag_first = False
                    else:
                        k_p = (
                            attn.k_linear(x_p)
                            .view(1, prefix_len, h, d_k)
                            .transpose(1, 2)
                        )
                        v_p = (
                            attn.v_linear(y_p)
                            .view(1, prefix_len, h, d_k)
                            .transpose(1, 2)
                        )
                        kv_cache.append(
                            (False, block, k_p.transpose(-2, -1), v_p, gamma)
                        )
                        x_p = block(
                            mask=0,
                            query=x_p,
                            key=x_p,
                            values=y_p,
                            apply_pos=True,
                            pdiff=None,
                        )
                        flag_first = True

                pos_effect_mask1 = (
                    prefix_len
                    - torch.arange(prefix_len + 1, device=torch_device, dtype=x_p.dtype)
                ).view(1, 1, 1, prefix_len + 1)
                pos_effect_mask0 = (
                    prefix_len
                    - torch.arange(prefix_len, device=torch_device, dtype=x_p.dtype)
                ).view(1, 1, 1, prefix_len)
            else:
                flag_first = True
                for block in arch.blocks_2:
                    kv_cache.append((flag_first, block, None, None, None))
                    flag_first = not flag_first
                pos_effect_mask1 = None
                pos_effect_mask0 = None

            all_q_cand = torch.tensor(
                target_questions, dtype=torch.long, device=torch_device
            )
            all_c_cand = torch.tensor(
                target_concepts, dtype=torch.long, device=torch_device
            )
            predictions: list[float] = []
            for start in range(0, len(target_questions), cand_batch_size):
                q_cand = all_q_cand[start : start + cand_batch_size]
                c_cand = all_c_cand[start : start + cand_batch_size]
                count = q_cand.shape[0]
                r_cand = torch.ones((count,), dtype=torch.long, device=torch_device)
                q_emb_c, _ = model.base_emb(c_cand, r_cand)
                if model.n_pid > 0:
                    q_diff_c = model.q_embed_diff(c_cand)
                    pid_c = model.difficult_param(q_cand)
                    q_emb_c = q_emb_c + pid_c * q_diff_c

                x_c = q_emb_c
                for is_self, block, k_p_t, v_p, gamma in kv_cache:
                    attn = block.masked_attn_head
                    h, d_k, d_model = attn.h, attn.d_k, attn.d_model
                    if is_self:
                        k_c = attn.k_linear(x_c).view(count, h, 1, d_k)
                        v_c = attn.v_linear(x_c).view(count, h, 1, d_k)
                        if attn.kq_same:
                            q_c = k_c
                        else:
                            q_c = attn.q_linear(x_c).view(count, h, 1, d_k)

                        if prefix_len == 0:
                            context = v_c
                        else:
                            scale = math.sqrt(d_k)
                            scores_p = torch.matmul(q_c, k_p_t) / scale
                            scores_c = (q_c * k_c).sum(dim=-1, keepdim=True) / scale
                            scores = torch.cat([scores_p, scores_c], dim=-1)
                            scores_ = F.softmax(scores, dim=-1)
                            distcum_scores = torch.cumsum(scores_, dim=-1)
                            disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)
                            dist_scores = torch.clamp(
                                (disttotal_scores - distcum_scores) * pos_effect_mask1,
                                min=0.0,
                            ).sqrt()
                            total_effect = torch.clamp(
                                (dist_scores * gamma).exp(), min=1e-5, max=1e5
                            )
                            attn_w = F.softmax(scores * total_effect, dim=-1)
                            context = (
                                torch.matmul(attn_w[..., :prefix_len], v_p)
                                + attn_w[..., prefix_len:] * v_c
                            )
                        concat = context.transpose(1, 2).contiguous().view(count, d_model)
                        x_c = block.layer_norm1(x_c + attn.out_proj(concat))
                    else:
                        if prefix_len == 0:
                            concat = torch.zeros(
                                (count, d_model), dtype=x_c.dtype, device=torch_device
                            )
                        else:
                            if attn.kq_same:
                                q_c = attn.k_linear(x_c).view(count, h, 1, d_k)
                            else:
                                q_c = attn.q_linear(x_c).view(count, h, 1, d_k)
                            scores = torch.matmul(q_c, k_p_t) / math.sqrt(d_k)
                            scores_ = F.softmax(scores, dim=-1)
                            distcum_scores = torch.cumsum(scores_, dim=-1)
                            disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)
                            dist_scores = torch.clamp(
                                (disttotal_scores - distcum_scores) * pos_effect_mask0,
                                min=0.0,
                            ).sqrt()
                            total_effect = torch.clamp(
                                (dist_scores * gamma).exp(), min=1e-5, max=1e5
                            )
                            attn_w = F.softmax(scores * total_effect, dim=-1)
                            context = torch.matmul(attn_w, v_p)
                            concat = (
                                context.transpose(1, 2)
                                .contiguous()
                                .view(count, d_model)
                            )
                        x_c = block.layer_norm1(x_c + attn.out_proj(concat))
                        x_c = block.layer_norm2(
                            x_c + block.linear2(block.activation(block.linear1(x_c)))
                        )

                concat_q = torch.cat([x_c, q_emb_c], dim=-1)
                probs = torch.sigmoid(model.out(concat_q).squeeze(-1))
                predictions.extend(probs.detach().cpu().tolist())
    finally:
        pykt_akt.device = previous_akt_device

    return _validate_akt_probabilities(np.asarray(predictions, dtype=float))


def score_akt_questions(
    model,
    device: str,
    concepts: list[int],
    responses: list[int],
    history_questions: list[int],
    target_questions: list[int],
    target_concepts: list[int],
    maxlen: int = 200,
    batch_size: int = 128,
    use_prefix_cache: bool = True,
) -> np.ndarray:
    """Score candidate items given a chronological interaction history.

    For AKT, concepts are passed as the response-history sequence and question
    IDs as pid_data. The placeholder response appended for each candidate is
    masked by AKT when producing that position's prediction.

    When ``use_prefix_cache=True`` and ``model`` is an eval-mode pyKT ``AKT``
    with standard ``qid`` attention, delegates to
    :func:`score_akt_questions_cached` for exact prefix-cached scoring.
    """
    if use_prefix_cache and _is_prefix_cacheable_akt(model):
        return score_akt_questions_cached(
            model=model,
            device=device,
            concepts=concepts,
            responses=responses,
            history_questions=history_questions,
            target_questions=target_questions,
            target_concepts=target_concepts,
            maxlen=maxlen,
            batch_size=batch_size,
        )

    import torch

    if not (len(concepts) == len(responses) == len(history_questions)):
        raise ValueError("History concept, response, and question sequences must align")
    if len(target_questions) != len(target_concepts):
        raise ValueError("Target question and concept sequences must align")
    if not target_questions:
        return np.asarray([], dtype=float)
    if maxlen < 1 or batch_size < 1:
        raise ValueError("maxlen and batch_size must be positive")

    history_limit = maxlen - 1
    concepts = concepts[-history_limit:] if history_limit else []
    responses = responses[-history_limit:] if history_limit else []
    history_questions = history_questions[-history_limit:] if history_limit else []
    predictions: list[float] = []

    with torch.inference_mode():
        for start in range(0, len(target_questions), batch_size):
            questions = target_questions[start : start + batch_size]
            target_cs = target_concepts[start : start + batch_size]
            count = len(questions)
            concept_tensor = torch.tensor(
                [concepts + [concept] for concept in target_cs],
                dtype=torch.long,
                device=device,
            )
            response_tensor = torch.tensor(
                [responses + [1] for _ in range(count)],
                dtype=torch.long,
                device=device,
            )
            question_tensor = torch.tensor(
                [history_questions + [question] for question in questions],
                dtype=torch.long,
                device=device,
            )
            outputs = model(concept_tensor, response_tensor, question_tensor)
            probabilities = outputs[0] if isinstance(outputs, tuple) else outputs
            predictions.extend(probabilities[:, -1].detach().cpu().tolist())

    return _validate_akt_probabilities(np.asarray(predictions, dtype=float))


def score_akt_next_interactions(
    model,
    device: str,
    history_concepts: list[list[int]],
    history_responses: list[list[int]],
    history_questions: list[list[int]],
    target_questions: list[int],
    target_concepts: list[int],
    maxlen: int = 200,
    batch_size: int = 128,
) -> np.ndarray:
    """Score next interactions with a distinct chronological history per row."""
    import torch

    n_targets = len(target_questions)
    if not (
        len(history_concepts)
        == len(history_responses)
        == len(history_questions)
        == len(target_concepts)
        == n_targets
    ):
        raise ValueError("Each test target must have one aligned history and KC")
    if any(
        not (len(concepts) == len(responses) == len(questions))
        for concepts, responses, questions in zip(
            history_concepts, history_responses, history_questions
        )
    ):
        raise ValueError("Each interaction history must contain aligned sequences")
    if not n_targets:
        return np.asarray([], dtype=float)
    if maxlen < 1 or batch_size < 1:
        raise ValueError("maxlen and batch_size must be positive")

    history_limit = maxlen - 1
    groups: dict[int, list[int]] = {}
    trimmed_histories = []
    for index, (concepts, responses, questions) in enumerate(
        zip(history_concepts, history_responses, history_questions)
    ):
        if history_limit:
            concepts = concepts[-history_limit:]
            responses = responses[-history_limit:]
            questions = questions[-history_limit:]
        else:
            concepts, responses, questions = [], [], []
        trimmed_histories.append((concepts, responses, questions))
        groups.setdefault(len(concepts), []).append(index)

    predictions = np.empty(n_targets, dtype=float)
    with torch.inference_mode():
        for indices in groups.values():
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                concept_tensor = torch.tensor(
                    [
                        trimmed_histories[index][0] + [target_concepts[index]]
                        for index in batch_indices
                    ],
                    dtype=torch.long,
                    device=device,
                )
                response_tensor = torch.tensor(
                    [
                        trimmed_histories[index][1] + [1]
                        for index in batch_indices
                    ],
                    dtype=torch.long,
                    device=device,
                )
                question_tensor = torch.tensor(
                    [
                        trimmed_histories[index][2] + [target_questions[index]]
                        for index in batch_indices
                    ],
                    dtype=torch.long,
                    device=device,
                )
                outputs = model(concept_tensor, response_tensor, question_tensor)
                probabilities = outputs[0] if isinstance(outputs, tuple) else outputs
                batch_scores = (
                    probabilities[:, -1].detach().cpu().numpy().astype(float)
                )
                predictions[batch_indices] = batch_scores

    if not np.isfinite(predictions).all() or (
        (predictions < 0) | (predictions > 1)
    ).any():
        raise ValueError("AKT returned invalid correctness probabilities")
    return predictions