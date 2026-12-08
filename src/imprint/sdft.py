"""Sleep-Time Consolidation via SDFT (Self-Distillation Fine-Tuning) + KL Guard + Eval Gate.

Grounded in:
- SDFT (arXiv:2601.19897): teacher sees the user's preference/correction in its prompt; student
  learns to produce the same distribution *without* the prompt.
- RL's Razor (arXiv:2509.04259): catastrophic forgetting scales with KL drift from the base model,
  so we add an explicit KL penalty against the base (adapter-off) logits on every step.
- Eval Gate: every consolidation run snapshots `adapter` parameters before updating, evaluates
  NLL and KL drift on the consolidation examples after training, and rolls back automatically on
  regression or error.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from imprint.corpus import TrainingExample, format_chat_prompt
from imprint.portal_mlx import PorTALHandle

__all__ = [
    "ConsolidationMetrics",
    "DistillationCacheItem",
    "DistillationMetrics",
    "TrainingExample",
    "distillation_cache_fingerprint",
    "evaluate_examples_nll_and_kl",
    "precompute_distillation_cache",
    "run_context_distillation",
    "run_sdft_consolidation",
    "train_from_distillation_cache",
]

_MAX_CACHED_SDFT_EXAMPLES = 40


@dataclass
class ConsolidationMetrics:
    steps: int
    nll_before: float
    nll_after: float
    kl_drift: float
    eval_gate_passed: bool
    promoted: bool
    wall_seconds: float
    loss_curve: list[float]
    visited_indices: tuple[int, ...] = ()


def _encode_pair(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    max_seq_len: int = 512,
) -> tuple[mx.array, int]:
    """Encode a chat turn into `(token_ids [1, T], response_start_idx)`.

    Constructs `full = prefix + assistant_response + eos` from the exact generation prompt
    so training and inference prefixes are guaranteed identical across Qwen3.6 and Gemma-4.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        prefix_str = format_chat_prompt(tokenizer, system_prompt, user_prompt)
        eos = getattr(tokenizer, "eos_token", None) or ""
        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        resp_ids = tokenizer.encode(assistant_response + eos, add_special_tokens=False)
        full_ids = prefix_ids + resp_ids
    else:
        prefix_text = format_chat_prompt(tokenizer, system_prompt, user_prompt)
        prefix_ids = tokenizer.encode(prefix_text)
        resp_ids = tokenizer.encode(assistant_response)
        full_ids = prefix_ids + resp_ids

    if len(full_ids) > max_seq_len:
        trim = len(full_ids) - max_seq_len
        full_ids = full_ids[trim:]
        resp_start = max(1, len(prefix_ids) - trim)
    else:
        resp_start = max(1, len(prefix_ids))

    resp_start = min(resp_start, max(1, len(full_ids) - 1))
    return mx.array([full_ids], dtype=mx.int32), resp_start


def _sequence_nll_and_logits(
    model: Any,
    token_ids: mx.array,
    resp_start: int,
) -> tuple[mx.array, mx.array]:
    """Return `(mean_nll_on_response, response_logits [1, L, V])`."""
    logits = model(token_ids)
    # Predict token t from logits at t-1
    resp_logits = logits[:, resp_start - 1 : -1, :]
    targets = token_ids[:, resp_start:]
    ce = nn.losses.cross_entropy(resp_logits, targets, reduction="mean")
    return ce, resp_logits


def _kl_divergence(student_logits: mx.array, ref_logits: mx.array) -> mx.array:
    """Mean token-level KL(student || ref) in nats over the response span."""
    log_p = nn.log_softmax(student_logits.astype(mx.float32), axis=-1)
    log_q = nn.log_softmax(ref_logits.astype(mx.float32), axis=-1)
    p = mx.exp(log_p)
    kl = mx.sum(p * (log_p - log_q), axis=-1)
    return mx.mean(kl)


def evaluate_examples_nll_and_kl(
    handle: PorTALHandle,
    tokenizer: Any,
    examples: list[TrainingExample],
    *,
    minimal_system_prompt: str,
    adapter_on: bool = True,
    max_seq_len: int = 512,
) -> tuple[float, float]:
    """Measure mean response NLL and mean KL drift vs base (adapter OFF)."""
    if not examples:
        return 0.0, 0.0
    nlls: list[float] = []
    kls: list[float] = []
    for ex in examples:
        ids, resp_start = _encode_pair(
            tokenizer, minimal_system_prompt, ex.prompt, ex.preferred_response, max_seq_len
        )
        handle.gate(False)
        base_nll, base_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
        mx.eval(base_nll, base_logits)
        if not adapter_on:
            nlls.append(float(base_nll.item()))
            kls.append(0.0)
            continue

        handle.gate(True)
        handle.refresh_cache()
        nll, adapted_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
        kl = _kl_divergence(adapted_logits, base_logits)
        mx.eval(nll, kl)
        nlls.append(float(nll.item()))
        kls.append(float(kl.item()))
    return float(np.mean(nlls)), float(np.mean(kls))


def _snapshot_adapter(handle: PorTALHandle) -> list[tuple[str, mx.array]]:
    return [
        (k, mx.array(np.array(v, copy=True)))
        for k, v in nn.utils.tree_flatten(handle.adapter.parameters())
    ]


def run_sdft_consolidation(
    handle: PorTALHandle,
    tokenizer: Any,
    examples: list[TrainingExample],
    *,
    minimal_system_prompt: str = "You are a helpful personal assistant.",
    mode: str = "source",  # "source" (fit z+core+align) | "z_only" (nightly SDFT) | "port" (align only)
    steps: int = 16,
    lr: float = 2e-3,
    kl_weight: float = 0.08,
    max_kl_gate: float = 1.5,
    max_seq_len: int = 512,
) -> ConsolidationMetrics:
    """Consolidate user voice & corrections into PorTAL weights with KL guard and rollback gate."""
    t0 = time.perf_counter()
    if not examples:
        return ConsolidationMetrics(
            steps=0,
            nll_before=0.0,
            nll_after=0.0,
            kl_drift=0.0,
            eval_gate_passed=True,
            promoted=False,
            wall_seconds=0.0,
            loss_curve=[],
        )

    # Snapshot weights before touching them so we can roll back if the eval gate fails
    backup = _snapshot_adapter(handle)

    # Pre-encode examples; cache ref logits in bfloat16 for small sets or compute on-the-fly for large sets
    cache_ref_logits = len(examples) <= _MAX_CACHED_SDFT_EXAMPLES
    encoded: list[tuple[mx.array, int, mx.array | None, tuple[mx.array, int] | None, mx.array | None]] = []
    handle.gate(False)
    for ex in examples:
        ids, resp_start = _encode_pair(
            tokenizer, minimal_system_prompt, ex.prompt, ex.preferred_response, max_seq_len
        )
        t_pair: tuple[mx.array, int] | None = None
        if ex.style_hint.strip():
            t_sys = f"{minimal_system_prompt}\nFollow these preferences strictly: {ex.style_hint}"
            t_pair = _encode_pair(tokenizer, t_sys, ex.prompt, ex.preferred_response, max_seq_len)

        base_logits: mx.array | None = None
        teacher_logits: mx.array | None = None
        if cache_ref_logits:
            _, b_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
            base_logits = b_logits.astype(mx.bfloat16)
            mx.eval(base_logits)
            if t_pair is not None:
                _, t_logits = _sequence_nll_and_logits(handle.model, t_pair[0], t_pair[1])
                if t_logits.shape[1] == base_logits.shape[1]:
                    teacher_logits = t_logits.astype(mx.bfloat16)
                    mx.eval(teacher_logits)
        encoded.append((ids, resp_start, base_logits, t_pair, teacher_logits))

    # Measure NLL before update
    nll_before, _ = evaluate_examples_nll_and_kl(
        handle,
        tokenizer,
        examples,
        minimal_system_prompt=minimal_system_prompt,
        max_seq_len=max_seq_len,
    )

    # Set trainable subset according to stage
    if mode == "z_only":
        handle.adapter.freeze_for_user_update()
    elif mode == "router_only":
        handle.adapter.freeze_for_router_only()
    elif mode == "port":
        handle.adapter.freeze_for_cross_family_port()
    else:
        handle.adapter.unfreeze_all_for_source_fit()

    lr_schedule = optim.cosine_decay(lr, max(steps, 1), lr * 0.1)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.01)

    def loss_fn(adapter_mod: Any, ids: mx.array, resp_start: int, base_logits: mx.array, teacher_logits: mx.array | None) -> mx.array:
        # Force fresh materialization inside autograd graph
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        ce, student_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
        kl_base = _kl_divergence(student_logits, base_logits)
        loss = ce + kl_weight * kl_base
        if teacher_logits is not None:
            # SDFT term: align student (no style prompt) toward teacher (style prompt)
            kl_teacher = _kl_divergence(student_logits, teacher_logits)
            loss = 0.65 * ce + 0.35 * kl_teacher + kl_weight * kl_base
        return loss

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    loss_curve: list[float] = []

    # Enable differentiable fallbacks (e.g. GatedDeltaNet pure-MLX ops) only on adapted layers
    from imprint.portal_mlx import get_model_layers

    layers = get_model_layers(handle.model)
    adapted_layer_idxs = {sp.layer_idx for sp in handle.specs}
    visited: set[int] = set()
    try:
        try:
            for idx in adapted_layer_idxs:
                layers[idx].train()

            for step in range(steps):
                ex_idx = step % len(encoded)
                visited.add(ex_idx)
                ids, resp_start, base_logits, t_pair, teacher_logits = encoded[ex_idx]
                if base_logits is None:
                    handle.gate(False)
                    _, b_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
                    base_logits = mx.stop_gradient(b_logits)
                    if t_pair is not None:
                        _, t_logits = _sequence_nll_and_logits(handle.model, t_pair[0], t_pair[1])
                        if t_logits.shape[1] == base_logits.shape[1]:
                            teacher_logits = mx.stop_gradient(t_logits)
                    mx.eval(base_logits) if teacher_logits is None else mx.eval(base_logits, teacher_logits)
                loss, grads = loss_and_grad(
                    handle.adapter, ids, resp_start, base_logits, teacher_logits
                )
                grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                optimizer.update(handle.adapter, grads)
                mx.eval(handle.adapter.parameters(), optimizer.state, loss)
                loss_curve.append(float(loss.item()))
        finally:
            handle.model.eval()

        handle.refresh_cache()
        nll_after, kl_drift = evaluate_examples_nll_and_kl(
            handle,
            tokenizer,
            examples,
            minimal_system_prompt=minimal_system_prompt,
            max_seq_len=max_seq_len,
        )
    except BaseException:
        handle.adapter.load_weights(backup, strict=False)
        handle.refresh_cache()
        raise

    # Eval gate: NLL must improve (or stay equal) without exceeding the KL drift ceiling or NaN
    eval_gate_passed = (
        np.isfinite(nll_after)
        and np.isfinite(kl_drift)
        and (nll_after <= nll_before + 1e-4)
        and (kl_drift <= max_kl_gate)
    )
    promoted = eval_gate_passed
    if not promoted:
        handle.adapter.load_weights(backup, strict=False)
        handle.refresh_cache()

    wall = time.perf_counter() - t0
    return ConsolidationMetrics(
        steps=steps,
        nll_before=nll_before,
        nll_after=nll_after,
        kl_drift=kl_drift,
        eval_gate_passed=eval_gate_passed,
        promoted=promoted,
        wall_seconds=wall,
        loss_curve=loss_curve,
        visited_indices=tuple(sorted(visited)),
    )


@dataclass
class DistillationMetrics:
    steps: int
    teacher_replies: int
    kl_first: float
    kl_last: float
    wall_seconds: float
    loss_curve: list[float]
    anchor_replies: int = 0
    val_kl_before: float | None = None
    val_kl_after: float | None = None
    t_prefix: float = 0.0
    t_train: float = 0.0


@dataclass
class DistillationCacheItem:
    """One cached teacher distillation example (student ids + top-k or full teacher target)."""

    s_ids: list[int]
    s_start: int
    t_idx: np.ndarray | None = None
    t_pk: np.ndarray | None = None
    t_lpk: np.ndarray | None = None
    full_logits: mx.array | None = None
    is_anchor: bool = False


def _chat_prefix_ids(tokenizer: Any, system_prompt: str, user_prompt: str) -> list[int]:
    text = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.encode(text)


def distillation_cache_fingerprint(
    *,
    model_id: str,
    pairs: list[tuple[str, str]],
    student_system_prompt: str,
    max_tokens: int,
    teacher_topk: int,
    tokenizer: Any,
) -> str:
    """Content hash covering model, prompts, decoding settings, and tokenizer template/EOS."""
    sample_prefix = format_chat_prompt(tokenizer, student_system_prompt, "probe")
    eos_ids = sorted(int(x) for x in getattr(tokenizer, "eos_token_ids", []) or [])
    payload = {
        "cache_v": 2,
        "model_id": model_id,
        "student_system_prompt": student_system_prompt,
        "max_tokens": max_tokens,
        "teacher_topk": teacher_topk,
        "sample_prefix": sample_prefix,
        "eos_ids": eos_ids,
        "pairs": pairs,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _greedy_reply_ids(model: Any, tokenizer: Any, prefix: list[int], max_tokens: int) -> list[int]:
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    eos = set(tokenizer.eos_token_ids)
    out: list[int] = []
    for token, _ in generate_step(
        mx.array(prefix), model, max_tokens=max_tokens, sampler=make_sampler(temp=0.0)
    ):
        out.append(int(token))
        if out[-1] in eos:
            break
    return out


def _generate_teacher_replies(
    model: Any,
    tokenizer: Any,
    prefixes: list[list[int]],
    *,
    max_tokens: int,
    batch_size: int = 1,
) -> list[list[int]]:
    if batch_size <= 1 or len(prefixes) <= 1:
        return [_greedy_reply_ids(model, tokenizer, p, max_tokens) for p in prefixes]

    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    eos = sorted(tokenizer.eos_token_ids)
    sampler = make_sampler(temp=0.0)
    replies: list[list[int]] = []
    for start in range(0, len(prefixes), batch_size):
        chunk = prefixes[start : start + batch_size]
        gen = BatchGenerator(
            model,
            max_tokens=max_tokens,
            stop_tokens=[[t] for t in eos] if eos else None,
            sampler=sampler,
            prefill_batch_size=len(chunk),
            completion_batch_size=len(chunk),
        )
        try:
            uids = gen.insert(chunk, [max_tokens] * len(chunk))
            results: dict[int, list[int]] = {uid: [] for uid in uids}
            while responses := gen.next_generated():
                for r in responses:
                    results[r.uid].append(int(r.token))
        finally:
            gen.close()
        for uid in uids:
            seq = results[uid]
            if not seq and eos:
                seq = [eos[0]]
            replies.append(seq)
    return replies


def _supports_qwen35_prefix_cache(model: Any) -> bool:
    """True when `model` is a Qwen3.5/3.6 hybrid MoE where frozen-prefix slicing is bit-exact."""
    mtype = getattr(model, "model_type", "")
    if mtype not in {"qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5"}:
        return False
    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", None)
    return (
        lm is not None
        and inner is not None
        and hasattr(lm, "lm_head")
        and hasattr(inner, "embed_tokens")
        and hasattr(inner, "norm")
    )


def _forward_qwen35_prefix(model: Any, s_ids: mx.array, start_idx: int) -> mx.array:
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    from imprint.portal_mlx import get_model_layers

    inner = model.language_model.model
    layers = get_model_layers(model)
    h = inner.embed_tokens(s_ids)
    if start_idx <= 0:
        return h
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)
    for layer in layers[:start_idx]:
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
    return h


def _forward_qwen35_tail(model: Any, h_in: mx.array, start_idx: int, s_start: int) -> mx.array:
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    from imprint.portal_mlx import get_model_layers

    lm = model.language_model
    inner = lm.model
    layers = get_model_layers(model)
    x = h_in
    fa_mask = create_attention_mask(x, None)
    ssm_mask = create_ssm_mask(x, None)
    for layer in layers[start_idx:]:
        x = layer(x, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
    return lm.lm_head(inner.norm(x)[:, s_start - 1 : -1, :])


def _topk_kl_divergence(
    student_logits: mx.array,
    t_idx: mx.array,
    t_probs: mx.array,
    t_log_probs: mx.array,
) -> mx.array:
    """Forward KL(teacher || student) over the teacher's top-k tokens plus a lumped tail bin."""
    s_log_probs = nn.log_softmax(student_logits.astype(mx.float32), axis=-1)
    s_lp_k = mx.take_along_axis(s_log_probs, t_idx, axis=-1)
    kl_head = mx.sum(t_probs * (t_log_probs - s_lp_k), axis=-1)
    t_rem = mx.maximum(1.0 - mx.sum(t_probs, axis=-1), 0.0)
    s_rem = mx.clip(1.0 - mx.sum(mx.exp(s_lp_k), axis=-1), 1e-7, 1.0)
    kl_tail = mx.where(t_rem > 1e-7, t_rem * (mx.log(mx.maximum(t_rem, 1e-7)) - mx.log(s_rem)), 0.0)
    return mx.mean(mx.maximum(kl_head + kl_tail, 0.0))


def _verify_qwen35_prefix_parity(
    model: Any,
    s_ids: mx.array,
    start_idx: int,
    s_start: int,
    *,
    atol: float = 1e-2,
) -> None:
    """Verify frozen-prefix slicing matches full `model(s_ids)` on the first cached sequence."""
    full_logits = model(s_ids)[:, s_start - 1 : -1, :].astype(mx.float32)
    h = _forward_qwen35_prefix(model, s_ids, start_idx)
    sliced_logits = _forward_qwen35_tail(model, h, start_idx, s_start).astype(mx.float32)
    diff = float(mx.max(mx.abs(full_logits - sliced_logits)).item())
    if not np.isfinite(diff) or diff > atol:
        raise RuntimeError(
            f"Qwen3.5 frozen-prefix forward drifted from model.__call__ (max abs diff={diff:.4g} > {atol})"
        )


def precompute_distillation_cache(
    handle: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    *,
    student_system_prompt: str,
    max_tokens: int = 160,
    teacher_topk: int = 256,
    gen_batch_size: int = 1,
    is_anchor: bool = False,
    cache_path: Path | None = None,
    model_id: str = "",
) -> tuple[list[DistillationCacheItem], float, float]:
    """Generate teacher replies and cache next-token distributions (in memory or fingerprinted on disk)."""
    if not pairs:
        return [], 0.0, 0.0

    fingerprint = distillation_cache_fingerprint(
        model_id=model_id,
        pairs=pairs,
        student_system_prompt=student_system_prompt,
        max_tokens=max_tokens,
        teacher_topk=teacher_topk,
        tokenizer=tokenizer,
    )
    if cache_path is not None and teacher_topk > 0:
        meta_path = cache_path.with_suffix(".json")
        npz_path = cache_path.with_suffix(".npz")
        if meta_path.is_file() and npz_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta.get("fingerprint") == fingerprint and meta.get("count") == len(pairs):
                with np.load(npz_path) as npz:
                    items = [
                        DistillationCacheItem(
                            s_ids=meta["s_ids"][i],
                            s_start=int(meta["s_start"][i]),
                            t_idx=np.array(npz[f"idx_{i}"], copy=True),
                            t_pk=np.array(npz[f"pk_{i}"], copy=True),
                            t_lpk=np.array(npz[f"lpk_{i}"], copy=True),
                            is_anchor=is_anchor,
                        )
                        for i in range(meta["count"])
                    ]
                return items, float(meta["t_gen"]), float(meta["t_teacher_fwd"])

    handle.gate(False)
    handle.model.eval()
    t_prefixes = [_chat_prefix_ids(tokenizer, sys_p, msg) for sys_p, msg in pairs]
    s_prefixes = [_chat_prefix_ids(tokenizer, student_system_prompt, msg) for _, msg in pairs]

    t0 = time.perf_counter()
    replies = _generate_teacher_replies(
        handle.model, tokenizer, t_prefixes, max_tokens=max_tokens, batch_size=gen_batch_size
    )
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    items = []
    arrays: dict[str, np.ndarray] = {}
    s_ids_list: list[list[int]] = []
    s_start_list: list[int] = []
    for i, (t_prefix, s_prefix, reply) in enumerate(zip(t_prefixes, s_prefixes, replies)):
        t_logits = handle.model(mx.array([t_prefix + reply]))[:, len(t_prefix) - 1 : -1, :]
        vocab = int(t_logits.shape[-1])
        s_ids = s_prefix + reply
        s_start = len(s_prefix)
        if 0 < teacher_topk < vocab:
            t_lp = nn.log_softmax(t_logits.astype(mx.float32), axis=-1)
            t_idx = mx.argpartition(-t_lp, kth=teacher_topk - 1, axis=-1)[..., :teacher_topk]
            t_lpk = mx.take_along_axis(t_lp, t_idx, axis=-1)
            t_pk = mx.exp(t_lpk)
            mx.eval(t_idx, t_pk, t_lpk)
            idx_np = np.array(t_idx[0], dtype=np.int32)
            pk_np = np.array(t_pk[0], dtype=np.float32)
            lpk_np = np.array(t_lpk[0], dtype=np.float32)
            items.append(
                DistillationCacheItem(
                    s_ids=s_ids,
                    s_start=s_start,
                    t_idx=idx_np,
                    t_pk=pk_np,
                    t_lpk=lpk_np,
                    is_anchor=is_anchor,
                )
            )
            if cache_path is not None:
                arrays[f"idx_{i}"] = idx_np
                arrays[f"pk_{i}"] = pk_np.astype(np.float16)
                arrays[f"lpk_{i}"] = lpk_np.astype(np.float16)
                s_ids_list.append(s_ids)
                s_start_list.append(s_start)
        else:
            mx.eval(t_logits)
            items.append(
                DistillationCacheItem(
                    s_ids=s_ids,
                    s_start=s_start,
                    full_logits=t_logits,
                    is_anchor=is_anchor,
                )
            )
        if (i + 1) % 32 == 0:
            mx.clear_cache()
    t_teacher_fwd = time.perf_counter() - t1

    if cache_path is not None and arrays:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        npz_target = cache_path.with_suffix(".npz")
        npz_tmp = npz_target.with_name(f".{npz_target.stem}.tmp.{os.getpid()}.npz")
        meta_target = cache_path.with_suffix(".json")
        meta_tmp = meta_target.with_name(f".{meta_target.stem}.tmp.{os.getpid()}.json")
        try:
            np.savez(npz_tmp, **arrays)
            os.replace(npz_tmp, npz_target)
            meta_tmp.write_text(
                json.dumps(
                    {
                        "fingerprint": fingerprint,
                        "model_id": model_id,
                        "count": len(pairs),
                        "topk": teacher_topk,
                        "max_tokens": max_tokens,
                        "gen_batch_size": gen_batch_size,
                        "t_gen": round(t_gen, 2),
                        "t_teacher_fwd": round(t_teacher_fwd, 2),
                        "s_ids": s_ids_list,
                        "s_start": s_start_list,
                    }
                )
            )
            os.replace(meta_tmp, meta_target)
        except BaseException:
            for p in (npz_tmp, meta_tmp):
                if p.exists():
                    p.unlink()
            raise
        mx.clear_cache()

    return items, t_gen, t_teacher_fwd


def _prepare_cached_item(
    model: Any,
    item: DistillationCacheItem,
    *,
    use_prefix_cache: bool,
    start_idx: int,
) -> tuple[mx.array, int, mx.array | tuple[mx.array, mx.array, mx.array], bool]:
    s_ids = mx.array([item.s_ids], dtype=mx.int32)
    if use_prefix_cache:
        s_input = _forward_qwen35_prefix(model, s_ids, start_idx)
        mx.eval(s_input)
    else:
        s_input = s_ids
    if item.t_idx is not None and item.t_pk is not None and item.t_lpk is not None:
        target: mx.array | tuple[mx.array, mx.array, mx.array] = (
            mx.array(item.t_idx[None], dtype=mx.int32),
            mx.array(item.t_pk[None], dtype=mx.float32),
            mx.array(item.t_lpk[None], dtype=mx.float32),
        )
    elif item.full_logits is not None:
        target = item.full_logits
    else:
        raise ValueError("DistillationCacheItem has neither top-k arrays nor full_logits")
    return s_input, item.s_start, target, item.is_anchor


def _eval_prepared_kl(
    handle: Any,
    prepared: list[tuple[mx.array, int, mx.array | tuple[mx.array, mx.array, mx.array], bool]],
    *,
    use_prefix_cache: bool,
    start_idx: int,
) -> float:
    handle.gate(True)
    handle.model.eval()
    handle.refresh_cache()
    kls: list[float] = []
    for s_input, s_start, target, _ in prepared:
        if use_prefix_cache:
            s_logits = _forward_qwen35_tail(handle.model, s_input, start_idx, s_start)
        else:
            s_logits = handle.model(s_input)[:, s_start - 1 : -1, :]
        kl = (
            _topk_kl_divergence(s_logits, *target)
            if isinstance(target, tuple)
            else _kl_divergence(target, s_logits)
        )
        mx.eval(kl)
        kls.append(float(kl.item()))
    return float(np.mean(kls)) if kls else 0.0


def train_from_distillation_cache(
    handle: Any,
    train_items: list[DistillationCacheItem],
    *,
    val_items: list[DistillationCacheItem] | None = None,
    anchor_items: list[DistillationCacheItem] | None = None,
    steps: int,
    lr: float = 5e-4,
    cache_frozen_prefix: bool = True,
    seed: int = 0,
) -> DistillationMetrics:
    """Train a soul adapter from precomputed teacher distillation items with rollback on error."""
    t_all = time.perf_counter()
    if not train_items or steps <= 0:
        return DistillationMetrics(
            steps=0,
            teacher_replies=0,
            kl_first=0.0,
            kl_last=0.0,
            wall_seconds=0.0,
            loss_curve=[],
        )

    from imprint.portal_mlx import get_model_layers

    layers = get_model_layers(handle.model)
    adapted = sorted({sp.layer_idx for sp in handle.specs})
    start_idx = min(adapted) if adapted else 0
    use_prefix_cache = (
        cache_frozen_prefix and start_idx > 0 and _supports_qwen35_prefix_cache(handle.model)
    )

    backup = _snapshot_adapter(handle)
    handle.gate(False)
    handle.model.eval()

    all_items = list(train_items) + [
        DistillationCacheItem(
            s_ids=it.s_ids,
            s_start=it.s_start,
            t_idx=it.t_idx,
            t_pk=it.t_pk,
            t_lpk=it.t_lpk,
            full_logits=it.full_logits,
            is_anchor=True,
        )
        for it in (anchor_items or [])
    ]
    if use_prefix_cache:
        _verify_qwen35_prefix_parity(
            handle.model,
            mx.array([all_items[0].s_ids], dtype=mx.int32),
            start_idx,
            all_items[0].s_start,
        )

    t0 = time.perf_counter()
    cached = [
        _prepare_cached_item(
            handle.model, it, use_prefix_cache=use_prefix_cache, start_idx=start_idx
        )
        for it in all_items
    ]
    t_prefix = time.perf_counter() - t0

    val_prepared = [
        _prepare_cached_item(
            handle.model, it, use_prefix_cache=use_prefix_cache, start_idx=start_idx
        )
        for it in (val_items or [])
    ]
    val_kl_before = (
        _eval_prepared_kl(handle, val_prepared, use_prefix_cache=use_prefix_cache, start_idx=start_idx)
        if val_prepared
        else None
    )

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(lr, max(steps, 1), lr * 0.1), weight_decay=0.01
    )

    def loss_fn(
        adapter_mod: Any,
        s_input: mx.array,
        s_start: int,
        target: mx.array | tuple[mx.array, mx.array, mx.array],
    ) -> mx.array:
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        if use_prefix_cache:
            s_logits = _forward_qwen35_tail(handle.model, s_input, start_idx, s_start)
        else:
            s_logits = handle.model(s_input)[:, s_start - 1 : -1, :]
        if isinstance(target, tuple):
            return _topk_kl_divergence(s_logits, *target)
        return _kl_divergence(target, s_logits)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    order: list[int] = []
    curve: list[float] = []
    teacher_curve: list[float] = []
    t1 = time.perf_counter()
    try:
        try:
            for idx in adapted:
                layers[idx].train()
            for step in range(steps):
                if not order:
                    order = list(rng.permutation(len(cached)))
                s_input, s_start, target, anchor_flag = cached[order.pop()]
                loss, grads = loss_and_grad(handle.adapter, s_input, s_start, target)
                grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                optimizer.update(handle.adapter, grads)
                mx.eval(handle.adapter.parameters(), optimizer.state, loss)
                val = float(loss.item())
                curve.append(val)
                if not anchor_flag:
                    teacher_curve.append(val)
                if (step + 1) % 64 == 0:
                    mx.clear_cache()
        finally:
            handle.model.eval()
        t_train = time.perf_counter() - t1
        handle.refresh_cache()
        val_kl_after = (
            _eval_prepared_kl(
                handle, val_prepared, use_prefix_cache=use_prefix_cache, start_idx=start_idx
            )
            if val_prepared
            else None
        )
    except BaseException:
        handle.adapter.load_weights(backup, strict=False)
        handle.refresh_cache()
        raise

    ref_curve = teacher_curve or curve
    window = max(1, min(16, len(ref_curve) // 2)) if len(ref_curve) >= 2 else len(ref_curve)
    return DistillationMetrics(
        steps=steps,
        teacher_replies=len(train_items),
        kl_first=float(np.mean(ref_curve[:window])) if ref_curve else 0.0,
        kl_last=float(np.mean(ref_curve[-window:])) if ref_curve else 0.0,
        wall_seconds=time.perf_counter() - t_all,
        loss_curve=curve,
        anchor_replies=len(anchor_items or []),
        val_kl_before=val_kl_before,
        val_kl_after=val_kl_after,
        t_prefix=t_prefix,
        t_train=t_train,
    )


def run_context_distillation(
    handle: PorTALHandle,
    tokenizer: Any,
    teacher: list[tuple[str, str]],
    *,
    student_system_prompt: str,
    steps: int,
    lr: float = 5e-4,
    max_tokens: int = 160,
    teacher_topk: int = 256,
    gen_batch_size: int = 1,
    cache_frozen_prefix: bool = True,
    anchor_prompts: list[str] | None = None,
    seed: int = 0,
) -> DistillationMetrics:
    """Train the soul to answer the way the base model does with more context in its prompt.

    `teacher` holds `(system_prompt, message)` pairs, for example a system prompt with a
    character's example lines. The base model (soul off) answers each message greedily and its
    next-token distribution is cached once per reply (top-`teacher_topk` tokens when smaller than
    the vocabulary, full logits otherwise). Optional `anchor_prompts` are distilled from the
    unprompted base model (`student_system_prompt`) to preserve general factual QA. The soul then
    learns the cached distributions via forward KL(teacher || soul), one reply per step.
    """
    t0 = time.perf_counter()
    if not teacher or steps <= 0:
        return DistillationMetrics(
            steps=0, teacher_replies=0, kl_first=0.0, kl_last=0.0, wall_seconds=0.0, loss_curve=[]
        )

    train_items, _, _ = precompute_distillation_cache(
        handle,
        tokenizer,
        list(teacher),
        student_system_prompt=student_system_prompt,
        max_tokens=max_tokens,
        teacher_topk=teacher_topk,
        gen_batch_size=gen_batch_size,
        is_anchor=False,
    )
    anchor_pairs = [(student_system_prompt, q) for q in (anchor_prompts or [])]
    anchor_items, _, _ = precompute_distillation_cache(
        handle,
        tokenizer,
        anchor_pairs,
        student_system_prompt=student_system_prompt,
        max_tokens=max_tokens,
        teacher_topk=teacher_topk,
        gen_batch_size=gen_batch_size,
        is_anchor=True,
    )
    metrics = train_from_distillation_cache(
        handle,
        train_items,
        anchor_items=anchor_items,
        steps=steps,
        lr=lr,
        cache_frozen_prefix=cache_frozen_prefix,
        seed=seed,
    )
    metrics.wall_seconds = time.perf_counter() - t0
    return metrics
