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

import copy
import hashlib
import json
import os
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from imprint.corpus import TrainingExample, format_chat_prompt
from imprint.fast_mlx import (
    fast_gated_delta_context,
    fast_topk_kl_divergence,
    forward_qwen35_prefix_batched,
    forward_qwen35_tail_logits_batched,
)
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


_EOT_SUFFIX_CACHE: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
_SLICED_LOGITS_MODELS = frozenset({"llama", "qwen2", "qwen3", "qwen3_moe", "mistral", "gemma4", "gemma4_text"})


def _assistant_turn_suffix(tokenizer: Any) -> str:
    """Detect the chat template's real assistant end-of-turn token (e.g. `<turn|>` on Gemma-4)."""
    try:
        cached = _EOT_SUFFIX_CACHE.get(tokenizer)
        if cached is not None:
            return cached
    except TypeError:
        pass

    fallback = getattr(tokenizer, "eos_token", None) or ""
    suffix = fallback
    if hasattr(tokenizer, "apply_chat_template"):
        probe = "__IMPRINT_EOT_PROBE_7391__"
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": probe},
        ]
        rendered: str | None = None
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": False, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": False},
        ):
            try:
                rendered = tokenizer.apply_chat_template(msgs, **kwargs)
                break
            except Exception:
                continue
        if isinstance(rendered, str) and probe in rendered:
            tail = rendered.split(probe, 1)[1].rstrip("\r\n")
            if tail:
                suffix = tail

    try:
        _EOT_SUFFIX_CACHE[tokenizer] = suffix
    except TypeError:
        pass
    return suffix


def _infer_model_dtype(model: Any) -> mx.Dtype | None:
    """Return `mx.bfloat16` or `mx.float16` when the base model runs in low precision, else `None`."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    candidates: list[Any] = []
    embed = getattr(inner, "embed_tokens", None)
    if embed is not None:
        candidates.extend([getattr(embed, "scales", None), getattr(embed, "weight", None)])
    norm = getattr(inner, "norm", None)
    if norm is not None:
        candidates.append(getattr(norm, "weight", None))
    lm_head = getattr(lm, "lm_head", None)
    if lm_head is not None:
        candidates.extend([getattr(lm_head, "scales", None), getattr(lm_head, "weight", None)])
    for arr in candidates:
        if isinstance(arr, mx.array) and arr.dtype in (mx.bfloat16, mx.float16):
            return arr.dtype
    return None


def _forward_sliced_logits(model: Any, token_ids: mx.array, resp_start: int) -> mx.array:
    """Compute response-span logits `[1, L_resp, V]` slicing BEFORE `lm_head` whenever supported."""
    if _supports_qwen35_prefix_cache(model):
        h0 = _forward_qwen35_prefix(model, token_ids, 0)
        return _forward_qwen35_tail(model, h0, 0, resp_start)

    mtype = str(getattr(model, "model_type", ""))
    lm = getattr(model, "language_model", model)
    lm_type = str(getattr(lm, "model_type", mtype))
    if mtype in _SLICED_LOGITS_MODELS or lm_type in _SLICED_LOGITS_MODELS:
        inner = getattr(lm, "model", None)
        if inner is not None and callable(inner):
            h = inner(token_ids)[:, resp_start - 1 : -1, :]
            tied = bool(
                getattr(
                    lm,
                    "tie_word_embeddings",
                    getattr(getattr(lm, "args", None), "tie_word_embeddings", False),
                )
            )
            if tied and hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "as_linear"):
                logits = inner.embed_tokens.as_linear(h)
            elif hasattr(lm, "lm_head") and lm.lm_head is not None:
                logits = lm.lm_head(h)
            else:
                return model(token_ids)[:, resp_start - 1 : -1, :]
            softcap = getattr(lm, "final_logit_softcapping", None)
            if softcap is not None:
                logits = mx.tanh(logits / softcap) * softcap
            return logits
    return model(token_ids)[:, resp_start - 1 : -1, :]


def _encode_pair(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    max_seq_len: int = 512,
) -> tuple[mx.array, int]:
    """Encode a chat turn into `(token_ids [1, T], response_start_idx)`.

    Constructs `full = prefix + assistant_response + turn_eot` from the exact generation prompt
    so training and inference prefixes AND turn terminators match across Qwen3.6, Gemma-4, and Llama.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        prefix_str = format_chat_prompt(tokenizer, system_prompt, user_prompt)
        eot = _assistant_turn_suffix(tokenizer)
        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        resp_ids = tokenizer.encode(assistant_response + eot, add_special_tokens=False)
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
    """Return `(mean_nll_on_response, response_logits [1, L, V])` with sliced `lm_head`."""
    resp_logits = _forward_sliced_logits(model, token_ids, resp_start)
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
    if adapter_on:
        handle.refresh_cache()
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


@mx.compile
def _sdft_collapsed_loss(
    student_logits: mx.array,
    targets: mx.array,
    comb_log_q: mx.array,
    ce_weight: float,
    kl_scale: float,
) -> mx.array:
    ce = nn.losses.cross_entropy(student_logits, targets, reduction="mean")
    if kl_scale <= 0.0:
        return ce_weight * ce
    log_p = nn.log_softmax(student_logits.astype(mx.float32), axis=-1)
    kl_comb = mx.mean(mx.sum(mx.exp(log_p) * (log_p - comb_log_q.astype(mx.float32)), axis=-1))
    return ce_weight * ce + kl_scale * kl_comb


def _run_sdft_fast_qwen35(
    handle: PorTALHandle,
    tokenizer: Any,
    examples: list[TrainingExample],
    *,
    minimal_system_prompt: str,
    mode: str,
    steps: int,
    lr: float,
    kl_weight: float,
    max_kl_gate: float,
    max_seq_len: int,
    start_idx: int,
    backup: list[tuple[str, mx.array]],
    t0: float,
    cancel: threading.Event | None = None,
) -> ConsolidationMetrics:
    """Fast path for Qwen3.5/3.6: batched frozen-prefix + collapsed KL + zero-ckpt Metal GDN."""
    from imprint.portal_mlx import get_model_layers

    layers = get_model_layers(handle.model)
    adapted_layer_idxs = sorted({sp.layer_idx for sp in handle.specs})

    s_seqs: list[list[int]] = []
    s_starts: list[int] = []
    targets_list: list[mx.array] = []
    t_seqs: list[list[int]] = []
    t_starts: list[int] = []
    t_map: list[int] = []
    for i, ex in enumerate(examples):
        ids, rs = _encode_pair(
            tokenizer, minimal_system_prompt, ex.prompt, ex.preferred_response, max_seq_len
        )
        s_seqs.append(ids[0].tolist())
        s_starts.append(rs)
        targets_list.append(ids[:, rs:])
        if ex.style_hint.strip():
            t_sys = f"{minimal_system_prompt}\nFollow these preferences strictly: {ex.style_hint}"
            t_ids, t_rs = _encode_pair(tokenizer, t_sys, ex.prompt, ex.preferred_response, max_seq_len)
            if (t_ids.shape[1] - t_rs) == (ids.shape[1] - rs):
                t_seqs.append(t_ids[0].tolist())
                t_starts.append(t_rs)
                t_map.append(i)

    handle.gate(False)
    handle.model.eval()
    _verify_qwen35_prefix_parity(
        handle.model, mx.array([s_seqs[0]], dtype=mx.int32), start_idx, s_starts[0]
    )

    h_student = forward_qwen35_prefix_batched(handle.model, s_seqs, start_idx, batch_size=12)
    b_logits_list = forward_qwen35_tail_logits_batched(
        handle.model, h_student, s_starts, start_idx, batch_size=12, out_dtype=mx.bfloat16
    )
    t_logits_list: list[mx.array | None] = [None] * len(s_seqs)
    if t_seqs:
        h_teacher = forward_qwen35_prefix_batched(handle.model, t_seqs, start_idx, batch_size=12)
        t_out = forward_qwen35_tail_logits_batched(
            handle.model, h_teacher, t_starts, start_idx, batch_size=12, out_dtype=mx.bfloat16
        )
        for ti_pos, orig_i in enumerate(t_map):
            t_logits_list[orig_i] = t_out[ti_pos]

    # Precompute log_qb and algebraically collapsed comb_log_q = (0.35*log_qt + kl_w*log_qb)/(0.35+kl_w)
    log_qb_list: list[mx.array] = []
    comb_items: list[tuple[mx.array, int, mx.array, mx.array, float, float]] = []
    for h_in, rs, tgt, b_l, t_l in zip(h_student, s_starts, targets_list, b_logits_list, t_logits_list):
        log_qb = nn.log_softmax(b_l.astype(mx.float32), axis=-1)
        if t_l is not None:
            log_qt = nn.log_softmax(t_l.astype(mx.float32), axis=-1)
            kl_scale = 0.35 + kl_weight
            comb_q = ((0.35 * log_qt + kl_weight * log_qb) / max(kl_scale, 1e-8)).astype(mx.bfloat16)
            ce_w = 0.65
        else:
            kl_scale = kl_weight
            comb_q = log_qb.astype(mx.bfloat16)
            ce_w = 1.0
        log_qb_bf = log_qb.astype(mx.bfloat16)
        mx.eval(log_qb_bf, comb_q)
        log_qb_list.append(log_qb_bf)
        comb_items.append((h_in, rs, tgt, comb_q, ce_w, kl_scale))

    def _eval_fast_suffix() -> tuple[float, float]:
        handle.gate(True)
        handle.model.eval()
        handle.refresh_cache(inference_dtype=mx.bfloat16 if h_student[0].dtype == mx.bfloat16 else None)
        adapted_list = forward_qwen35_tail_logits_batched(
            handle.model, h_student, s_starts, start_idx, batch_size=12, out_dtype=mx.bfloat16
        )
        nlls_e: list[float] = []
        kls_e: list[float] = []
        for al, log_qb_bf, tgt in zip(adapted_list, log_qb_list, targets_list):
            ce = nn.losses.cross_entropy(al, tgt, reduction="mean")
            lp = nn.log_softmax(al.astype(mx.float32), axis=-1)
            kl = mx.mean(mx.sum(mx.exp(lp) * (lp - log_qb_bf.astype(mx.float32)), axis=-1))
            mx.eval(ce, kl)
            nlls_e.append(float(ce.item()))
            kls_e.append(float(kl.item()))
        return float(np.mean(nlls_e)), float(np.mean(kls_e))

    nll_before, _ = _eval_fast_suffix()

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
    slot_dtype = mx.bfloat16 if h_student[0].dtype == mx.bfloat16 else None

    def loss_fn(
        adapter_mod: Any,
        h_in: mx.array,
        rs: int,
        tgt: mx.array,
        comb_q: mx.array,
        ce_w: float,
        kl_scale: float,
    ) -> mx.array:
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots(dtype=slot_dtype))
        s_logits = _forward_qwen35_tail(handle.model, h_in, start_idx, rs)
        return _sdft_collapsed_loss(s_logits, tgt, comb_q, ce_w, kl_scale)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    loss_curve: list[float] = []
    visited: set[int] = set()
    try:
        with fast_gated_delta_context():
            try:
                for idx in adapted_layer_idxs:
                    layers[idx].train()
                for step in range(steps):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("SDFT consolidation cancelled.")
                    ex_idx = step % len(comb_items)
                    visited.add(ex_idx)
                    h_in, rs, tgt, comb_q, ce_w, kl_scale = comb_items[ex_idx]
                    loss, grads = loss_and_grad(
                        handle.adapter, h_in, rs, tgt, comb_q, ce_w, kl_scale
                    )
                    grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                    optimizer.update(handle.adapter, grads)
                    mx.eval(handle.adapter.parameters(), optimizer.state, loss)
                    loss_curve.append(float(loss.item()))
            finally:
                handle.model.eval()
        nll_after, kl_drift = _eval_fast_suffix()
    except BaseException:
        handle.adapter.load_weights(backup, strict=False)
        handle.refresh_cache()
        raise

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

    return ConsolidationMetrics(
        steps=steps,
        nll_before=nll_before,
        nll_after=nll_after,
        kl_drift=kl_drift,
        eval_gate_passed=eval_gate_passed,
        promoted=promoted,
        wall_seconds=time.perf_counter() - t0,
        loss_curve=loss_curve,
        visited_indices=tuple(sorted(visited)),
    )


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
    cancel: threading.Event | None = None,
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
    cache_ref_logits = len(examples) <= _MAX_CACHED_SDFT_EXAMPLES

    adapted_sorted = sorted({sp.layer_idx for sp in handle.specs})
    start_idx = min(adapted_sorted) if adapted_sorted else 0
    if cache_ref_logits and _supports_qwen35_prefix_cache(handle.model):
        return _run_sdft_fast_qwen35(
            handle,
            tokenizer,
            examples,
            minimal_system_prompt=minimal_system_prompt,
            mode=mode,
            steps=steps,
            lr=lr,
            kl_weight=kl_weight,
            max_kl_gate=max_kl_gate,
            max_seq_len=max_seq_len,
            start_idx=start_idx,
            backup=backup,
            t0=t0,
            cancel=cancel,
        )

    # Pre-encode examples; cache ref logits in bfloat16 for small sets or compute on-the-fly for large sets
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
    slot_dtype = _infer_model_dtype(handle.model)

    def loss_fn(adapter_mod: Any, ids: mx.array, resp_start: int, base_logits: mx.array, teacher_logits: mx.array | None) -> mx.array:
        # Force fresh materialization inside autograd graph
        handle.gate(True)
        slots = (
            adapter_mod.materialize_slots(dtype=slot_dtype)
            if slot_dtype is not None
            else adapter_mod.materialize_slots()
        )
        handle.set_training_slots(slots)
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
        with fast_gated_delta_context():
            try:
                for idx in adapted_layer_idxs:
                    layers[idx].train()

                for step in range(steps):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("SDFT consolidation cancelled.")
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
    return fast_topk_kl_divergence(student_logits, t_idx, t_probs, t_log_probs)


def _extract_topk_from_logprobs(
    step_lp: mx.array, topk: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Extract top-k indices on native dtype with exact float32 logsumexp renormalization."""
    t_idx = mx.argpartition(-step_lp, kth=topk - 1, axis=-1)[..., :topk]
    lse = mx.logsumexp(step_lp.astype(mx.float32), axis=-1, keepdims=True)
    t_lpk = mx.take_along_axis(step_lp, t_idx, axis=-1).astype(mx.float32) - lse
    t_pk = mx.exp(t_lpk)
    return t_idx, t_pk.astype(mx.float16), t_lpk.astype(mx.float16)


def _generate_teacher_with_topk(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    t_prefixes: list[list[int]],
    *,
    max_tokens: int,
    teacher_topk: int,
    batch_size: int,
) -> tuple[list[list[int]], list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None]:
    """Continuous-batching teacher generation with shared-prefix caching and zero-pass top-k logprobs.

    Returns `(replies, topk_tuples)` where `topk_tuples` is `None` if the model/batch settings
    require falling back to the explicit teacher forward pass (e.g. `batch_size <= 1` or
    `teacher_topk <= 0` or `vocab <= teacher_topk`).
    """
    if batch_size <= 1 or len(t_prefixes) <= 1 or teacher_topk <= 0:
        return (
            _generate_teacher_replies(
                model, tokenizer, t_prefixes, max_tokens=max_tokens, batch_size=batch_size
            ),
            None,
        )

    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    eos = sorted(tokenizer.eos_token_ids)
    sampler = make_sampler(temp=0.0)

    # Deduplicate shared teacher system prompts by prefilling their prefix KV/SSM cache once
    sys_groups: dict[str, list[int]] = {}
    for i, (sp, _) in enumerate(pairs):
        sys_groups.setdefault(sp, []).append(i)

    shared_sys_caches: dict[str, tuple[list[int], list[Any]]] = {}
    can_prefix_cache = hasattr(model, "layers") or hasattr(model, "language_model")
    if can_prefix_cache:
        for sp, idxs in sys_groups.items():
            if len(idxs) < 2:
                continue
            probe = format_chat_prompt(tokenizer, sp, "IMPRINT_PREFIX_BOUNDARY_999")
            if "IMPRINT_PREFIX_BOUNDARY_999" not in probe:
                continue
            head_str = probe.split("IMPRINT_PREFIX_BOUNDARY_999")[0]
            head_ids = (
                tokenizer.encode(head_str, add_special_tokens=False)
                if hasattr(tokenizer, "apply_chat_template")
                else tokenizer.encode(head_str)
            )
            if len(head_ids) < 16:
                continue
            try:
                c = make_prompt_cache(model)
                _ = model(mx.array([head_ids]), cache=c)
                mx.eval([x.state for x in c])
                shared_sys_caches[sp] = (head_ids, c)
            except Exception:
                shared_sys_caches.clear()
                break

    prompts_in: list[list[int]] = []
    caches_in: list[list[Any] | None] = []
    for i, (sp, _) in enumerate(pairs):
        full_ids = t_prefixes[i]
        if sp in shared_sys_caches:
            head_ids, base_c = shared_sys_caches[sp]
            if len(full_ids) > len(head_ids) and full_ids[: len(head_ids)] == head_ids:
                prompts_in.append(full_ids[len(head_ids) :])
                caches_in.append(copy.deepcopy(base_c))
                continue
        prompts_in.append(full_ids)
        caches_in.append(None)

    order = sorted(range(len(prompts_in)), key=lambda i: len(prompts_in[i]))
    comp_bs = min(max(batch_size, 32), len(order))
    pref_bs = min(max(batch_size, 16), len(order))
    gen = BatchGenerator(
        model,
        max_tokens=max_tokens,
        stop_tokens=[[t] for t in eos] if eos else None,
        sampler=sampler,
        prefill_batch_size=pref_bs,
        completion_batch_size=comp_bs,
    )
    try:
        uids = gen.insert(
            [prompts_in[i] for i in order],
            [max_tokens] * len(order),
            caches=[caches_in[i] for i in order] if any(c is not None for c in caches_in) else None,
        )
        tok_lists: dict[int, list[int]] = {u: [] for u in uids}
        idx_lists: dict[int, list[np.ndarray]] = {u: [] for u in uids}
        pk_lists: dict[int, list[np.ndarray]] = {u: [] for u in uids}
        lpk_lists: dict[int, list[np.ndarray]] = {u: [] for u in uids}
        captured_topk = True
        pending: tuple[list[int], list[int], mx.array, mx.array, mx.array] | None = None

        while responses := gen.next_generated():
            if captured_topk and all(
                r.logprobs is not None and int(r.logprobs.shape[-1]) > teacher_topk
                for r in responses
            ):
                step_lp = mx.stack([r.logprobs for r in responses], axis=0)
                ti, tp, tlp = _extract_topk_from_logprobs(step_lp, teacher_topk)
                mx.async_eval(ti, tp, tlp)
                if pending is not None:
                    pu, pt, pi, pp, plp = pending
                    i_np = np.array(pi, dtype=np.int32)
                    p_np = np.array(pp, dtype=np.float16)
                    lp_np = np.array(plp, dtype=np.float16)
                    for j, (u, tok) in enumerate(zip(pu, pt)):
                        tok_lists[u].append(tok)
                        idx_lists[u].append(i_np[j])
                        pk_lists[u].append(p_np[j])
                        lpk_lists[u].append(lp_np[j])
                pending = (
                    [r.uid for r in responses],
                    [int(r.token) for r in responses],
                    ti,
                    tp,
                    tlp,
                )
            else:
                if pending is not None:
                    pu, pt, _, _, _ = pending
                    for u, tok in zip(pu, pt):
                        tok_lists[u].append(tok)
                    pending = None
                captured_topk = False
                for r in responses:
                    tok_lists[r.uid].append(int(r.token))

        if pending is not None:
            pu, pt, pi, pp, plp = pending
            i_np = np.array(pi, dtype=np.int32)
            p_np = np.array(pp, dtype=np.float16)
            lp_np = np.array(plp, dtype=np.float16)
            for j, (u, tok) in enumerate(zip(pu, pt)):
                tok_lists[u].append(tok)
                idx_lists[u].append(i_np[j])
                pk_lists[u].append(p_np[j])
                lpk_lists[u].append(lp_np[j])
    finally:
        gen.close()

    replies_out: list[list[int]] = [[] for _ in t_prefixes]
    topk_out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = (
        [None] * len(t_prefixes) if captured_topk else None  # type: ignore[list-item]
    )
    for sorted_pos, orig_idx in enumerate(order):
        uid = uids[sorted_pos]
        seq = tok_lists[uid]
        if not seq:
            captured_topk = False
            topk_out = None
            if eos:
                seq = [eos[0]]
        replies_out[orig_idx] = seq
        if topk_out is not None:
            topk_out[orig_idx] = (
                np.stack(idx_lists[uid], axis=0),
                np.stack(pk_lists[uid], axis=0),
                np.stack(lpk_lists[uid], axis=0),
            )
    return replies_out, topk_out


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
    replies, inline_topk = _generate_teacher_with_topk(
        handle.model,
        tokenizer,
        pairs,
        t_prefixes,
        max_tokens=max_tokens,
        teacher_topk=teacher_topk,
        batch_size=gen_batch_size,
    )
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    items = []
    arrays: dict[str, np.ndarray] = {}
    s_ids_list: list[list[int]] = []
    s_start_list: list[int] = []
    if inline_topk is not None:
        for i, (s_prefix, reply, (idx_np, pk_np, lpk_np)) in enumerate(
            zip(s_prefixes, replies, inline_topk)
        ):
            s_ids = s_prefix + reply
            s_start = len(s_prefix)
            items.append(
                DistillationCacheItem(
                    s_ids=s_ids,
                    s_start=s_start,
                    t_idx=idx_np,
                    t_pk=pk_np.astype(np.float32),
                    t_lpk=lpk_np.astype(np.float32),
                    is_anchor=is_anchor,
                )
            )
            if cache_path is not None:
                arrays[f"idx_{i}"] = idx_np
                arrays[f"pk_{i}"] = pk_np.astype(np.float16)
                arrays[f"lpk_{i}"] = lpk_np.astype(np.float16)
                s_ids_list.append(s_ids)
                s_start_list.append(s_start)
        t_teacher_fwd = 0.0
    else:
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
    if not prepared:
        return 0.0
    handle.gate(True)
    handle.model.eval()
    infer_dtype = (
        mx.bfloat16
        if (use_prefix_cache and prepared[0][0].dtype == mx.bfloat16)
        else _infer_model_dtype(handle.model)
    )
    handle.refresh_cache(inference_dtype=infer_dtype)
    kls: list[float] = []
    if use_prefix_cache:
        s_logits_list = forward_qwen35_tail_logits_batched(
            handle.model,
            [p[0] for p in prepared],
            [p[1] for p in prepared],
            start_idx,
            batch_size=12,
            out_dtype=None,
        )
        for s_logits, (_, _, target, _) in zip(s_logits_list, prepared):
            kl = (
                _topk_kl_divergence(s_logits, *target)
                if isinstance(target, tuple)
                else _kl_divergence(target, s_logits)
            )
            mx.eval(kl)
            kls.append(float(kl.item()))
        return float(np.mean(kls))

    for s_input, s_start, target, _ in prepared:
        s_logits = _forward_sliced_logits(handle.model, s_input, s_start)
        kl = (
            _topk_kl_divergence(s_logits, *target)
            if isinstance(target, tuple)
            else _kl_divergence(target, s_logits)
        )
        mx.eval(kl)
        kls.append(float(kl.item()))
    return float(np.mean(kls))


def _tree_add(a: Any, b: Any) -> Any:
    if isinstance(a, dict):
        return {k: _tree_add(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [_tree_add(x, y) for x, y in zip(a, b)]
    if isinstance(a, tuple):
        return tuple(_tree_add(x, y) for x, y in zip(a, b))
    return a + b


def _tree_scale(a: Any, scale: float) -> Any:
    if isinstance(a, dict):
        return {k: _tree_scale(v, scale) for k, v in a.items()}
    if isinstance(a, list):
        return [_tree_scale(x, scale) for x in a]
    if isinstance(a, tuple):
        return tuple(_tree_scale(x, scale) for x in a)
    return a * scale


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
    grad_accum: int = 1,
    cancel: threading.Event | None = None,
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
    use_prefix_cache = cache_frozen_prefix and _supports_qwen35_prefix_cache(handle.model)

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
    if use_prefix_cache:
        h_all = forward_qwen35_prefix_batched(
            handle.model, [it.s_ids for it in all_items], start_idx, batch_size=16
        )
        cached = []
        for it, h_in in zip(all_items, h_all):
            if it.t_idx is not None and it.t_pk is not None and it.t_lpk is not None:
                target: mx.array | tuple[mx.array, mx.array, mx.array] = (
                    mx.array(it.t_idx[None], dtype=mx.int32),
                    mx.array(it.t_pk[None], dtype=mx.float32),
                    mx.array(it.t_lpk[None], dtype=mx.float32),
                )
            elif it.full_logits is not None:
                target = it.full_logits
            else:
                raise ValueError("DistillationCacheItem has neither top-k arrays nor full_logits")
            cached.append((h_in, it.s_start, target, it.is_anchor))
    else:
        cached = [
            _prepare_cached_item(
                handle.model, it, use_prefix_cache=False, start_idx=start_idx
            )
            for it in all_items
        ]
    t_prefix = time.perf_counter() - t0

    if val_items and use_prefix_cache:
        h_val = forward_qwen35_prefix_batched(
            handle.model, [it.s_ids for it in val_items], start_idx, batch_size=16
        )
        val_prepared = []
        for it, h_in in zip(val_items, h_val):
            if it.t_idx is not None and it.t_pk is not None and it.t_lpk is not None:
                v_tgt: mx.array | tuple[mx.array, mx.array, mx.array] = (
                    mx.array(it.t_idx[None], dtype=mx.int32),
                    mx.array(it.t_pk[None], dtype=mx.float32),
                    mx.array(it.t_lpk[None], dtype=mx.float32),
                )
            elif it.full_logits is not None:
                v_tgt = it.full_logits
            else:
                raise ValueError("DistillationCacheItem has neither top-k arrays nor full_logits")
            val_prepared.append((h_in, it.s_start, v_tgt, it.is_anchor))
    else:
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
    accum = max(1, int(grad_accum))
    opt_steps = max(1, (steps + accum - 1) // accum)
    cur_lr = float(lr)
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(cur_lr, opt_steps, cur_lr * 0.1), weight_decay=0.01
    )
    slot_dtype = (
        mx.bfloat16
        if (use_prefix_cache and cached[0][0].dtype == mx.bfloat16)
        else _infer_model_dtype(handle.model)
    )

    def loss_fn(
        adapter_mod: Any,
        s_input: mx.array,
        s_start: int,
        target: mx.array | tuple[mx.array, mx.array, mx.array],
    ) -> mx.array:
        handle.gate(True)
        slots = (
            adapter_mod.materialize_slots(dtype=slot_dtype)
            if slot_dtype is not None
            else adapter_mod.materialize_slots()
        )
        handle.set_training_slots(slots)
        if use_prefix_cache:
            s_logits = _forward_qwen35_tail(handle.model, s_input, start_idx, s_start)
        else:
            s_logits = _forward_sliced_logits(handle.model, s_input, s_start)
        if isinstance(target, tuple):
            return _topk_kl_divergence(s_logits, *target)
        return _kl_divergence(target, s_logits)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    order: list[int] = []
    curve: list[float] = []
    teacher_curve: list[float] = []
    safe_ckpt = _snapshot_adapter(handle)
    ema_loss: float | None = None
    accum_grads: Any = None
    accum_count = 0
    opt_updates = 0
    t1 = time.perf_counter()
    try:
        with fast_gated_delta_context():
            try:
                for idx in adapted:
                    layers[idx].train()
                for step in range(steps):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Distillation training cancelled.")
                    if not order:
                        order = list(rng.permutation(len(cached)))
                    s_input, s_start, target, anchor_flag = cached[order.pop()]
                    loss, grads = loss_and_grad(handle.adapter, s_input, s_start, target)
                    mx.eval(loss)
                    val = float(loss.item())

                    # Divergence / NaN guard: restore last clean checkpoint & halve LR on explosion
                    if not np.isfinite(val) or (
                        ema_loss is not None and val > max(8.0, 5.0 * ema_loss)
                    ):
                        handle.adapter.load_weights(safe_ckpt, strict=False)
                        accum_grads = None
                        accum_count = 0
                        cur_lr = max(cur_lr * 0.5, 1e-5)
                        rem_updates = max(1, opt_steps - opt_updates)
                        optimizer = optim.AdamW(
                            learning_rate=optim.cosine_decay(cur_lr, rem_updates, cur_lr * 0.1),
                            weight_decay=0.01,
                        )
                        continue

                    if ema_loss is None:
                        ema_loss = val
                    else:
                        ema_loss = 0.85 * ema_loss + 0.15 * val

                    accum_grads = grads if accum_grads is None else _tree_add(accum_grads, grads)
                    # Evaluate accumulated gradients immediately so prior micro-step graphs release memory
                    mx.eval(accum_grads)
                    accum_count += 1
                    curve.append(val)
                    if not anchor_flag:
                        teacher_curve.append(val)

                    if accum_count >= accum or step == steps - 1:
                        if accum_count > 1:
                            accum_grads = _tree_scale(accum_grads, 1.0 / float(accum_count))
                        clipped, _ = optim.clip_grad_norm(accum_grads, max_norm=1.0)
                        optimizer.update(handle.adapter, clipped)
                        mx.eval(handle.adapter.parameters(), optimizer.state)
                        accum_grads = None
                        accum_count = 0
                        opt_updates += 1
                        if opt_updates % 4 == 0:
                            safe_ckpt = _snapshot_adapter(handle)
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
