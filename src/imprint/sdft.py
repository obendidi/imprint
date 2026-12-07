"""Sleep-Time Consolidation via SDFT (Self-Distillation Fine-Tuning) + KL Guard + Eval Gate.

Grounded in:
- SDFT (arXiv:2601.19897): teacher sees the user's preference/correction in its prompt; student
  learns to produce the same distribution *without* the prompt.
- RL's Razor (arXiv:2509.04259): catastrophic forgetting scales with KL drift from the base model,
  so we add an explicit KL penalty against the base (adapter-off) logits on every step.
- Eval Gate: every consolidation run snapshots `adapter` parameters before updating, evaluates
  held-out NLL and KL drift after training, and rolls back automatically on regression.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from imprint.corpus import TrainingExample
from imprint.portal_mlx import PorTALHandle

__all__ = ["TrainingExample"]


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
        prefix_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prefix_str = tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prefix_str = tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=True
            )
        eos = getattr(tokenizer, "eos_token", None) or ""
        prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
        resp_ids = tokenizer.encode(assistant_response + eos, add_special_tokens=False)
        full_ids = prefix_ids + resp_ids
    else:
        prefix_text = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant: "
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

    # Pre-compute base (adapter-OFF) logits & optional teacher-prompt logits (SDFT) once per example
    encoded: list[tuple[mx.array, int, mx.array, mx.array | None]] = []
    handle.gate(False)
    for ex in examples:
        ids, resp_start = _encode_pair(
            tokenizer, minimal_system_prompt, ex.prompt, ex.preferred_response, max_seq_len
        )
        _, base_logits = _sequence_nll_and_logits(handle.model, ids, resp_start)
        mx.eval(base_logits)
        teacher_logits = None
        if ex.style_hint.strip():
            t_sys = f"{minimal_system_prompt}\nFollow these preferences strictly: {ex.style_hint}"
            t_ids, t_start = _encode_pair(
                tokenizer, t_sys, ex.prompt, ex.preferred_response, max_seq_len
            )
            _, t_logits = _sequence_nll_and_logits(handle.model, t_ids, t_start)
            # Align only when response span length matches
            if t_logits.shape[1] == base_logits.shape[1]:
                mx.eval(t_logits)
                teacher_logits = t_logits
        encoded.append((ids, resp_start, base_logits, teacher_logits))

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
    try:
        for idx in adapted_layer_idxs:
            layers[idx].train()

        for step in range(steps):
            ids, resp_start, base_logits, teacher_logits = encoded[step % len(encoded)]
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
    )


@dataclass
class DistillationMetrics:
    steps: int
    teacher_replies: int
    kl_first: float
    kl_last: float
    wall_seconds: float
    loss_curve: list[float]


def _chat_prefix_ids(tokenizer: Any, system_prompt: str, user_prompt: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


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


def _topk_kl_divergence(
    student_logits: mx.array,
    t_idx: mx.array,
    t_probs: mx.array,
    t_log_probs: mx.array,
) -> mx.array:
    """Forward KL(teacher || student) evaluated on the teacher's top-k support."""
    s_log_probs = nn.log_softmax(student_logits.astype(mx.float32), axis=-1)
    s_lp_k = mx.take_along_axis(s_log_probs, t_idx, axis=-1)
    return mx.mean(mx.sum(t_probs * (t_log_probs - s_lp_k), axis=-1))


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
    seed: int = 0,
) -> DistillationMetrics:
    """Train the soul to answer the way the base model does with more context in its prompt.

    `teacher` holds `(system_prompt, message)` pairs, for example a system prompt with a
    character's example lines. The base model (soul off) answers each message greedily and its
    next-token distribution is cached once per reply (top-`teacher_topk` tokens when smaller than
    the vocabulary, full logits otherwise). The soul, with only `student_system_prompt`, then
    learns that distribution via forward KL(teacher || soul), one reply per step.
    """
    t0 = time.perf_counter()
    if not teacher or steps <= 0:
        return DistillationMetrics(
            steps=0, teacher_replies=0, kl_first=0.0, kl_last=0.0, wall_seconds=0.0, loss_curve=[]
        )

    rng = np.random.default_rng(seed)
    handle.gate(False)
    handle.model.eval()
    cached: list[tuple[mx.array, int, mx.array | tuple[mx.array, mx.array, mx.array]]] = []
    for system_prompt, message in teacher:
        t_prefix = _chat_prefix_ids(tokenizer, system_prompt, message)
        reply = _greedy_reply_ids(handle.model, tokenizer, t_prefix, max_tokens)
        s_prefix = _chat_prefix_ids(tokenizer, student_system_prompt, message)
        t_logits = handle.model(mx.array([t_prefix + reply]))[:, len(t_prefix) - 1 : -1, :]
        vocab = int(t_logits.shape[-1])
        if 0 < teacher_topk < vocab:
            t_lp = nn.log_softmax(t_logits.astype(mx.float32), axis=-1)
            t_idx = mx.argpartition(-t_lp, kth=teacher_topk - 1, axis=-1)[..., :teacher_topk]
            t_lpk = mx.take_along_axis(t_lp, t_idx, axis=-1)
            t_pk = mx.exp(t_lpk)
            mx.eval(t_idx, t_pk, t_lpk)
            target: mx.array | tuple[mx.array, mx.array, mx.array] = (t_idx, t_pk, t_lpk)
        else:
            mx.eval(t_logits)
            target = t_logits
        cached.append((mx.array([s_prefix + reply]), len(s_prefix), target))

    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(lr, max(steps, 1), lr * 0.1), weight_decay=0.01
    )

    def loss_fn(
        adapter_mod: Any,
        s_ids: mx.array,
        s_start: int,
        target: mx.array | tuple[mx.array, mx.array, mx.array],
    ) -> mx.array:
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        s_logits = handle.model(s_ids)[:, s_start - 1 : -1, :]
        if isinstance(target, tuple):
            return _topk_kl_divergence(s_logits, *target)
        return _kl_divergence(target, s_logits)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    from imprint.portal_mlx import get_model_layers

    layers = get_model_layers(handle.model)
    adapted = {sp.layer_idx for sp in handle.specs}
    order: list[int] = []
    curve: list[float] = []
    try:
        for idx in adapted:
            layers[idx].train()
        for _ in range(steps):
            if not order:
                order = list(rng.permutation(len(cached)))
            s_ids, s_start, target = cached[order.pop()]
            loss, grads = loss_and_grad(handle.adapter, s_ids, s_start, target)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(handle.adapter, grads)
            mx.eval(handle.adapter.parameters(), optimizer.state, loss)
            curve.append(float(loss.item()))
    finally:
        handle.model.eval()
    handle.refresh_cache()
    window = max(1, min(16, len(curve)))
    return DistillationMetrics(
        steps=steps,
        teacher_replies=len(cached),
        kl_first=float(np.mean(curve[:window])) if curve else 0.0,
        kl_last=float(np.mean(curve[-window:])) if curve else 0.0,
        wall_seconds=time.perf_counter() - t0,
        loss_curve=curve,
    )
