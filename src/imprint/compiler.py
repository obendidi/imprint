"""Cartridge compiler, multi-turn chat formatting, specimen cards, and inference guards.

Handles candidate-isolated `.soul` cartridge compilation (`fast` L8 MLP and `deep` L24-attn +
router bias + QA anchors), Gemma-4 control-token logit masking, and online 3x n-gram loop breaking.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx

from imprint.cartridge import write_portal_cartridge
from imprint.contracts import (
    SPECIMEN_PROMPTS,
    Artifact,
    CompileSpec,
    make_error,
)
from imprint.corpus import FOUNDER_VOICE_TRAIN, QA_ANCHOR_PROMPTS, TrainingExample
from imprint.platonic import resolve_gemma4_control_token_ids
from imprint.portal_mlx import (
    PorTALHandle,
    attach_portal_to_mlx_model,
    export_adapter_to_portal_payload,
    get_model_layers,
    reattach_portal_handle,
)
from imprint.sdft import (
    _infer_model_dtype,
    precompute_distillation_cache,
    run_sdft_consolidation,
    train_from_distillation_cache,
)

DEFAULT_MINIMAL_SYSTEM = "Reply to the user."
MAX_COMPILE_KL_DRIFT = 2.5


def _build_example_distill_pairs(
    examples: Sequence[tuple[str, str]],
    train_prompts: Sequence[str],
    *,
    teacher_prompt: str = "",
    minimal_system_prompt: str = DEFAULT_MINIMAL_SYSTEM,
    max_examples_per_prompt: int = 8,
    shared_draws: int = 4,
    seed: int = 0,
) -> list[tuple[str, str]]:
    """Build non-reciting example-conditioned `(teacher_system, prompt)` pairs for deep distillation."""
    replies = [r.strip() for _, r in examples if r.strip()]
    if not replies:
        return []
    extra_hint = teacher_prompt.strip()
    k = min(max_examples_per_prompt, len(replies))
    n_pools = 1 if len(replies) <= k else max(1, min(shared_draws, len(train_prompts)))
    rng = random.Random(seed)
    sys_pool: list[str] = []
    for _ in range(n_pools):
        sample = replies if len(replies) <= k else rng.sample(replies, k)
        joined = "\n".join(f"- {line}" for line in sample)
        header = f"{minimal_system_prompt}\n\n{extra_hint}" if extra_hint else minimal_system_prompt
        sys_pool.append(
            f"{header}\n\nYou speak in the same voice as these lines you have said:\n{joined}\n\n"
            "Answer the message in your own words and in this voice. Do not quote these lines."
        )
    return [(sys_pool[i % len(sys_pool)], msg) for i, msg in enumerate(train_prompts)]


def format_chat_messages(tokenizer: Any, messages: Sequence[tuple[str, str]]) -> str:
    """Format multi-turn `(role, content)` messages for chat generation (mapping `developer` -> `system`)."""
    chat: list[dict[str, str]] = []
    for role, content in messages:
        mapped = "system" if role == "developer" else role
        if mapped not in ("system", "user", "assistant"):
            mapped = "user"
        chat.append({"role": mapped, "content": content})
    if not chat:
        chat.append({"role": "user", "content": ""})

    if hasattr(tokenizer, "apply_chat_template"):
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return str(tokenizer.apply_chat_template(chat, **kwargs))
            except TypeError:
                continue

    lines: list[str] = []
    for m in chat:
        tag = m["role"].capitalize()
        lines.append(f"{tag}: {m['content']}")
    lines.append("Assistant:")
    return "\n".join(lines) + " "


def make_control_token_logits_processor(tokenizer: Any) -> Any | None:
    """Mask Gemma-4 `<|think|>` / `<|channel>` / `<channel|>` tokens when thinking is disabled."""
    ctrl_ids = resolve_gemma4_control_token_ids(tokenizer)
    if not ctrl_ids:
        return None
    bias_cache: dict[tuple[int, Any], mx.array] = {}

    def _mask_control_tokens(_tokens: Any, logits: mx.array) -> mx.array:
        vocab = int(logits.shape[-1])
        key = (vocab, logits.dtype)
        bias = bias_cache.get(key)
        if bias is None:
            valid = [tid for tid in ctrl_ids if 0 <= tid < vocab]
            if not valid:
                return logits
            arr = mx.zeros((vocab,), dtype=mx.float32)
            for tid in valid:
                arr[tid] = -1e9
            bias = arr.astype(logits.dtype)
            mx.eval(bias)
            bias_cache[key] = bias
        return logits + bias

    return _mask_control_tokens


class OnlineLoopBreaker:
    """Detect consecutive n-gram repetition during streaming generation."""

    def __init__(self, *, ngram: int = 12, repeats: int = 3) -> None:
        self.ngram = max(2, ngram)
        self.repeats = max(2, repeats)
        self._tokens: list[int] = []

    def push(self, token_id: int) -> bool:
        """Record `token_id` and return `True` if a consecutive repetition loop is detected."""
        self._tokens.append(int(token_id))
        need = self.ngram * self.repeats
        if len(self._tokens) < need:
            return False
        tail = self._tokens[-self.ngram :]
        for k in range(2, self.repeats + 1):
            chunk = self._tokens[-k * self.ngram : -(k - 1) * self.ngram]
            if chunk != tail:
                return False
        return True


def render_specimen_card(
    *,
    base_model: str,
    soul_label: str,
    pairs: Sequence[tuple[str, str, str]],
) -> str:
    """Render a compact Markdown specimen card comparing base vs soul replies (zero training text)."""
    lines = [
        f"# Specimen Card: {soul_label}",
        "",
        f"- **Base model:** `{base_model}`",
        f"- **Specimen prompts:** {len(pairs)}",
        "",
    ]
    for i, (prompt, base_reply, soul_reply) in enumerate(pairs, start=1):
        lines.extend(
            [
                f"## {i}. {prompt}",
                "",
                f"- **base:** {base_reply.strip() or '(empty)'}",
                f"- **{soul_label}:** {soul_reply.strip() or '(empty)'}",
                "",
            ]
        )
    text = "\n".join(lines).strip() + "\n"
    raw = text.encode("utf-8")
    if len(raw) > 60_000:
        text = raw[:60_000].decode("utf-8", errors="ignore").rstrip() + "\n"
    return text


def _generate_greedy_reply(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    max_tokens: int = 128,
    cancel: threading.Event | None = None,
) -> str:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    ctrl_proc = make_control_token_logits_processor(tokenizer)
    processors = [ctrl_proc] if ctrl_proc is not None else None
    breaker = OnlineLoopBreaker()
    chunks: list[str] = []
    for resp in mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt=prompt_text,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),
        logits_processors=processors,
    ):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Specimen generation cancelled.")
        chunks.append(resp.text)
        if breaker.push(int(resp.token)):
            break
    return "".join(chunks).strip()


def compile_portal_cartridge(
    model: Any,
    tokenizer: Any,
    active_handle: PorTALHandle,
    req: CompileSpec,
    dest: Path,
    cancel: threading.Event,
    *,
    minimal_system_prompt: str = DEFAULT_MINIMAL_SYSTEM,
) -> Artifact:
    """Compile an immutable v1 `.soul` cartridge in complete isolation from `active_handle`.

    Restores `active_handle`'s exact wrappers, weights, enabled flag, and router-bias flag in
    `finally` regardless of success, failure, or cooperative cancellation.
    """
    if cancel.is_set():
        raise InterruptedError("Cartridge compilation cancelled before start.")
    if req.recipe not in ("fast", "deep"):
        raise make_error("invalid_request", f"Unsupported compile recipe {req.recipe!r}; expected 'fast' or 'deep'.")
    if not req.examples and not req.teacher_prompt.strip():
        raise make_error(
            "invalid_request",
            "CompileSpec requires either example replies (`examples`) or a `teacher_prompt`.",
        )

    layers = get_model_layers(model)
    n_total = len(layers)
    if req.recipe == "deep":
        last_n = min(24, n_total)
        rank = 16
        alpha = 16.0
        canonical_dim = 256
        include_attn = True
        use_router_bias = True
    else:
        last_n = min(8, n_total)
        rank = 8
        alpha = 8.0
        canonical_dim = 128
        include_attn = False
        use_router_bias = False

    prev_enabled = active_handle.enabled
    prev_router = active_handle.use_router_bias
    candidate: PorTALHandle | None = None
    try:
        candidate = attach_portal_to_mlx_model(
            model,
            last_n_layers=last_n,
            rank=rank,
            latent_dim=256,
            hidden_dim=256,
            canonical_dim=canonical_dim,
            alpha=alpha,
            use_router_bias=use_router_bias,
            include_attn=include_attn,
        )
        if req.examples and req.recipe == "fast":
            examples = [
                TrainingExample(
                    prompt=p,
                    preferred_response=r,
                    style_hint=req.teacher_prompt.strip(),
                )
                for p, r in req.examples
            ]
            metrics = run_sdft_consolidation(
                candidate,
                tokenizer,
                examples,
                minimal_system_prompt=minimal_system_prompt,
                mode="source",
                steps=req.steps,
                lr=req.lr,
                kl_weight=req.kl_weight,
                max_kl_gate=MAX_COMPILE_KL_DRIFT,
                cancel=cancel,
            )
            if not metrics.promoted:
                raise make_error(
                    "training_rejected",
                    f"Training was rolled back by the eval gate (NLL {metrics.nll_before:.2f} -> "
                    f"{metrics.nll_after:.2f}, KL drift {metrics.kl_drift:.2f}, limit {MAX_COMPILE_KL_DRIFT}). "
                    "No soul was written. Add more example replies or lower the learning rate.",
                )
        else:
            train_prompts = list(req.train_prompts) or [ex.prompt for ex in FOUNDER_VOICE_TRAIN]
            if req.examples:
                pairs = _build_example_distill_pairs(
                    req.examples,
                    train_prompts,
                    teacher_prompt=req.teacher_prompt,
                    minimal_system_prompt=minimal_system_prompt,
                )
                if not pairs:
                    raise make_error(
                        "invalid_request",
                        "CompileSpec requires at least one non-empty example reply or `teacher_prompt`.",
                    )
            else:
                pairs = [(req.teacher_prompt.strip(), msg) for msg in train_prompts]
            train_items, _, _ = precompute_distillation_cache(
                candidate,
                tokenizer,
                pairs,
                student_system_prompt=minimal_system_prompt,
                max_tokens=140,
                teacher_topk=256,
                gen_batch_size=min(16, max(1, len(pairs))),
                model_id=req.base.model_id,
            )
            if cancel.is_set():
                raise InterruptedError("Cartridge compilation cancelled after teacher cache.")
            anchor_items = None
            if req.recipe == "deep":
                anchor_pairs = [(minimal_system_prompt, q) for q in QA_ANCHOR_PROMPTS]
                anchor_items, _, _ = precompute_distillation_cache(
                    candidate,
                    tokenizer,
                    anchor_pairs,
                    student_system_prompt=minimal_system_prompt,
                    max_tokens=80,
                    teacher_topk=256,
                    gen_batch_size=min(8, len(anchor_pairs)),
                    is_anchor=True,
                    model_id=req.base.model_id,
                )
            train_from_distillation_cache(
                candidate,
                train_items,
                anchor_items=anchor_items,
                steps=req.steps,
                lr=req.lr,
                cache_frozen_prefix=True,
                grad_accum=4 if req.recipe == "deep" else 1,
                cancel=cancel,
            )

        if cancel.is_set():
            raise InterruptedError("Cartridge compilation cancelled before writing archive.")

        card_md: str | None = None
        if req.include_card:
            infer_dtype = _infer_model_dtype(model)
            card_pairs: list[tuple[str, str, str]] = []
            for prompt in SPECIMEN_PROMPTS:
                if cancel.is_set():
                    raise InterruptedError("Specimen card generation cancelled.")
                prompt_text = format_chat_messages(
                    tokenizer,
                    [("system", minimal_system_prompt), ("user", prompt)],
                )
                candidate.gate(False)
                base_r = _generate_greedy_reply(model, tokenizer, prompt_text, max_tokens=96, cancel=cancel)
                candidate.gate(True)
                candidate.refresh_cache(inference_dtype=infer_dtype)
                soul_r = _generate_greedy_reply(model, tokenizer, prompt_text, max_tokens=96, cancel=cancel)
                card_pairs.append((prompt, base_r, soul_r))
            card_md = render_specimen_card(
                base_model=req.base.model_id,
                soul_label=req.name,
                pairs=card_pairs,
            )

        portal_meta, weights = export_adapter_to_portal_payload(candidate.adapter)
        return write_portal_cartridge(
            dest,
            base=req.base,
            portal=portal_meta,
            weights=weights,
            card_md=card_md,
        )
    finally:
        reattach_portal_handle(active_handle)
        active_handle.use_router_bias = prev_router
        active_handle.gate(prev_enabled)
