"""Distillation experiments on benchmarks/roleplay/originals.json (Roadmap item #1).

Builds and reuses a local teacher cache (teacher replies + top-K next-token distributions)
under `runs/distill_cache/` so multiple step counts, data sizes, and adapter sizes can be
compared apples-to-apples while tracking true end-to-end per-soul wall time (teacher
generation + teacher forward + frozen prefix cache + training).

Usage:
    uv run python scripts/lab_distill.py --name baseline
    uv run python scripts/lab_distill.py --name steps576 --steps 576
    uv run python scripts/lab_distill.py --name data192_steps576 --n-prompts 96 --steps 576
    uv run python scripts/lab_distill.py --name rank32_l16 --steps 576 --rank 32 --canonical-dim 256 --layers 16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
from mlx_lm.generate import batch_generate
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.sample_utils import make_sampler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import judge_roleplay  # noqa: E402
from bench_moe import gen_once  # noqa: E402
from bench_roleplay import (  # noqa: E402
    DISTILL_DRAWS,
    DISTILL_PROMPTS,
    LR,
    MAX_TOKENS,
    MODELS,
    N_PROMPT_EXAMPLES,
    SOUL_SYS,
    distill_sys,
    generic_qa,
    name_sys,
)

from imprint.corpus import GENERIC_QA  # noqa: E402
from imprint.judge import copied_share, loop_check  # noqa: E402
from imprint.portal_mlx import (  # noqa: E402
    BiasedRouterLinear,
    ImprintLinear,
    StopGradLayerWrapper,
    TargetSpec,
    _get_linear_dims,
    attach_portal_to_mlx_model,
    get_model_layers,
    unwrap_base_linear,
    unwrap_base_router,
)
from imprint.sdft import (  # noqa: E402
    TrainingExample,
    _chat_prefix_ids,
    _greedy_reply_ids,
    _topk_kl_divergence,
    evaluate_examples_nll_and_kl,
)

REPO_ROOT = SCRIPT_DIR.parent
ORIGINALS = REPO_ROOT / "benchmarks" / "roleplay" / "originals.json"
SAVED_BASELINE = REPO_ROOT / "docs" / "roleplay" / "generations_qwen36_originals_distill.json"
CACHE_DIR = REPO_ROOT / "runs" / "distill_cache"
OUT_DIR = REPO_ROOT / "runs" / "distill"
TOPK = 256

# 96 additional everyday prompts disjoint from DISTILL_PROMPTS (48) and eval_prompts (12).
EXTRA_DISTILL_PROMPTS = [
    "What do you think of people who collect old clocks?",
    "How do you tell when someone is trying to flatter you?",
    "Should I learn to play an instrument as an adult?",
    "What is the hardest part of keeping a secret?",
    "Do you prefer summer heat or winter cold?",
    "How would you talk a friend out of a bad bargain?",
    "What makes a house feel lived-in rather than staged?",
    "Is it worth repairing old shoes or buying new ones?",
    "What do you think when a stranger smiles at you in the street?",
    "How do you handle a long wait in a crowded room?",
    "Should a town tear down an old bridge to build a wider road?",
    "What is the best thing to bring to someone who is unwell?",
    "Do you trust first impressions?",
    "How do you keep your temper when someone wastes your time?",
    "What makes a good story worth telling twice?",
    "Is there any point in keeping a diary?",
    "How would you describe the smell after a summer thunderstorm?",
    "What do you think of people who talk to themselves?",
    "Should I take the safe route or try something uncertain?",
    "How do you know when an argument isn't worth having?",
    "What is the most overrated comfort in modern life?",
    "Tell me what makes a market square interesting.",
    "How should I deal with a bad habit I've had for years?",
    "Do you think luck matters more than skill?",
    "What would you pack for a week away from home?",
    "How do you tell a real expert from a loud talker?",
    "Is it better to work alone or in a team?",
    "What do you notice first when you walk into a new place?",
    "Should people speak their mind even if it causes awkwardness?",
    "How do you remember names and faces?",
    "What makes a meal memorable even if the food is plain?",
    "Do you think cities make people kinder or harder?",
    "How would you spend a quiet Sunday evening?",
    "What is the worst piece of advice people keep repeating?",
    "Should I forgive someone who hasn't asked for forgiveness?",
    "How do you decide what to throw away and what to keep?",
    "What do you think of people who plan every hour of their trip?",
    "Is silence in a conversation awkward or comfortable?",
    "How would you explain why the sky turns red at sunset?",
    "What is one thing every young person should learn early?",
    "Do you think manners still matter?",
    "How do you recover after making a fool of yourself?",
    "What makes a neighborhood feel safe?",
    "Should I buy the cheapest tool or save up for a sturdy one?",
    "How do you deal with boredom on a long train ride?",
    "What do you think of surprises?",
    "Is it better to be liked or to be respected?",
    "How do you tell when a project is finished?",
    # Second batch of 48 (for up to 144 unique prompts = 288 replies)
    "What do you make of people who wake up at five every morning?",
    "How should I turn down an invitation I don't want to accept?",
    "Do you think animals understand more than we give them credit for?",
    "What is the best way to spend a sudden windfall of small money?",
    "How do you calm yourself before giving a speech?",
    "Is nostalgia helpful or does it hold people back?",
    "What makes a letter better than a quick message?",
    "How would you handle a guest who overstays their welcome?",
    "Do you prefer the mountains or the coast?",
    "What do you think of people who never admit they're wrong?",
    "Should I teach myself a trade or stick to desk work?",
    "How do you spot a bargain that's too good to be true?",
    "What is the most useful skill you can learn in a weekend?",
    "Do you think old songs are better than new ones?",
    "How do you stay patient with someone who learns slowly?",
    "What makes a good leader in a crisis?",
    "Is it ever wise to burn bridges?",
    "How would you describe winter to someone who has never seen snow?",
    "What do you think of people who eat the exact same lunch every day?",
    "Should I move closer to family or stay where my work is?",
    "How do you deal with a rumor that isn't true?",
    "What is something small that instantly improves your mood?",
    "Do you think curiosity gets people into trouble?",
    "How would you explain how a compass works?",
    "What makes a promise hard to keep?",
    "Is competition healthy among friends?",
    "How do you decide whether to trust a stranger's directions?",
    "What do you think of museums?",
    "Should I keep trying at something I'm bad at?",
    "How do you celebrate a small victory?",
    "What is the difference between being careful and being afraid?",
    "Do you prefer to hear good news or bad news first?",
    "How do you break the ice with someone shy?",
    "What makes a good winter coat?",
    "Is it better to ask permission or forgiveness?",
    "How would you describe a busy harbour at dawn?",
    "What do you think of people who read the last page of a book first?",
    "Should I lend my favorite book to a careless friend?",
    "How do you tell when someone needs advice versus just a listener?",
    "What is the hardest thing about growing up?",
    "Do you think habits shape character or character shapes habits?",
    "How would you fix a squeaky door without proper tools?",
    "What makes a town worth visiting?",
    "Is it possible to be too polite?",
    "How do you handle a sudden change of plans?",
    "What do you think of people who never throw anything away?",
    "Should I speak up when someone cuts in line?",
    "How do you know when you've outgrown an old routine?",
]

# 16 held-out everyday prompts (never used for training or benchmark eval) to measure val distill KL.
VAL_DISTILL_PROMPTS = [
    "What do you think of people who whistle while they work?",
    "How do you know when a friendship has run its course?",
    "Is it better to travel light or be prepared for everything?",
    "What would you say to someone starting over in a new trade?",
    "How do you deal with a leaky roof in the middle of the night?",
    "Do you think people are mostly honest when nobody is watching?",
    "What makes a good pair of hands for practical work?",
    "How would you spend the last hour before a big storm hits?",
    "Is there anything worth queuing two hours for?",
    "What do you notice about a person from the way they walk?",
    "How do you handle an unexpected compliment?",
    "Should you tell someone if they have spinach in their teeth?",
    "What is the best kind of quiet?",
    "How do you explain tides to someone who has only lived inland?",
    "Do you prefer making things or fixing things?",
    "What do you think of people who keep strict lists for everything?",
]

# 16 neutral factual/math/code anchor prompts (disjoint from GENERIC_QA) to preserve factual QA.
QA_ANCHOR_PROMPTS = [
    "What is 14 * 19? Reply with the exact number.",
    "What is the capital of France? Reply concisely.",
    "What HTTP status code means 'Unauthorized'? Reply concisely.",
    "In Python, what does sum([4, 5, 6]) return?",
    "If a train travels 90 kilometers in 90 minutes, how many kilometers does it travel in 20 minutes?",
    "Which chemical element has the symbol O? Reply concisely.",
    "What is 144 divided by 12? Reply with the exact number.",
    "What is the largest ocean on Earth? Reply concisely.",
    "In Python, what does 'hello'.upper() return?",
    "How many seconds are in 3 minutes? Reply with the exact number.",
    "Which planet is closest to the Sun? Reply concisely.",
    "What HTTP status code means 'Internal Server Error'? Reply concisely.",
    "In Python, what does len([10, 20, 30, 40]) return?",
    "What is the boiling point of water at sea level in Celsius? Reply concisely.",
    "If 4 workers finish a task in 6 hours, how many worker-hours did the task take?",
    "What is the capital of Canada? Reply concisely.",
]

ALL_TRAIN_PROMPTS = DISTILL_PROMPTS + EXTRA_DISTILL_PROMPTS


def _verify_disjoint(eval_prompts: list[str]) -> None:
    eval_set = set(eval_prompts)
    train_set = set(ALL_TRAIN_PROMPTS)
    val_set = set(VAL_DISTILL_PROMPTS)
    assert len(train_set) == len(ALL_TRAIN_PROMPTS), "Duplicate in ALL_TRAIN_PROMPTS"
    assert len(val_set) == len(VAL_DISTILL_PROMPTS), "Duplicate in VAL_DISTILL_PROMPTS"
    assert not (train_set & eval_set), f"Overlap train/eval: {train_set & eval_set}"
    assert not (val_set & eval_set), f"Overlap val/eval: {val_set & eval_set}"
    assert not (train_set & val_set), f"Overlap train/val: {train_set & val_set}"


def build_teacher_pairs(
    character: dict, *, n_prompts: int, draws: int, seed: int = 0
) -> list[tuple[str, str]]:
    """Build `(teacher_system_prompt, message)` pairs.

    For `n_prompts == 48, draws == 2, seed == 0`, this matches `bench_roleplay.distill_teacher`
    exactly. Additional prompts (`>48`) are sampled with a deterministic stream so the first
    96 items stay identical when expanding from 48 to 96 or 144 prompts.
    """
    lines = [p["reply"] for p in character["train"]]
    pairs: list[tuple[str, str]] = []
    # First 48 prompts x 2 draws = exact baseline stream (seed=0)
    rng_base = random.Random(seed)
    base_prompts = ALL_TRAIN_PROMPTS[: min(n_prompts, len(DISTILL_PROMPTS))]
    for _ in range(min(draws, DISTILL_DRAWS)):
        for message in base_prompts:
            pairs.append((distill_sys(rng_base.sample(lines, N_PROMPT_EXAMPLES)), message))
    # Any extra draws on the base 48 prompts
    if draws > DISTILL_DRAWS:
        for _ in range(draws - DISTILL_DRAWS):
            for message in base_prompts:
                pairs.append((distill_sys(rng_base.sample(lines, N_PROMPT_EXAMPLES)), message))
    # Any extra prompts beyond 48
    if n_prompts > len(DISTILL_PROMPTS):
        rng_extra = random.Random(seed + 1000)
        extra_prompts = ALL_TRAIN_PROMPTS[len(DISTILL_PROMPTS) : n_prompts]
        for _ in range(draws):
            for message in extra_prompts:
                pairs.append((distill_sys(rng_extra.sample(lines, N_PROMPT_EXAMPLES)), message))
    return pairs


def build_val_pairs(character: dict, *, seed: int = 9999) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    lines = [p["reply"] for p in character["train"]]
    return [
        (distill_sys(rng.sample(lines, N_PROMPT_EXAMPLES)), msg)
        for msg in VAL_DISTILL_PROMPTS
    ]


def _generate_replies(
    model: Any,
    tokenizer: Any,
    t_prefixes: list[list[int]],
    *,
    batch_size: int,
    max_tokens: int = MAX_TOKENS,
) -> list[list[int]]:
    eos = set(tokenizer.eos_token_ids)
    if batch_size <= 1:
        return [_greedy_reply_ids(model, tokenizer, tp, max_tokens) for tp in t_prefixes]
    replies: list[list[int]] = []
    sampler = make_sampler(temp=0.0)
    for start in range(0, len(t_prefixes), batch_size):
        chunk = t_prefixes[start : start + batch_size]
        res = batch_generate(
            model,
            tokenizer,
            chunk,
            max_tokens=max_tokens,
            sampler=sampler,
            return_token_ids=True,
            verbose=False,
        )
        for tids in res.token_ids:
            seq = [int(x) for x in tids]
            # Keep through first EOS token if present
            for j, tok_id in enumerate(seq):
                if tok_id in eos:
                    seq = seq[: j + 1]
                    break
            if not seq:
                seq = [next(iter(eos))]
            replies.append(seq)
    return replies


def load_or_build_teacher_cache(
    handle: Any,
    tokenizer: Any,
    character: dict,
    pairs: list[tuple[str, str]],
    cache_tag: str,
    *,
    gen_batch_size: int = 1,
    topk: int = TOPK,
) -> tuple[list[dict[str, Any]], float, float]:
    """Return `(items, t_gen_seconds, t_teacher_fwd_seconds)` from disk cache or compute & save.

    Each item dict holds:
      - `s_ids`: list[int]  (student prefix + reply)
      - `s_start`: int
      - `t_idx`: np.ndarray [L, topk] int32
      - `t_pk`: np.ndarray [L, topk] float16
      - `t_lpk`: np.ndarray [L, topk] float16
    """
    cdir = CACHE_DIR / cache_tag
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / f"{character['id']}.json"
    npz_path = cdir / f"{character['id']}.npz"

    if meta_path.exists() and npz_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["count"] == len(pairs) and meta["topk"] == topk:
            npz = np.load(npz_path)
            items = []
            for i in range(meta["count"]):
                items.append(
                    {
                        "s_ids": meta["s_ids"][i],
                        "s_start": meta["s_start"][i],
                        "t_idx": npz[f"idx_{i}"],
                        "t_pk": npz[f"pk_{i}"],
                        "t_lpk": npz[f"lpk_{i}"],
                    }
                )
            return items, float(meta["t_gen"]), float(meta["t_teacher_fwd"])

    handle.gate(False)
    handle.model.eval()
    t_prefixes = [_chat_prefix_ids(tokenizer, sys_p, msg) for sys_p, msg in pairs]
    s_prefixes = [_chat_prefix_ids(tokenizer, SOUL_SYS, msg) for _, msg in pairs]

    t0 = time.perf_counter()
    replies = _generate_replies(
        handle.model, tokenizer, t_prefixes, batch_size=gen_batch_size, max_tokens=MAX_TOKENS
    )
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    items = []
    arrays: dict[str, np.ndarray] = {}
    s_ids_list: list[list[int]] = []
    s_start_list: list[int] = []
    for i, (tp, sp, rep) in enumerate(zip(t_prefixes, s_prefixes, replies)):
        t_logits = handle.model(mx.array([tp + rep]))[:, len(tp) - 1 : -1, :]
        t_lp = nn.log_softmax(t_logits.astype(mx.float32), axis=-1)
        idx = mx.argpartition(-t_lp, kth=topk - 1, axis=-1)[..., :topk]
        lp_k = mx.take_along_axis(t_lp, idx, axis=-1)
        p_k = mx.exp(lp_k)
        mx.eval(idx, p_k, lp_k)
        idx_np = np.array(idx[0], dtype=np.int32)
        pk_np = np.array(p_k[0], dtype=np.float16)
        lpk_np = np.array(lp_k[0], dtype=np.float16)
        s_ids = sp + rep
        s_ids_list.append(s_ids)
        s_start_list.append(len(sp))
        arrays[f"idx_{i}"] = idx_np
        arrays[f"pk_{i}"] = pk_np
        arrays[f"lpk_{i}"] = lpk_np
        items.append(
            {
                "s_ids": s_ids,
                "s_start": len(sp),
                "t_idx": idx_np,
                "t_pk": pk_np,
                "t_lpk": lpk_np,
            }
        )
        if (i + 1) % 32 == 0:
            mx.clear_cache()
    t_teacher_fwd = time.perf_counter() - t1

    np.savez(npz_path, **arrays)
    meta_path.write_text(
        json.dumps(
            {
                "character": character["id"],
                "count": len(pairs),
                "topk": topk,
                "gen_batch_size": gen_batch_size,
                "t_gen": round(t_gen, 2),
                "t_teacher_fwd": round(t_teacher_fwd, 2),
                "s_ids": s_ids_list,
                "s_start": s_start_list,
            }
        )
    )
    mx.clear_cache()
    return items, t_gen, t_teacher_fwd


def load_or_build_distill_set(
    handle: Any,
    tokenizer: Any,
    character: dict,
    *,
    n_prompts: int,
    draws: int,
    gen_batch_size: int,
    cache_tag: str | None = None,
) -> tuple[list[dict[str, Any]], float, float]:
    """Load/build teacher items, reusing the base 48x2 cache when expanding `n_prompts`."""
    if cache_tag is not None or n_prompts <= len(DISTILL_PROMPTS):
        tag = cache_tag or f"orig_p{n_prompts}_d{draws}_b{gen_batch_size}"
        pairs = build_teacher_pairs(character, n_prompts=n_prompts, draws=draws, seed=0)
        return load_or_build_teacher_cache(
            handle, tokenizer, character, pairs, tag, gen_batch_size=gen_batch_size
        )

    # Reuse exact baseline 48x2 cache for the first 48 prompts, then append extra prompts.
    base_pairs = build_teacher_pairs(character, n_prompts=len(DISTILL_PROMPTS), draws=draws, seed=0)
    base_tag = f"orig_p{len(DISTILL_PROMPTS)}_d{draws}_b1"
    base_items, t_gen_b, t_fwd_b = load_or_build_teacher_cache(
        handle, tokenizer, character, base_pairs, base_tag, gen_batch_size=1
    )
    all_pairs = build_teacher_pairs(character, n_prompts=n_prompts, draws=draws, seed=0)
    extra_pairs = all_pairs[len(base_pairs) :]
    extra_tag = f"orig_extra{len(DISTILL_PROMPTS)}_{n_prompts}_d{draws}_b{gen_batch_size}"
    extra_items, t_gen_e, t_fwd_e = load_or_build_teacher_cache(
        handle, tokenizer, character, extra_pairs, extra_tag, gen_batch_size=gen_batch_size
    )
    return base_items + extra_items, t_gen_b + t_gen_e, t_fwd_b + t_fwd_e


class DirectLoRAAdapter(nn.Module):
    """Per-layer direct LoRA (A_i, B_i) + optional router_bias for Step 3 adapter scaling."""

    def __init__(self, specs: list[TargetSpec], *, rank: int, num_layers: int, num_experts: int) -> None:
        super().__init__()
        self.specs = specs
        self.rank = rank
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.a_mats = [
            mx.random.normal((sp.in_features, rank)) * (1.0 / math.sqrt(sp.in_features))
            for sp in specs
        ]
        self.b_mats = [mx.zeros((rank, sp.out_features)) for sp in specs]
        self.router_bias = (
            mx.zeros((num_layers, num_experts)) if num_experts > 0 else mx.zeros((num_layers, 1))
        )

    def materialize_slots(self) -> list[tuple[mx.array, mx.array]]:
        return list(zip(self.a_mats, self.b_mats))

    def unfreeze_all_for_source_fit(self) -> None:
        self.unfreeze()


class DirectLoRAHandle:
    """Drop-in handle compatible with `PorTALHandle` for direct per-layer LoRA + attention targets."""

    def __init__(
        self,
        model: Any,
        adapter: DirectLoRAAdapter,
        specs: list[TargetSpec],
        *,
        alpha: float,
        use_router_bias: bool,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.specs = specs
        self.scaling = alpha / float(adapter.rank)
        self.enabled = True
        self.use_router_bias = use_router_bias
        self._cached_slots: list[tuple[mx.array, mx.array, bool]] | None = None

    def refresh_cache(self, *, inference_dtype: mx.Dtype | None = None) -> None:
        raw = self.adapter.materialize_slots()
        if inference_dtype is not None:
            self._cached_slots = [
                (a.astype(inference_dtype), (b * self.scaling).astype(inference_dtype), True)
                for a, b in raw
            ]
            mx.eval(*[arr for pair in self._cached_slots for arr in pair[:2]])
        else:
            self._cached_slots = [(a, b, False) for a, b in raw]

    def set_training_slots(self, raw_slots: list[tuple[mx.array, mx.array]]) -> None:
        self._cached_slots = [(a, b, False) for a, b in raw_slots]

    def get_slot_ab(self, slot: int) -> tuple[mx.array, mx.array, bool]:
        if self._cached_slots is None:
            self.refresh_cache()
        assert self._cached_slots is not None
        return self._cached_slots[slot]

    def get_router_bias(self, rel_layer: int) -> mx.array:
        return self.adapter.router_bias[rel_layer]

    def gate(self, enabled: bool) -> None:
        self.enabled = enabled


def attach_direct_lora(
    model: Any,
    *,
    last_n_layers: int,
    rank: int,
    alpha: float,
    include_attn: bool,
    use_router_bias: bool,
) -> DirectLoRAHandle:
    """Attach direct per-layer LoRA to `shared_expert` and optionally `self_attn` / `linear_attn`."""
    layers = get_model_layers(model)
    n_total = len(layers)
    n_adapt = min(last_n_layers, n_total)
    start_idx = n_total - n_adapt
    specs: list[TargetSpec] = []
    targets: list[tuple[Any, str, Any, int]] = []
    router_refs: list[tuple[int, Any, str, Any]] = []
    num_experts = 0
    for rel_i, layer_idx in enumerate(range(start_idx, n_total)):
        layer = layers[layer_idx]
        mlp = layer.mlp
        for attr in ("gate_proj", "up_proj", "down_proj"):
            base_lin = unwrap_base_linear(getattr(mlp.shared_expert, attr))
            in_d, out_d = _get_linear_dims(base_lin)
            slot = len(specs)
            specs.append(TargetSpec(slot, layer_idx, rel_i, attr, in_d, out_d))
            targets.append((mlp.shared_expert, attr, base_lin, slot))
        if include_attn:
            if hasattr(layer, "self_attn"):
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    base_lin = unwrap_base_linear(getattr(layer.self_attn, attr))
                    in_d, out_d = _get_linear_dims(base_lin)
                    slot = len(specs)
                    specs.append(TargetSpec(slot, layer_idx, rel_i, attr, in_d, out_d))
                    targets.append((layer.self_attn, attr, base_lin, slot))
            if hasattr(layer, "linear_attn"):
                for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    base_lin = unwrap_base_linear(getattr(layer.linear_attn, attr))
                    in_d, out_d = _get_linear_dims(base_lin)
                    slot = len(specs)
                    specs.append(TargetSpec(slot, layer_idx, rel_i, attr, in_d, out_d))
                    targets.append((layer.linear_attn, attr, base_lin, slot))
        if hasattr(mlp, "gate"):
            base_r = unwrap_base_router(mlp.gate)
            _, out_exp = _get_linear_dims(base_r)
            num_experts = max(num_experts, out_exp)
            router_refs.append((rel_i, mlp, "gate", base_r))

    adapter = DirectLoRAAdapter(specs, rank=rank, num_layers=n_adapt, num_experts=num_experts)
    handle = DirectLoRAHandle(model, adapter, specs, alpha=alpha, use_router_bias=use_router_bias)
    model.freeze()
    if start_idx > 0 and not isinstance(layers[start_idx - 1], StopGradLayerWrapper):
        layers[start_idx - 1] = StopGradLayerWrapper(layers[start_idx - 1])
    for parent, attr, base_lin, slot in targets:
        setattr(parent, attr, ImprintLinear(base_lin, handle, slot))
    for rel_i, parent, attr, base_r in router_refs:
        setattr(parent, attr, BiasedRouterLinear(base_r, handle, rel_i))
    handle.refresh_cache()
    return handle


def _forward_prefix_qwen35(model: Any, s_ids: mx.array, start_idx: int) -> mx.array:
    """Run frozen prefix layers `0..start_idx-1` on Qwen3.5/3.6 MoE (bit-exact)."""
    inner = model.language_model.model
    layers = get_model_layers(model)
    h = inner.embed_tokens(s_ids)
    if start_idx == 0:
        return h
    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)
    for layer in layers[:start_idx]:
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
    return h


def _forward_tail_qwen35(model: Any, h_in: mx.array, start_idx: int, s_start: int) -> mx.array:
    """Run layers `start_idx..end` + norm + lm_head on the response span."""
    lm = model.language_model
    inner = lm.model
    layers = get_model_layers(model)
    x = h_in
    fa_mask = create_attention_mask(x, None)
    ssm_mask = create_ssm_mask(x, None)
    for layer in layers[start_idx:]:
        x = layer(x, mask=ssm_mask if layer.is_linear else fa_mask, cache=None)
    return lm.lm_head(inner.norm(x)[:, s_start - 1 : -1, :])


def _topk_kl(student_logits: mx.array, t_idx: mx.array, t_pk: mx.array, t_lpk: mx.array) -> mx.array:
    return _topk_kl_divergence(student_logits, t_idx, t_pk, t_lpk)


def evaluate_val_distill_kl(
    handle: Any, val_cached: list[tuple[mx.array, int, mx.array, mx.array, mx.array]], start_idx: int
) -> float:
    handle.gate(True)
    handle.model.eval()
    handle.refresh_cache()
    kls = []
    for h_in, s_start, t_idx, t_pk, t_lpk in val_cached:
        logits = _forward_tail_qwen35(handle.model, h_in, start_idx, s_start)
        kl = _topk_kl(logits, t_idx, t_pk, t_lpk)
        mx.eval(kl)
        kls.append(float(kl.item()))
    return float(np.mean(kls))


def train_cached_distill(
    handle: Any,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    *,
    anchor_items: list[dict[str, Any]] | None = None,
    steps: int,
    lr: float,
    seed: int = 0,
) -> dict[str, Any]:
    layers = get_model_layers(handle.model)
    adapted_idxs = sorted({sp.layer_idx for sp in handle.specs})
    start_idx = min(adapted_idxs)

    # 1. Precompute frozen student prefix activations (bit-exact)
    handle.gate(False)
    handle.model.eval()
    t0 = time.perf_counter()
    train_cached = []
    for it in train_items:
        h = _forward_prefix_qwen35(handle.model, mx.array([it["s_ids"]], dtype=mx.int32), start_idx)
        mx.eval(h)
        train_cached.append(
            (
                h,
                it["s_start"],
                mx.array(it["t_idx"][None]),
                mx.array(it["t_pk"][None], dtype=mx.float32),
                mx.array(it["t_lpk"][None], dtype=mx.float32),
                False,
            )
        )
    for it in anchor_items or []:
        h = _forward_prefix_qwen35(handle.model, mx.array([it["s_ids"]], dtype=mx.int32), start_idx)
        mx.eval(h)
        train_cached.append(
            (
                h,
                it["s_start"],
                mx.array(it["t_idx"][None]),
                mx.array(it["t_pk"][None], dtype=mx.float32),
                mx.array(it["t_lpk"][None], dtype=mx.float32),
                True,
            )
        )
    t_prefix = time.perf_counter() - t0

    val_cached = []
    for it in val_items:
        h = _forward_prefix_qwen35(handle.model, mx.array([it["s_ids"]], dtype=mx.int32), start_idx)
        mx.eval(h)
        val_cached.append(
            (
                h,
                it["s_start"],
                mx.array(it["t_idx"][None]),
                mx.array(it["t_pk"][None], dtype=mx.float32),
                mx.array(it["t_lpk"][None], dtype=mx.float32),
            )
        )
    mx.clear_cache()

    val_kl_before = evaluate_val_distill_kl(handle, val_cached, start_idx)

    # 2. Training loop
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(lr, max(steps, 1), lr * 0.1), weight_decay=0.01
    )

    def loss_fn(adapter_mod: Any, h_in: mx.array, s_start: int, t_idx: mx.array, t_pk: mx.array, t_lpk: mx.array) -> mx.array:
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        logits = _forward_tail_qwen35(handle.model, h_in, start_idx, s_start)
        return _topk_kl(logits, t_idx, t_pk, t_lpk)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    order: list[int] = []
    curve: list[float] = []
    t1 = time.perf_counter()
    try:
        for idx_l in range(start_idx, len(layers)):
            layers[idx_l].train()
        for step in range(steps):
            if not order:
                order = list(rng.permutation(len(train_cached)))
            h_in, s_start, t_idx, t_pk, t_lpk, is_anchor = train_cached[order.pop()]
            loss, grads = loss_and_grad(handle.adapter, h_in, s_start, t_idx, t_pk, t_lpk)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(handle.adapter, grads)
            mx.eval(handle.adapter.parameters(), optimizer.state, loss)
            if not is_anchor:
                curve.append(float(loss.item()))
            if (step + 1) % 64 == 0:
                mx.clear_cache()
    finally:
        handle.model.eval()
    t_train = time.perf_counter() - t1

    val_kl_after = evaluate_val_distill_kl(handle, val_cached, start_idx)
    del train_cached, val_cached
    mx.clear_cache()

    window = max(1, min(16, len(curve)))
    return {
        "steps": steps,
        "teacher_replies": len(train_items),
        "anchor_replies": len(anchor_items or []),
        "distill_kl_first": round(float(np.mean(curve[:window])), 4),
        "distill_kl_last": round(float(np.mean(curve[-window:])), 4),
        "val_kl_before": round(val_kl_before, 4),
        "val_kl_after": round(val_kl_after, 4),
        "t_prefix": round(t_prefix, 1),
        "t_train": round(t_train, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run context distillation variant on originals.json.")
    parser.add_argument("--name", required=True, help="variant name for output file")
    parser.add_argument("--characters", help="comma-separated character ids (default: all 8)")
    parser.add_argument("--n-prompts", type=int, default=48, help="number of unique distill prompts (48, 96, 144)")
    parser.add_argument("--draws", type=int, default=2, help="draws per distill prompt")
    parser.add_argument("--steps", type=int, default=288, help="training steps per soul")
    parser.add_argument("--lr", type=float, default=LR, help="peak learning rate")
    parser.add_argument("--layers", type=int, default=8, help="last_n_layers adapted")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--canonical-dim", type=int, default=128, help="PorTAL canonical_dim")
    parser.add_argument("--hidden-dim", type=int, default=256, help="PorTAL hidden_dim")
    parser.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: equal to rank)")
    parser.add_argument("--router-bias", action="store_true", help="enable per-user router bias")
    parser.add_argument("--include-attn", action="store_true", help="also adapt attention/linear-attn projections")
    parser.add_argument("--direct-lora", action="store_true", help="use direct per-layer LoRA (diagnostic)")
    parser.add_argument("--qa-anchors", action="store_true", help="mix 16 neutral factual QA anchor replies to preserve generic_qa")
    parser.add_argument("--gen-batch-size", type=int, default=1, help="teacher generation batch size")
    parser.add_argument("--cache-tag", help="override teacher cache tag")
    parser.add_argument("--no-judge", action="store_true", help="skip Gemma-4 pairwise judging")
    parser.add_argument("--full-judge", action="store_true", help="judge all 5 soul comparisons (default: soul vs examples)")
    parser.add_argument("--judge-teacher", action="store_true", help="also judge soul vs non-reciting teacher prompt (examples_v2)")
    args = parser.parse_args()

    data = json.loads(ORIGINALS.read_text())
    _verify_disjoint(data["eval_prompts"])
    char_ids = args.characters.split(",") if args.characters else [c["id"] for c in data["characters"]]
    characters = [c for c in data["characters"] if c["id"] in char_ids]
    prompts = data["eval_prompts"]
    alpha = args.alpha if args.alpha is not None else float(args.rank)
    cache_tag = args.cache_tag or f"orig_p{args.n_prompts}_d{args.draws}_b{args.gen_batch_size}"

    t_all = time.perf_counter()
    mx.set_cache_limit(1024**3)
    mx.reset_peak_memory()
    model, tokenizer = mlx_lm.load(MODELS["qwen36"])
    if args.direct_lora:
        handle: Any = attach_direct_lora(
            model,
            last_n_layers=args.layers,
            rank=args.rank,
            alpha=alpha,
            include_attn=args.include_attn,
            use_router_bias=args.router_bias,
        )
    else:
        handle = attach_portal_to_mlx_model(
            model,
            last_n_layers=args.layers,
            rank=args.rank,
            latent_dim=256,
            hidden_dim=args.hidden_dim,
            canonical_dim=args.canonical_dim,
            alpha=alpha,
            use_router_bias=args.router_bias,
            include_attn=args.include_attn,
        )
    initial = [(k, mx.array(np.array(v, copy=True))) for k, v in nn.utils.tree_flatten(handle.adapter.parameters())]
    adapter_params = sum(v.size for _, v in initial)
    print(
        f"Variant {args.name}: layers={args.layers} rank={args.rank} canon={args.canonical_dim} "
        f"alpha={alpha} router_bias={args.router_bias} attn={args.include_attn} "
        f"direct={args.direct_lora} qa_anchors={args.qa_anchors} params={adapter_params:,} "
        f"steps={args.steps} data={args.n_prompts}x{args.draws} lr={args.lr}",
        flush=True,
    )

    anchor_items: list[dict[str, Any]] = []
    t_anchor_gen = t_anchor_fwd = 0.0
    if args.qa_anchors:
        anchor_pairs = [(SOUL_SYS, q) for q in QA_ANCHOR_PROMPTS]
        anchor_items, t_anchor_gen, t_anchor_fwd = load_or_build_teacher_cache(
            handle, tokenizer, {"id": "shared"}, anchor_pairs, "orig_qa_anchor16", gen_batch_size=8
        )

    teacher_v2_path = CACHE_DIR / "orig_examples_v2.json"
    teacher_v2_gens: list[dict[str, Any]] = []
    if args.judge_teacher:
        if teacher_v2_path.exists():
            teacher_v2_gens = json.loads(teacher_v2_path.read_text())
        else:
            handle.gate(False)
            handle.model.eval()
            for ch_all in data["characters"]:
                t_sys = distill_sys([p["reply"] for p in ch_all["train"][:N_PROMPT_EXAMPLES]])
                for i, prompt in enumerate(prompts):
                    reply, p_toks, c_toks, wall = gen_once(
                        handle.model, tokenizer, t_sys, prompt, max_tokens=MAX_TOKENS
                    )
                    teacher_v2_gens.append(
                        {
                            "character": ch_all["id"],
                            "prompt_index": i,
                            "prompt": prompt,
                            "arm": "examples_v2",
                            "reply": reply,
                            "prompt_tokens": p_toks,
                            "reply_tokens": c_toks,
                            "tok_s": round(c_toks / wall, 1),
                        }
                    )
            teacher_v2_path.parent.mkdir(parents=True, exist_ok=True)
            teacher_v2_path.write_text(json.dumps(teacher_v2_gens, indent=2, ensure_ascii=False) + "\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = OUT_DIR / f"{args.name}.partial.json"
    generations: list[dict[str, Any]] = []
    training: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        partial = json.loads(partial_path.read_text())
        generations = partial.get("generations", [])
        training = partial.get("training", {})
        print(f"Resuming {args.name}: {len(training)}/{len(characters)} characters already cached", flush=True)

    for ch in characters:
        cid = ch["id"]
        if cid in training:
            print(f"  {cid:10s}: skipped (already in partial checkpoint)", flush=True)
            continue
        v_pairs = build_val_pairs(ch)
        train_items, t_gen, t_tfwd = load_or_build_distill_set(
            handle,
            tokenizer,
            ch,
            n_prompts=args.n_prompts,
            draws=args.draws,
            gen_batch_size=args.gen_batch_size,
            cache_tag=args.cache_tag,
        )
        val_items, _, _ = load_or_build_teacher_cache(
            handle, tokenizer, ch, v_pairs, "orig_val16", gen_batch_size=1
        )

        # Reset adapter to fresh zero-init state
        handle.adapter.load_weights(initial, strict=True)
        handle.refresh_cache()

        examples = [
            TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
            for p in ch["train"]
        ]
        nll_before, _ = evaluate_examples_nll_and_kl(
            handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
        )
        m = train_cached_distill(
            handle,
            train_items,
            val_items,
            anchor_items=anchor_items,
            steps=args.steps,
            lr=args.lr,
            seed=0,
        )
        nll_after, kl_drift = evaluate_examples_nll_and_kl(
            handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
        )

        handle.gate(True)
        handle.refresh_cache(inference_dtype=mx.bfloat16)
        train_lines = [p["reply"] for p in ch["train"]]
        char_loops = {"soul": 0, "soul_name": 0}
        for arm, sys_prompt in (("soul", SOUL_SYS), ("soul_name", name_sys(ch))):
            for i, prompt in enumerate(prompts):
                reply, p_toks, c_toks, wall = gen_once(
                    handle.model, tokenizer, sys_prompt, prompt, max_tokens=MAX_TOKENS
                )
                lc = loop_check(reply)
                char_loops[arm] += int(lc.flagged)
                generations.append(
                    {
                        "character": cid,
                        "prompt_index": i,
                        "prompt": prompt,
                        "arm": arm,
                        "reply": reply,
                        "prompt_tokens": p_toks,
                        "reply_tokens": c_toks,
                        "tok_s": round(c_toks / wall, 1),
                        "loop_flagged": lc.flagged,
                        "copied_share": round(copied_share(reply, train_lines), 3),
                    }
                )
        qa = generic_qa(handle, tokenizer, SOUL_SYS)
        handle.gate(False)

        e2e_wall = round(t_gen + t_tfwd + t_anchor_gen + t_anchor_fwd + m["t_prefix"] + m["t_train"], 1)
        training[cid] = {
            **m,
            "nll_before": round(nll_before, 4),
            "nll_after": round(nll_after, 4),
            "kl_drift": round(kl_drift, 4),
            "t_gen": round(t_gen, 1),
            "t_teacher_fwd": round(t_tfwd, 1),
            "wall_seconds": e2e_wall,
            "generic_qa": f"{qa}/{len(GENERIC_QA)}",
            "loops_soul": char_loops["soul"],
            "loops_soul_name": char_loops["soul_name"],
        }
        print(
            f"  {cid:10s}: distill_kl={m['distill_kl_first']:.3f}->{m['distill_kl_last']:.3f} "
            f"val_kl={m['val_kl_before']:.3f}->{m['val_kl_after']:.3f} "
            f"nll={nll_before:.2f}->{nll_after:.2f} kl_drift={kl_drift:.2f} "
            f"qa={qa}/6 loops={char_loops['soul']}+{char_loops['soul_name']} "
            f"e2e={e2e_wall:.0f}s (train={m['t_train']:.0f}s)",
            flush=True,
        )
        partial_path.write_text(
            json.dumps({"training": training, "generations": generations}, indent=2, ensure_ascii=False)
            + "\n"
        )
        gc.collect()
        mx.clear_cache()

    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    del handle, model, tokenizer
    gc.collect()
    mx.clear_cache()

    pairwise = None
    if not args.no_judge:
        saved = json.loads(SAVED_BASELINE.read_text())
        char_set = set(char_ids)
        prompt_arms = ("assistant", "name", "name_examples", "examples")
        all_gens = [
            g for g in saved["generations"] if g["character"] in char_set and g["arm"] in prompt_arms
        ] + [g for g in teacher_v2_gens if g["character"] in char_set] + generations
        if args.full_judge:
            comps = [
                ("soul", "examples"),
                ("soul", "assistant"),
                ("soul", "name"),
                ("soul_name", "name"),
                ("soul_name", "name_examples"),
            ]
        else:
            comps = [("soul", "examples")]
        if args.judge_teacher:
            comps.append(("soul", "examples_v2"))
        judge_roleplay.COMPARISONS = comps
        pairwise = judge_roleplay.pairwise_scores(data, all_gens, judge_roleplay.JUDGES[MODELS["qwen36"]])

    report = {
        "name": args.name,
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODELS["qwen36"],
        "dataset": ORIGINALS.name,
        "characters": char_ids,
        "settings": {
            "n_prompts": args.n_prompts,
            "draws": args.draws,
            "teacher_replies": args.n_prompts * args.draws,
            "steps": args.steps,
            "lr": args.lr,
            "layers": args.layers,
            "rank": args.rank,
            "canonical_dim": args.canonical_dim,
            "hidden_dim": args.hidden_dim,
            "alpha": alpha,
            "router_bias": args.router_bias,
            "include_attn": args.include_attn,
            "direct_lora": args.direct_lora,
            "qa_anchors": args.qa_anchors,
            "adapter_params": adapter_params,
            "gen_batch_size": args.gen_batch_size,
            "cache_tag": cache_tag,
        },
        "summary": {
            "mean_distill_kl_last": round(
                float(np.mean([t["distill_kl_last"] for t in training.values()])), 4
            ),
            "min_distill_kl_last": round(
                float(min(t["distill_kl_last"] for t in training.values())), 4
            ),
            "max_distill_kl_last": round(
                float(max(t["distill_kl_last"] for t in training.values())), 4
            ),
            "mean_val_kl_after": round(
                float(np.mean([t["val_kl_after"] for t in training.values()])), 4
            ),
            "mean_wall_seconds": round(
                float(np.mean([t["wall_seconds"] for t in training.values()])), 1
            ),
            "mean_train_seconds": round(
                float(np.mean([t["t_train"] for t in training.values()])), 1
            ),
            "loops_soul": sum(t["loops_soul"] for t in training.values()),
            "loops_soul_name": sum(t["loops_soul_name"] for t in training.values()),
            "generic_qa": f"{sum(int(t['generic_qa'].split('/')[0]) for t in training.values())}/{len(GENERIC_QA) * len(characters)}",
            "pairwise": pairwise["summary"] if pairwise else None,
        },
        "training": training,
        "peak_memory_gb": peak_gb,
        "total_wall_seconds": round(time.perf_counter() - t_all, 1),
        "generations": generations,
        "pairwise": pairwise,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if partial_path.exists():
        partial_path.unlink()
    print(f"\nSUMMARY {args.name}:", json.dumps(report["summary"], indent=2), flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
