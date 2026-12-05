"""Training experiments for character souls on 4 development characters.

Trains a soul per character with one training variant, generates the soul and soul + name
replies to the 12 roleplay test messages (greedy, 160 tokens, as in bench_roleplay.py), and
prints the loop count, style match and general QA. Writes runs/lab/<variant>.json;
scripts/judge_lab_variants.py adds the pairwise judge and the summary in docs/roleplay/.

Variants (KL weights are multiples of the first run's 0.03):

- control: the first run's settings (96 steps, lr 5e-4, KL weight 0.03).
- kl3, kl10, kl30: KL weight 0.09, 0.3, 0.9. half: 48 steps.
- eos1, eos8: the control loop with the end-of-turn target weighted 1x or 8x.
- app, app_kl03: the app's consolidation settings (32 steps, lr 4e-4), KL weight 0.04 or 0.3.
- onpolicy_mixed, onpolicy_pure: reverse KL on the soul's own sampled replies against the base
  model with 8 real lines in its prompt, with or without the usual loss on the real lines.
- ctx_distill: context distillation (forward KL to the base model with 8 real lines in its prompt,
  on its own replies to 48 non-test messages).
- examples_prompt, teacher_v2_prompt: no soul; 8 real lines in the prompt with no name, without
  or with an instruction not to quote them.

    uv run --group judge python scripts/lab_soul_loops.py --variant kl10
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
from bench_moe import gen_once
from bench_roleplay import MAX_TOKENS, MODELS, SOUL_SYS, generic_qa, name_sys
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

from imprint.corpus import GENERIC_QA
from imprint.judge import loop_check
from imprint.portal_mlx import attach_portal_to_mlx_model, get_model_layers
from imprint.sdft import (
    TrainingExample,
    _encode_pair,
    _kl_divergence,
    _sequence_nll_and_logits,
    evaluate_examples_nll_and_kl,
    run_sdft_consolidation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "benchmarks" / "roleplay" / "characters.json"
DEV = ["silver", "hamlet", "lord_henry", "socrates"]
LR = 5e-4
KL_WEIGHT = 0.03  # the first run's setting; bench_roleplay.py now uses 0.3
N_DEMOS = 8


def _prefix_ids(tokenizer: Any, system: str, user: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def teacher_sys(lines: list[str]) -> str:
    joined = "\n".join(f"- {line}" for line in lines)
    return f"{SOUL_SYS}\n\nReply in the same voice as these lines you have said:\n{joined}"


# Everyday messages for distillation. None of them is one of the 12 test messages.
DISTILL_PROMPTS = [
    "How do you deal with a neighbor who plays loud music at night?",
    "What's the best way to spend a birthday?",
    "Do you believe people can really change?",
    "My sister and I argued about politics. How do we make up?",
    "What do you think about online dating?",
    "How should I ask my boss for a raise?",
    "Is it better to rent or to buy a home?",
    "What do you do when you can't sleep?",
    "Tell me about the best meal you've ever had.",
    "Should children be allowed to play video games?",
    "What advice would you give a new parent?",
    "How do you pick a good book to read?",
    "Is it rude to leave a party without saying goodbye?",
    "What's your opinion on modern art?",
    "How do you stay calm in traffic?",
    "Describe the perfect holiday.",
    "What should I do if I find a wallet on the street?",
    "Why do people fall out of friendships?",
    "Is ambition a good thing?",
    "How do you handle criticism?",
    "What do you think of people who are always late?",
    "Give me advice on moving to a new city.",
    "What makes a good teacher?",
    "Should I tell my friend her partner is cheating?",
    "What's the point of exercise?",
    "How would you describe a perfect friend?",
    "Is money the key to happiness?",
    "What do you think of social media influencers?",
    "How should I prepare for a long journey?",
    "What's your view on keeping pets?",
    "My coworker takes credit for my work. What do I do?",
    "What would you say at a wedding toast?",
    "How do you know when to give up on a plan?",
    "Is it wise to lend things to strangers?",
    "What's the best way to learn a new language?",
    "Describe a storm at sea.",
    "What do you think happens after we die?",
    "How do you cheer up a friend who lost their job?",
    "Should I go to university or start working?",
    "What do you make of fashion trends?",
    "How do you win an argument?",
    "What's the most important lesson you've learned?",
    "Is it ever acceptable to break a promise?",
    "How would you spend a million pounds?",
    "What do you think of people who gossip?",
    "Give me your advice on writing a love letter.",
    "What's the best way to apologize?",
    "How do you feel about getting older?",
]


def teacher_sys_v2(lines: list[str]) -> str:
    joined = "\n".join(f"- {line}" for line in lines)
    return (
        f"{SOUL_SYS}\n\nYou speak in the same voice as these lines you have said:\n{joined}\n\n"
        "Answer the message in your own words and in this voice. Do not quote these lines."
    )


def _greedy_tokens(
    handle: Any, tokenizer: Any, prefix: list[int], max_tokens: int, soul_on: bool
) -> list[int]:
    handle.gate(soul_on)
    if soul_on:
        handle.refresh_cache(inference_dtype=mx.bfloat16)
    eos = set(tokenizer.eos_token_ids)
    out: list[int] = []
    for token, _ in generate_step(
        mx.array(prefix), handle.model, max_tokens=max_tokens, sampler=make_sampler(temp=0.0)
    ):
        out.append(int(token))
        if int(token) in eos:
            break
    return out


def train_ctx_distill(
    handle: Any, tokenizer: Any, character: dict, *, steps: int, draws: int = 2, seed: int = 0
) -> dict:
    """Context distillation. The teacher is the base model (soul off) with 8 random real lines
    in its system prompt; it answers the distillation messages greedily. The soul, with only
    the short system prompt, learns the teacher's next-token distribution on those replies
    (forward KL(teacher || soul) over the vocabulary)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    lines = [p["reply"] for p in character["train"]]
    examples = [
        TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
        for p in character["train"]
    ]
    nll_before, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    items = []
    for _ in range(draws):
        for prompt in DISTILL_PROMPTS:
            t_prefix = _prefix_ids(tokenizer, teacher_sys_v2(rng.sample(lines, N_DEMOS)), prompt)
            reply = _greedy_tokens(handle, tokenizer, t_prefix, MAX_TOKENS, soul_on=False)
            items.append((t_prefix, _prefix_ids(tokenizer, SOUL_SYS, prompt), reply))
    teacher_loops = sum(loop_check(tokenizer.decode(r)).flagged for _, _, r in items)
    t_gen = time.perf_counter() - t0
    print(f"  {len(items)} teacher replies in {t_gen:.0f}s, {teacher_loops} looped", flush=True)

    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(LR, steps, LR * 0.1), weight_decay=0.01
    )

    def loss_fn(adapter_mod, s_ids, s_start, t_logits):
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        s_logits = handle.model(s_ids)[:, s_start - 1 : -1, :]
        return _kl_divergence(t_logits, s_logits)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    layers = get_model_layers(handle.model)
    adapted = {sp.layer_idx for sp in handle.specs}
    order = list(range(len(items)))
    curve = []
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        t_prefix, s_prefix, reply = items[order[step % len(order)]]
        handle.model.eval()
        handle.gate(False)
        t_logits = handle.model(mx.array([t_prefix + reply]))[:, len(t_prefix) - 1 : -1, :]
        mx.eval(t_logits)
        for idx in adapted:
            layers[idx].train()
        loss, grads = loss_and_grad(
            handle.adapter, mx.array([s_prefix + reply]), len(s_prefix), t_logits
        )
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(handle.adapter, grads)
        mx.eval(handle.adapter.parameters(), optimizer.state, loss)
        curve.append(float(loss.item()))
        if step % 16 == 15:
            print(f"  step {step + 1}: kl {np.mean(curve[-16:]):.3f}", flush=True)
    handle.model.eval()
    handle.refresh_cache()
    nll_after, kl = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    return {
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "kl_drift": round(kl, 4),
        "teacher_replies": len(items),
        "teacher_loops": teacher_loops,
        "distill_kl_first16": round(float(np.mean(curve[:16])), 4),
        "distill_kl_last16": round(float(np.mean(curve[-16:])), 4),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }


def rollout(
    handle: Any, tokenizer: Any, prefix: list[int], max_tokens: int, temp: float
) -> list[int]:
    """Sample one reply with the soul on. Keeps the end-of-turn token if the reply stops."""
    handle.gate(True)
    handle.refresh_cache(inference_dtype=mx.bfloat16)
    eos = set(tokenizer.eos_token_ids)
    out: list[int] = []
    sampler = make_sampler(temp=temp, top_p=0.95) if temp > 0 else make_sampler(temp=0.0)
    for token, _ in generate_step(
        mx.array(prefix), handle.model, max_tokens=max_tokens, sampler=sampler
    ):
        token = int(token)
        out.append(token)
        if token in eos:
            break
    return out


def train_on_policy(
    handle: Any,
    tokenizer: Any,
    character: dict,
    *,
    steps: int,
    ce_weight: float,
    onp_weight: float,
    rollout_tokens: int,
    temp: float,
    seed: int = 0,
) -> dict:
    """Soul training with on-policy distillation from a demonstration-conditioned teacher.

    Each step samples a reply from the current soul to a training message, and minimizes
    KL(soul || teacher) on the soul's own tokens. The teacher is the base model (soul off)
    with the paired real line plus 7 other real lines in its system prompt. With ce_weight > 0
    the step also keeps the usual loss on one real line (cross-entropy + KL to the base model).
    """
    t0 = time.perf_counter()
    train = character["train"]
    rng = random.Random(seed)
    examples = [TrainingExample(prompt=p["prompt"], preferred_response=p["reply"]) for p in train]
    nll_before, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )

    # Off-policy targets: the real lines, with base logits for the KL guard.
    real: list[tuple[mx.array, int, mx.array]] = []
    handle.gate(False)
    for ex in examples:
        ids, start = _encode_pair(tokenizer, SOUL_SYS, ex.prompt, ex.preferred_response)
        _, base_logits = _sequence_nll_and_logits(handle.model, ids, start)
        mx.eval(base_logits)
        real.append((ids, start, base_logits))

    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(LR, steps, LR * 0.1), weight_decay=0.01
    )

    def loss_fn(adapter_mod, real_ids, real_start, real_base, s_ids, s_start, t_logits):
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        loss = mx.array(0.0)
        if ce_weight > 0:
            ce, logits = _sequence_nll_and_logits(handle.model, real_ids, real_start)
            loss = loss + ce_weight * ce + KL_WEIGHT * _kl_divergence(logits, real_base)
        if onp_weight > 0:
            logits = handle.model(s_ids)[:, s_start - 1 : -1, :]
            loss = loss + onp_weight * _kl_divergence(logits, t_logits)
        return loss

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    layers = get_model_layers(handle.model)
    adapted = {sp.layer_idx for sp in handle.specs}
    order = list(range(len(train)))
    curve, rollout_lens, rollout_loops = [], [], 0
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        i = order[step % len(order)]
        s_ids = s_start = t_logits = None
        if onp_weight > 0:
            handle.model.eval()
            s_prefix = _prefix_ids(tokenizer, SOUL_SYS, train[i]["prompt"])
            reply = rollout(handle, tokenizer, s_prefix, rollout_tokens, temp)
            rollout_lens.append(len(reply))
            rollout_loops += loop_check(tokenizer.decode(reply)).flagged
            others = [p["reply"] for j, p in enumerate(train) if j != i]
            demos = [train[i]["reply"], *rng.sample(others, N_DEMOS - 1)]
            rng.shuffle(demos)
            t_prefix = _prefix_ids(tokenizer, teacher_sys(demos), train[i]["prompt"])
            handle.gate(False)
            t_ids = mx.array([t_prefix + reply])
            t_logits = handle.model(t_ids)[:, len(t_prefix) - 1 : -1, :]
            mx.eval(t_logits)
            s_ids = mx.array([s_prefix + reply])
            s_start = len(s_prefix)
        for idx in adapted:
            layers[idx].train()
        r_ids, r_start, r_base = real[i]
        loss, grads = loss_and_grad(
            handle.adapter, r_ids, r_start, r_base, s_ids, s_start, t_logits
        )
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(handle.adapter, grads)
        mx.eval(handle.adapter.parameters(), optimizer.state, loss)
        curve.append(float(loss.item()))
        if step % 16 == 15:
            recent = rollout_lens[-16:]
            print(
                f"  step {step + 1}: loss {np.mean(curve[-16:]):.3f}"
                + (f", rollout tokens {np.mean(recent):.0f}" if recent else ""),
                flush=True,
            )
    handle.model.eval()
    handle.refresh_cache()
    nll_after, kl = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    return {
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "kl_drift": round(kl, 4),
        "rollout_mean_tokens": round(float(np.mean(rollout_lens)), 1) if rollout_lens else None,
        "rollouts_looped": rollout_loops,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }


def train_sdft(
    handle: Any, tokenizer: Any, character: dict, *, steps: int, kl_weight: float, lr: float = LR
) -> dict:
    mx.random.seed(0)
    examples = [
        TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
        for p in character["train"]
    ]
    m = run_sdft_consolidation(
        handle,
        tokenizer,
        examples,
        minimal_system_prompt=SOUL_SYS,
        mode="source",
        steps=steps,
        lr=lr,
        kl_weight=kl_weight,
        max_kl_gate=2.5,
    )
    return {
        "nll_before": round(m.nll_before, 4),
        "nll_after": round(m.nll_after, 4),
        "kl_drift": round(m.kl_drift, 4),
        "promoted": m.promoted,
        "wall_seconds": round(m.wall_seconds, 1),
    }


def train_weighted(
    handle: Any, tokenizer: Any, character: dict, *, steps: int, kl_weight: float, eos_weight: float
) -> dict:
    """The control recipe (cross-entropy + KL to base on the real lines, fixed order, cosine lr),
    with the end-of-turn target weighted `eos_weight` times in the cross-entropy."""
    t0 = time.perf_counter()
    mx.random.seed(0)
    examples = [
        TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
        for p in character["train"]
    ]
    encoded = []
    handle.gate(False)
    for ex in examples:
        ids, start = _encode_pair(tokenizer, SOUL_SYS, ex.prompt, ex.preferred_response)
        _, base_logits = _sequence_nll_and_logits(handle.model, ids, start)
        mx.eval(base_logits)
        weights = mx.ones((1, ids.shape[1] - start))
        weights[:, -1] = eos_weight
        encoded.append((ids, start, base_logits, weights))
    nll_before, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    handle.adapter.unfreeze_all_for_source_fit()
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(LR, steps, LR * 0.1), weight_decay=0.01
    )

    def loss_fn(adapter_mod, ids, start, base_logits, weights):
        handle.gate(True)
        handle.set_training_slots(adapter_mod.materialize_slots())
        logits = handle.model(ids)[:, start - 1 : -1, :]
        ce = nn.losses.cross_entropy(logits, ids[:, start:], reduction="none")
        ce = mx.sum(ce * weights) / mx.sum(weights)
        return ce + kl_weight * _kl_divergence(logits, base_logits)

    loss_and_grad = nn.value_and_grad(handle.adapter, loss_fn)
    layers = get_model_layers(handle.model)
    try:
        for idx in {sp.layer_idx for sp in handle.specs}:
            layers[idx].train()
        for step in range(steps):
            loss, grads = loss_and_grad(handle.adapter, *encoded[step % len(encoded)])
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(handle.adapter, grads)
            mx.eval(handle.adapter.parameters(), optimizer.state, loss)
    finally:
        handle.model.eval()
    handle.refresh_cache()
    nll_after, kl = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    return {
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "kl_drift": round(kl, 4),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }


VARIANTS = {
    "control": lambda h, t, c, steps: train_sdft(h, t, c, steps=steps, kl_weight=KL_WEIGHT),
    "kl3": lambda h, t, c, steps: train_sdft(h, t, c, steps=steps, kl_weight=3 * KL_WEIGHT),
    "kl10": lambda h, t, c, steps: train_sdft(h, t, c, steps=steps, kl_weight=10 * KL_WEIGHT),
    "kl30": lambda h, t, c, steps: train_sdft(h, t, c, steps=steps, kl_weight=30 * KL_WEIGHT),
    "eos1": lambda h, t, c, steps: train_weighted(
        h, t, c, steps=steps, kl_weight=KL_WEIGHT, eos_weight=1.0
    ),
    "eos8": lambda h, t, c, steps: train_weighted(
        h, t, c, steps=steps, kl_weight=KL_WEIGHT, eos_weight=8.0
    ),
    # The app's consolidation defaults (engine.consolidate): 32 steps, lr 4e-4, KL weight 0.04.
    "app": lambda h, t, c, steps: train_sdft(h, t, c, steps=32, kl_weight=0.04, lr=4e-4),
    "app_kl03": lambda h, t, c, steps: train_sdft(h, t, c, steps=32, kl_weight=0.3, lr=4e-4),
    "half": lambda h, t, c, steps: train_sdft(h, t, c, steps=steps // 2, kl_weight=KL_WEIGHT),
    "examples_prompt": None,
    "teacher_v2_prompt": None,
    "ctx_distill": lambda h, t, c, steps: train_ctx_distill(h, t, c, steps=steps),
    "onpolicy_mixed": lambda h, t, c, steps: train_on_policy(
        h, t, c, steps=steps, ce_weight=1.0, onp_weight=1.0, rollout_tokens=MAX_TOKENS, temp=1.0
    ),
    "onpolicy_pure": lambda h, t, c, steps: train_on_policy(
        h, t, c, steps=steps, ce_weight=0.0, onp_weight=1.0, rollout_tokens=MAX_TOKENS, temp=1.0
    ),
}


def style_match(rows: list[dict], data: dict) -> dict[str, float]:
    from imprint.judge import nearest_voice, style_vectors

    refs = {c["id"]: style_vectors(c["reference"]) for c in data["characters"]}
    picks = nearest_voice(style_vectors([r["reply"] for r in rows]), refs)
    out: dict[str, list[bool]] = {}
    for r, pick in zip(rows, picks):
        r["style_match"] = pick
        out.setdefault(r["arm"], []).append(pick == r["character"])
    return {arm: round(float(np.mean(v)), 3) for arm, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--characters", default=",".join(DEV))
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--prompts", type=int, default=12)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    data = json.loads(DATASET.read_text())
    ids = args.characters.split(",")
    characters = [c for c in data["characters"] if c["id"] in ids]
    prompts = data["eval_prompts"][: args.prompts]

    t0 = time.perf_counter()
    mx.reset_peak_memory()
    model, tokenizer = mlx_lm.load(MODELS["qwen36"])
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=8, rank=8, latent_dim=256, hidden_dim=256, canonical_dim=128, alpha=8.0
    )
    initial = [(k, mx.array(v)) for k, v in nn.utils.tree_flatten(handle.adapter.parameters())]

    rows: list[dict] = []
    training: dict[str, dict] = {}
    for c in characters:
        handle.adapter.load_weights(initial, strict=True)
        handle.refresh_cache()
        mx.random.seed(0)
        if args.variant in ("examples_prompt", "teacher_v2_prompt"):
            # Prompt-only baselines with no name: 8 real lines in the prompt, soul off.
            training[c["id"]] = {}
            handle.gate(False)
            make = teacher_sys if args.variant == "examples_prompt" else teacher_sys_v2
            arm = "examples" if args.variant == "examples_prompt" else "examples_v2"
            arms = ((arm, make([p["reply"] for p in c["train"][:N_DEMOS]])),)
        else:
            training[c["id"]] = VARIANTS[args.variant](handle, tokenizer, c, args.steps)
            handle.gate(True)
            handle.refresh_cache(inference_dtype=mx.bfloat16)
            arms = (("soul", SOUL_SYS), ("soul_name", name_sys(c)))
        for arm, sys_prompt in arms:
            for i, prompt in enumerate(prompts):
                reply, _, c_toks, _ = gen_once(
                    handle.model, tokenizer, sys_prompt, prompt, max_tokens=MAX_TOKENS
                )
                lc = loop_check(reply)
                rows.append(
                    {
                        "character": c["id"],
                        "prompt_index": i,
                        "prompt": prompt,
                        "arm": arm,
                        "reply": reply,
                        "reply_tokens": c_toks,
                        "loop_flagged": lc.flagged,
                    }
                )
        if args.variant not in ("examples_prompt", "teacher_v2_prompt"):
            training[c["id"]]["generic_qa"] = generic_qa(handle, tokenizer, SOUL_SYS)
        handle.gate(False)
        flagged = {
            a: sum(r["loop_flagged"] for r in rows if r["character"] == c["id"] and r["arm"] == a)
            for a, _ in arms
        }
        print(
            f"{c['id']}: {training[c['id']]} loops {flagged} elapsed {time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    peak = round(mx.get_peak_memory() / 1e9, 2)
    del handle, model
    gc.collect()
    mx.clear_cache()

    style = style_match(rows, data)
    n = len(prompts) * len(characters)
    arm_names = sorted({r["arm"] for r in rows})
    loops = {a: sum(r["loop_flagged"] for r in rows if r["arm"] == a) for a in arm_names}
    at_cap = {
        a: sum(r["reply_tokens"] >= MAX_TOKENS for r in rows if r["arm"] == a) for a in arm_names
    }
    qa = sum(t.get("generic_qa", 0) for t in training.values())
    report = {
        "variant": args.variant,
        "characters": ids,
        "steps": args.steps,
        "loops": loops,
        "replies_per_arm": n,
        "at_token_cap": at_cap,
        "style_match": style,
        "generic_qa": f"{qa}/{len(GENERIC_QA) * len(characters)}",
        "training": training,
        "peak_memory_gb": peak,
        "total_seconds": round(time.perf_counter() - t0, 1),
        "generations": rows,
    }
    out = args.out or REPO_ROOT / "runs" / "lab" / f"{args.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        f"METRIC variant={args.variant} "
        + " ".join(f"loops_{a}={loops[a]}/{n} style_{a}={style.get(a)}" for a in arm_names)
        + f" qa={report['generic_qa']} secs={report['total_seconds']}"
    )


if __name__ == "__main__":
    main()
