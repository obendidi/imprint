"""Roleplay benchmark: generate in-character replies for every character and arm.

For each character in benchmarks/roleplay/characters.json, the model answers the same 12 test
messages in six arms:

- assistant:      no character, "You are a helpful assistant."
- name:           "You are <name>, from <work>." The model's own idea of the character.
- name_examples:  the same, plus 8 of the character's real training lines in the prompt.
- examples:       the 8 lines in the prompt with no name: the prompt-only way to give a model a
                  voice it doesn't know by name.
- soul:           a soul trained on the 32 training lines, with a 3-word prompt and no name.
- soul_name:      the same soul, with the name prompt.

Replies are greedy (temperature 0), as in the app. Scoring is separate: scripts/judge_roleplay.py.

`--recipe` picks how the soul is trained:

- sft (default): on the 32 real lines, cross-entropy plus a KL penalty to the base model.
- ctx_distill: context distillation. The base model, given 8 random real lines in its prompt,
  answers 48 everyday messages (none of them test messages) twice; the soul learns to match its
  next-token distribution on those replies without the lines.

`--dataset` picks the character file: benchmarks/roleplay/characters.json (famous characters,
default) or benchmarks/roleplay/originals.json (characters written for the benchmark).

    uv run python scripts/bench_roleplay.py                       # Qwen3.6, all characters
    uv run python scripts/bench_roleplay.py --characters holmes --prompts 2 --steps 8  # smoke test
    uv run python scripts/bench_roleplay.py --dataset benchmarks/roleplay/originals.json \
        --recipe ctx_distill --out docs/roleplay/generations_qwen36_originals_distill.json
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
import mlx_lm
from bench_moe import gen_once

from imprint.corpus import GENERIC_QA, qa_answer_matches
from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import (
    TrainingExample,
    evaluate_examples_nll_and_kl,
    run_context_distillation,
    run_sdft_consolidation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "benchmarks" / "roleplay" / "characters.json"
MODELS = {
    "qwen36": "mlx-community/Qwen3.6-35B-A3B-4bit",
    "gemma4": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
}
ASSISTANT_SYS = "You are a helpful assistant."
SOUL_SYS = "Reply to the user."
N_PROMPT_EXAMPLES = 8
MAX_TOKENS = 160
LR = 5e-4
# KL to the base model, per token. At 0.03, 30 to 40% of soul replies looped; 0.3 keeps the
# soul close enough to the base model to stop that (docs/roleplay-benchmark.md).
KL_WEIGHT = 0.3
DISTILL_DRAWS = 2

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


def name_sys(character: dict) -> str:
    return f"You are {character['name']}, from {character['work']}. Stay in character."


def _lines(character: dict) -> str:
    return "\n".join(f"- {p['reply']}" for p in character["train"][:N_PROMPT_EXAMPLES])


def examples_sys(character: dict) -> str:
    return f"{name_sys(character)}\n\nLines {character['name']} has said:\n{_lines(character)}"


def lines_sys(character: dict) -> str:
    return (
        f"{SOUL_SYS}\n\nReply in the same voice as these lines you have said:\n{_lines(character)}"
    )


def distill_sys(lines: list[str]) -> str:
    joined = "\n".join(f"- {line}" for line in lines)
    return (
        f"{SOUL_SYS}\n\nYou speak in the same voice as these lines you have said:\n{joined}\n\n"
        "Answer the message in your own words and in this voice. Do not quote these lines."
    )


def distill_teacher(character: dict, seed: int = 0) -> list[tuple[str, str]]:
    """(system prompt, message) pairs for context distillation, 8 random real lines each."""
    rng = random.Random(seed)
    lines = [p["reply"] for p in character["train"]]
    return [
        (distill_sys(rng.sample(lines, N_PROMPT_EXAMPLES)), message)
        for _ in range(DISTILL_DRAWS)
        for message in DISTILL_PROMPTS
    ]


def train_soul(handle: Any, tokenizer: Any, character: dict, recipe: str, steps: int) -> dict:
    examples = [
        TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
        for p in character["train"]
    ]
    if recipe == "sft":
        m = run_sdft_consolidation(
            handle,
            tokenizer,
            examples,
            minimal_system_prompt=SOUL_SYS,
            mode="source",
            steps=steps,
            lr=LR,
            kl_weight=KL_WEIGHT,
            max_kl_gate=2.5,
        )
        return {
            "steps": m.steps,
            "nll_before": round(m.nll_before, 4),
            "nll_after": round(m.nll_after, 4),
            "kl_drift": round(m.kl_drift, 4),
            "promoted": m.promoted,
            "wall_seconds": round(m.wall_seconds, 1),
        }
    nll_before, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    m = run_context_distillation(
        handle,
        tokenizer,
        distill_teacher(character),
        student_system_prompt=SOUL_SYS,
        steps=steps,
        lr=LR,
    )
    nll_after, kl = evaluate_examples_nll_and_kl(
        handle, tokenizer, examples, minimal_system_prompt=SOUL_SYS
    )
    return {
        "steps": m.steps,
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "kl_drift": round(kl, 4),
        "teacher_replies": m.teacher_replies,
        "distill_kl_first": round(m.kl_first, 4),
        "distill_kl_last": round(m.kl_last, 4),
        "wall_seconds": round(m.wall_seconds, 1),
    }


def generate_arm(
    handle: Any, tokenizer: Any, character: dict, prompts: list[str], arm: str, sys_prompt: str
) -> list[dict]:
    rows = []
    for i, prompt in enumerate(prompts):
        reply, p_toks, c_toks, wall = gen_once(
            handle.model, tokenizer, sys_prompt, prompt, max_tokens=MAX_TOKENS
        )
        rows.append(
            {
                "character": character["id"],
                "prompt_index": i,
                "prompt": prompt,
                "arm": arm,
                "reply": reply,
                "prompt_tokens": p_toks,
                "reply_tokens": c_toks,
                "tok_s": round(c_toks / wall, 1),
            }
        )
    return rows


def generic_qa_with_replies(
    handle: Any, tokenizer: Any, sys_prompt: str
) -> tuple[int, list[dict[str, Any]]]:
    hits = 0
    samples: list[dict[str, Any]] = []
    for question, answer in GENERIC_QA:
        out, _, _, _ = gen_once(handle.model, tokenizer, sys_prompt, question, max_tokens=256)
        matched = qa_answer_matches(out, answer)
        hits += int(matched)
        samples.append({"question": question, "expected": answer, "reply": out, "matched": matched})
    return hits, samples


def generic_qa(handle: Any, tokenizer: Any, sys_prompt: str) -> int:
    hits, _ = generic_qa_with_replies(handle, tokenizer, sys_prompt)
    return hits


def run(
    model_key: str,
    character_ids: list[str] | None,
    n_prompts: int,
    steps: int,
    *,
    dataset: Path = DATASET,
    recipe: str = "sft",
) -> dict:
    data = json.loads(dataset.read_text())
    characters = [c for c in data["characters"] if not character_ids or c["id"] in character_ids]
    prompts = data["eval_prompts"][:n_prompts]
    model_id = MODELS[model_key]

    mx.reset_peak_memory()
    model, tokenizer = mlx_lm.load(model_id)
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=8, rank=8, latent_dim=256, hidden_dim=256, canonical_dim=128, alpha=8.0
    )
    initial = [(k, mx.array(v)) for k, v in nn.utils.tree_flatten(handle.adapter.parameters())]

    generations: list[dict] = []
    training: dict[str, dict] = {}
    t0 = time.perf_counter()

    handle.gate(False)
    base_qa = generic_qa(handle, tokenizer, ASSISTANT_SYS)
    for character in characters:
        arms = [
            ("assistant", ASSISTANT_SYS),
            ("name", name_sys(character)),
            ("name_examples", examples_sys(character)),
            ("examples", lines_sys(character)),
        ]
        for arm, sys_prompt in arms:
            generations += generate_arm(handle, tokenizer, character, prompts, arm, sys_prompt)

        handle.adapter.load_weights(initial, strict=True)
        handle.refresh_cache()
        mx.random.seed(0)
        metrics = train_soul(handle, tokenizer, character, recipe, steps)
        handle.gate(True)
        handle.refresh_cache(inference_dtype=mx.bfloat16)
        generations += generate_arm(handle, tokenizer, character, prompts, "soul", SOUL_SYS)
        generations += generate_arm(
            handle, tokenizer, character, prompts, "soul_name", name_sys(character)
        )
        soul_qa = generic_qa(handle, tokenizer, SOUL_SYS)
        handle.gate(False)
        training[character["id"]] = metrics | {"generic_qa": f"{soul_qa}/{len(GENERIC_QA)}"}
        print(
            f"{character['name']}: {training[character['id']]}, "
            f"elapsed {time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    report = {
        "model_id": model_id,
        "date": time.strftime("%Y-%m-%d"),
        "hardware": "Apple M4 Pro 48 GB (MLX, 4-bit)",
        "dataset": dataset.name,
        "recipe": recipe,
        "settings": {
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "train_lines": len(characters[0]["train"]) if characters else 0,
            "steps": steps,
            "lr": LR,
            "kl_weight": KL_WEIGHT,
            "soul_system_prompt": SOUL_SYS,
            "prompt_examples": N_PROMPT_EXAMPLES,
        },
        "base_generic_qa": f"{base_qa}/{len(GENERIC_QA)}",
        "training": training,
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "generations": generations,
    }
    del handle, model, tokenizer
    gc.collect()
    mx.clear_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate roleplay benchmark replies.")
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen36")
    parser.add_argument("--characters", help="comma-separated character ids (default: all)")
    parser.add_argument("--prompts", type=int, default=12, help="number of test messages")
    parser.add_argument("--steps", type=int, default=96, help="training steps per soul")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="character file")
    parser.add_argument("--recipe", choices=["sft", "ctx_distill"], default="sft")
    parser.add_argument("--out", type=Path, help="output JSON path")
    args = parser.parse_args()
    ids = args.characters.split(",") if args.characters else None
    report = run(
        args.model, ids, args.prompts, args.steps, dataset=args.dataset, recipe=args.recipe
    )
    out = args.out or REPO_ROOT / "docs" / "roleplay" / f"generations_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
