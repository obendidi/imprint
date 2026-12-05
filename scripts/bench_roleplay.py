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

    uv run python scripts/bench_roleplay.py                       # Qwen3.6, all characters
    uv run python scripts/bench_roleplay.py --characters holmes --prompts 2 --steps 8  # smoke test
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from bench_moe import gen_once

from imprint.corpus import GENERIC_QA
from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import TrainingExample, run_sdft_consolidation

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


def generic_qa(handle: Any, tokenizer: Any, sys_prompt: str) -> int:
    hits = 0
    for question, answer in GENERIC_QA:
        out, _, _, _ = gen_once(handle.model, tokenizer, sys_prompt, question, max_tokens=48)
        hits += answer.lower() in out.lower()
    return hits


def run(model_key: str, character_ids: list[str] | None, n_prompts: int, steps: int) -> dict:
    data = json.loads(DATASET.read_text())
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
        examples = [
            TrainingExample(prompt=p["prompt"], preferred_response=p["reply"])
            for p in character["train"]
        ]
        metrics = run_sdft_consolidation(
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
        handle.gate(True)
        handle.refresh_cache(inference_dtype=mx.bfloat16)
        generations += generate_arm(handle, tokenizer, character, prompts, "soul", SOUL_SYS)
        generations += generate_arm(
            handle, tokenizer, character, prompts, "soul_name", name_sys(character)
        )
        soul_qa = generic_qa(handle, tokenizer, SOUL_SYS)
        handle.gate(False)
        training[character["id"]] = {
            "steps": metrics.steps,
            "nll_before": round(metrics.nll_before, 4),
            "nll_after": round(metrics.nll_after, 4),
            "kl_drift": round(metrics.kl_drift, 4),
            "promoted": metrics.promoted,
            "wall_seconds": round(metrics.wall_seconds, 1),
            "generic_qa": f"{soul_qa}/{len(GENERIC_QA)}",
        }
        print(
            f"{character['name']}: trained in {metrics.wall_seconds:.0f}s "
            f"(nll {metrics.nll_before:.2f}->{metrics.nll_after:.2f}, kl {metrics.kl_drift:.2f}, "
            f"promoted={metrics.promoted}), QA {soul_qa}/{len(GENERIC_QA)}, "
            f"elapsed {time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    report = {
        "model_id": model_id,
        "date": time.strftime("%Y-%m-%d"),
        "hardware": "Apple M4 Pro 48 GB (MLX, 4-bit)",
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
    parser.add_argument("--out", type=Path, help="output JSON path")
    args = parser.parse_args()
    ids = args.characters.split(",") if args.characters else None
    report = run(args.model, ids, args.prompts, args.steps)
    out = args.out or REPO_ROOT / "docs" / "roleplay" / f"generations_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
