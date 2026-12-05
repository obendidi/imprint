"""Score roleplay benchmark replies with outside judges.

1. Loop check and copy check on every reply. The copy check measures how much of a reply
   repeats the character's training lines word for word.
2. Style match: StyleDistance picks, for each reply, the character whose held-out real lines it
   is closest to. Real training lines are scored the same way as a ceiling.
3. Pairwise (--pairwise): a judge model from another family answers "which reply sounds more
   like <character>?" for pairs of arms on the same message, in both orders. A side wins only
   when both orders agree. For original characters, which the judge can't know, the question
   also shows 4 of their held-out reference lines.

    uv run --group judge python scripts/judge_roleplay.py docs/roleplay/generations_qwen36.json
    uv run --group judge python scripts/judge_roleplay.py docs/roleplay/generations_qwen36.json --pairwise
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from imprint.judge import (
    MAX_COPIED_SHARE,
    copied_share,
    loop_check,
    nearest_voice,
    pair_outcome,
    pairwise_prompt,
    style_vectors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "benchmarks" / "roleplay" / "characters.json"
JUDGES = {
    "mlx-community/Qwen3.6-35B-A3B-4bit": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit": "mlx-community/Qwen3.6-35B-A3B-4bit",
}
JUDGE_LINES = 4  # reference lines shown to the judge for original characters
# (first, second): the first arm is the one being tested.
COMPARISONS = [
    ("soul", "assistant"),
    ("soul", "examples"),
    ("soul", "name"),
    ("soul_name", "name"),
    ("soul_name", "name_examples"),
    ("name_examples", "name"),
]


def style_scores(data: dict, generations: list[dict]) -> dict[str, Any]:
    chars = data["characters"]
    refs = {c["id"]: style_vectors(c["reference"]) for c in chars}

    real_hits = real_total = 0
    for c in chars:
        picks = nearest_voice(style_vectors([p["reply"] for p in c["train"]]), refs)
        real_hits += sum(p == c["id"] for p in picks)
        real_total += len(picks)

    picks = nearest_voice(style_vectors([g["reply"] for g in generations]), refs)
    for g, pick in zip(generations, picks):
        g["style_match"] = pick
    by_arm: dict[str, list[bool]] = defaultdict(list)
    by_arm_char: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for g in generations:
        hit = g["style_match"] == g["character"]
        by_arm[g["arm"]].append(hit)
        by_arm_char[g["arm"]][g["character"]].append(hit)
    return {
        "encoder": "StyleDistance/styledistance",
        "chance": round(1 / len(chars), 3),
        "real_lines_accuracy": round(real_hits / real_total, 3),
        "accuracy_by_arm": {a: round(float(np.mean(h)), 3) for a, h in by_arm.items()},
        "accuracy_by_arm_and_character": {
            a: {c: round(float(np.mean(h)), 3) for c, h in per.items()}
            for a, per in by_arm_char.items()
        },
    }


def _p_a(model: Any, tokenizer: Any, text: str, token_a: int, token_b: int) -> float:
    import mlx.core as mx

    messages = [{"role": "user", "content": text}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = mx.array(tokenizer.encode(prompt, add_special_tokens=False))[None]
    logits = model(ids)[0, -1].astype(mx.float32)
    pair = mx.softmax(mx.stack([logits[token_a], logits[token_b]]))
    return float(pair[0].item())


def pairwise_scores(data: dict, generations: list[dict], judge_id: str) -> dict[str, Any]:
    import mlx_lm

    model, tokenizer = mlx_lm.load(judge_id)
    token_a = tokenizer.encode("A", add_special_tokens=False)[0]
    token_b = tokenizer.encode("B", add_special_tokens=False)[0]
    chars = {c["id"]: c for c in data["characters"]}
    replies = {(g["character"], g["prompt_index"], g["arm"]): g for g in generations}

    pairs = []
    for first, second in COMPARISONS:
        for (cid, idx, arm), g in replies.items():
            if arm != first or (cid, idx, second) not in replies:
                continue
            other = replies[(cid, idx, second)]
            c = chars[cid]
            lines = c["reference"][:JUDGE_LINES] if c.get("kind") == "original" else None
            p_ab = _p_a(
                model,
                tokenizer,
                pairwise_prompt(
                    c["name"], c["work"], g["prompt"], g["reply"], other["reply"], lines
                ),
                token_a,
                token_b,
            )
            p_ba = _p_a(
                model,
                tokenizer,
                pairwise_prompt(
                    c["name"], c["work"], g["prompt"], other["reply"], g["reply"], lines
                ),
                token_a,
                token_b,
            )
            pairs.append(
                {
                    "character": cid,
                    "prompt_index": idx,
                    "first": first,
                    "second": second,
                    "p_first_as_a": round(p_ab, 4),
                    "p_first_as_b": round(p_ba, 4),
                    "outcome": pair_outcome(p_ab, p_ba),
                }
            )
        print(f"  judged {first} vs {second}", flush=True)

    summary = {}
    for first, second in COMPARISONS:
        outcomes = [p["outcome"] for p in pairs if p["first"] == first and p["second"] == second]
        if not outcomes:
            continue
        wins, losses, ties = (outcomes.count(k) for k in ("win", "loss", "tie"))
        summary[f"{first} vs {second}"] = {
            "win": wins,
            "loss": losses,
            "tie": ties,
            "win_rate": round((wins + 0.5 * ties) / len(outcomes), 3),
        }
    return {"judge_model": judge_id, "summary": summary, "pairs": pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score roleplay replies with outside judges.")
    parser.add_argument("generations", type=Path)
    parser.add_argument("--pairwise", action="store_true", help="also run the pairwise judge")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="character file")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    data = json.loads(args.dataset.read_text())
    report_in = json.loads(args.generations.read_text())
    generations = report_in["generations"]
    train_lines = {c["id"]: [p["reply"] for p in c["train"]] for c in data["characters"]}
    for g in generations:
        g["loop"] = loop_check(g["reply"]).to_dict()
        g["copied_share"] = round(copied_share(g["reply"], train_lines[g["character"]]), 3)

    loops: dict[str, list[bool]] = defaultdict(list)
    copies: dict[str, list[float]] = defaultdict(list)
    for g in generations:
        loops[g["arm"]].append(g["loop"]["flagged"])
        copies[g["arm"]].append(g["copied_share"])
    result: dict[str, Any] = {
        "generations_file": args.generations.name,
        "model_id": report_in["model_id"],
        "loop_flagged_by_arm": {a: f"{sum(v)}/{len(v)}" for a, v in loops.items()},
        "copied_share_by_arm": {a: round(float(np.mean(v)), 3) for a, v in copies.items()},
        "recited_by_arm": {
            a: f"{sum(x > MAX_COPIED_SHARE for x in v)}/{len(v)}" for a, v in copies.items()
        },
        "style": style_scores(data, generations),
    }
    if args.pairwise:
        result["pairwise"] = pairwise_scores(data, generations, JUDGES[report_in["model_id"]])
    result["replies"] = [
        {k: g[k] for k in ("character", "prompt_index", "arm", "style_match", "copied_share")}
        | {"loop_flagged": g["loop"]["flagged"]}
        for g in generations
    ]

    out = args.out or args.generations.with_name(
        args.generations.name.replace("generations", "judge")
    )
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("replies",)}, indent=2)[:4000])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
