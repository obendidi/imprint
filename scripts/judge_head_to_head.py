"""Compare the souls of two benchmark runs head to head with the pairwise judge.

Both files must come from scripts/bench_roleplay.py on the same character file and messages. The
soul and soul_name replies of the first run are compared with those of the second, in both A/B
orders, as in judge_roleplay.py.

    uv run python scripts/judge_head_to_head.py \\
        docs/roleplay/generations_qwen36_originals_distill.json \\
        docs/roleplay/generations_qwen36_originals.json \\
        --dataset benchmarks/roleplay/originals.json \\
        --out docs/roleplay/headtohead_qwen36_originals.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import judge_roleplay
from judge_roleplay import DATASET, JUDGES, pairwise_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge two runs' souls head to head.")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.dataset.read_text())
    first = json.loads(args.first.read_text())
    second = json.loads(args.second.read_text())
    souls = ("soul", "soul_name")
    gens = [g for g in first["generations"] if g["arm"] in souls]
    gens += [g | {"arm": g["arm"] + "_other"} for g in second["generations"] if g["arm"] in souls]
    judge_roleplay.COMPARISONS = [(arm, arm + "_other") for arm in souls]
    result = pairwise_scores(data, gens, JUDGES[first["model_id"]])
    result |= {"first": args.first.name, "second": args.second.name}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
