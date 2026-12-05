"""Judge lab variants from scripts/lab_soul_loops.py and summarize them.

Each variant file holds soul and soul_name replies for the development characters. The
prompt-only arms (assistant, name, name_examples) don't depend on training, so they come from the
saved first benchmark run; the no-name 8-line arm comes from runs/lab/examples_prompt.json. The
Gemma-4 judge compares them as in judge_roleplay.py and the result is written back into each
variant file. `--summary` then writes docs/roleplay/lab_dev_qwen36.json with the numbers per
variant, without the replies.

    uv run python scripts/judge_lab_variants.py runs/lab/kl10.json runs/lab/ctx_distill.json
    uv run python scripts/judge_lab_variants.py --summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import judge_roleplay
from judge_roleplay import pairwise_scores

from imprint.judge import copied_share

REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = REPO_ROOT / "runs" / "lab"
SUMMARY = REPO_ROOT / "docs" / "roleplay" / "lab_dev_qwen36.json"
JUDGE = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
COMPARISONS = [
    ("soul", "assistant"),
    ("soul", "examples"),
    ("soul", "name"),
    ("soul_name", "name"),
    ("soul_name", "name_examples"),
]


def judge(paths: list[Path]) -> None:
    data = json.loads((REPO_ROOT / "benchmarks" / "roleplay" / "characters.json").read_text())
    saved = json.loads((REPO_ROOT / "docs" / "roleplay" / "generations_qwen36.json").read_text())
    examples = json.loads((LAB_DIR / "examples_prompt.json").read_text())["generations"]
    judge_roleplay.COMPARISONS = COMPARISONS
    for path in paths:
        variant = json.loads(path.read_text())
        chars = set(variant["characters"])
        gens = (
            [
                g
                for g in saved["generations"]
                if g["character"] in chars and g["arm"] in ("assistant", "name", "name_examples")
            ]
            + [g for g in examples if g["character"] in chars]
            + variant["generations"]
        )
        variant["pairwise"] = pairwise_scores(data, gens, JUDGE)
        path.write_text(json.dumps(variant, indent=2, ensure_ascii=False) + "\n")
        print(path.stem, {k: v["win_rate"] for k, v in variant["pairwise"]["summary"].items()})


def summarize() -> None:
    data = json.loads((REPO_ROOT / "benchmarks" / "roleplay" / "characters.json").read_text())
    lines = {c["id"]: [p["reply"] for p in c["train"]] for c in data["characters"]}
    out = {}
    for path in sorted(LAB_DIR.glob("*.json")):
        v = json.loads(path.read_text())
        arms = sorted({g["arm"] for g in v["generations"]})
        copied = {
            a: round(
                sum(
                    copied_share(g["reply"], lines[g["character"]])
                    for g in v["generations"]
                    if g["arm"] == a
                )
                / sum(g["arm"] == a for g in v["generations"]),
                3,
            )
            for a in arms
        }
        out[path.stem] = {
            "variant": v["variant"],
            "characters": v["characters"],
            "replies_per_arm": v["replies_per_arm"],
            "loops": v["loops"],
            "at_token_cap": v["at_token_cap"],
            "style_match": v["style_match"],
            "copied_share": copied,
            "generic_qa": v["generic_qa"],
            "training": v["training"],
            "pairwise": v.get("pairwise", {}).get("summary"),
            "total_seconds": v["total_seconds"],
        }
    SUMMARY.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {SUMMARY} ({len(out)} variants)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge and summarize lab variants.")
    parser.add_argument("variants", type=Path, nargs="*")
    parser.add_argument("--summary", action="store_true", help=f"write {SUMMARY.name}")
    args = parser.parse_args()
    if args.variants:
        judge(args.variants)
    if args.summary:
        summarize()


if __name__ == "__main__":
    main()
