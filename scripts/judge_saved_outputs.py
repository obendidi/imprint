"""Re-score the replies saved in the benchmark files with the loop check.

Writes docs/judge_saved_outputs.json and prints one row per arm: how many replies were saved,
how many the loop check flags, and the style checklist score of those same replies.

    uv run python scripts/judge_saved_outputs.py
"""

from __future__ import annotations

import json
from pathlib import Path

from imprint.judge import loop_check

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _arms() -> list[tuple[str, str, list[dict]]]:
    rows: list[tuple[str, str, list[dict]]] = []
    gemma = json.loads((DOCS / "gemma_direct_benchmark.json").read_text())
    for arm, data in gemma["arms"].items():
        if data:
            rows.append(("Gemma-4, trained directly", arm, data["samples"]))
    moe = json.loads((DOCS / "moe_benchmarks.json").read_text())
    labels = {
        "primary_source": "Qwen3.6",
        "cross_family_port_target": "Gemma-4, moved from Qwen3.6",
    }
    for run in moe["runs"]:
        for arm, data in run["arms"].items():
            if data:
                rows.append((labels[run["role"]], arm, data["samples"]))
    llama = json.loads((DOCS / "lora_llamacpp_results.json").read_text())
    for arm, data in llama["arms"].items():
        rows.append(("llama.cpp export", arm, data["samples"]))
    return rows


def main() -> None:
    report = []
    print(f"{'setup':30} {'arm':26} {'saved':>5} {'flagged':>7} {'checklist':>9}")
    for setup, arm, samples in _arms():
        checked = []
        for s in samples:
            text = s.get("output") or s.get("reply") or ""
            check = loop_check(text)
            checked.append({"prompt": s["prompt"], "checklist": s["rubric"], **check.to_dict()})
        flagged = sum(c["flagged"] for c in checked)
        checklist = sum(c["checklist"] for c in checked) / len(checked)
        print(f"{setup:30} {arm:26} {len(checked):>5} {flagged:>7} {checklist:>9.2f}")
        report.append(
            {
                "setup": setup,
                "arm": arm,
                "saved_replies": len(checked),
                "flagged": flagged,
                "checklist_mean_of_saved": round(checklist, 4),
                "replies": checked,
            }
        )
    out = DOCS / "judge_saved_outputs.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
