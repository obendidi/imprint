"""The loop check flags the broken replies saved in the benchmark files and passes the clean ones."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from imprint.judge import loop_check

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _saved(file: str, path: list, index: int) -> str:
    node = json.loads((DOCS / file).read_text())
    for key in path:
        node = node[key]
    sample = node["samples"][index]
    return sample.get("output") or sample["reply"]


@pytest.mark.parametrize(
    ("file", "path", "index", "reason"),
    [
        (
            "gemma_direct_benchmark.json",
            ["arms", "shared_expert_portal"],
            1,
            "a line repeats 3 times",
        ),
        (
            "moe_benchmarks.json",
            ["runs", 1, "arms", "shared_expert_portal"],
            2,
            "of word triples repeat",
        ),
        ("lora_llamacpp_results.json", ["arms", "soul"], 3, "a line repeats 4 times"),
        ("lora_llamacpp_results.json", ["arms", "soul"], 5, "49 empty bullets in a row"),
    ],
)
def test_flags_saved_broken_replies(file: str, path: list, index: int, reason: str) -> None:
    check = loop_check(_saved(file, path, index))
    assert check.flagged
    assert any(reason in r for r in check.reasons)


def test_passes_every_other_saved_reply() -> None:
    broken = {
        ("gemma_direct_benchmark.json", "shared_expert_portal", 1),
        ("moe_benchmarks.json", "shared_expert_portal@1", 2),
        ("lora_llamacpp_results.json", "soul", 3),
        ("lora_llamacpp_results.json", "soul", 5),
    }
    replies = []
    gemma = json.loads((DOCS / "gemma_direct_benchmark.json").read_text())
    for arm, data in gemma["arms"].items():
        for i, s in enumerate((data or {}).get("samples", [])):
            replies.append((("gemma_direct_benchmark.json", arm, i), s["output"]))
    moe = json.loads((DOCS / "moe_benchmarks.json").read_text())
    for r_idx, run in enumerate(moe["runs"]):
        for arm, data in run["arms"].items():
            for i, s in enumerate((data or {}).get("samples", [])):
                key = arm if r_idx == 0 else f"{arm}@{r_idx}"
                replies.append((("moe_benchmarks.json", key, i), s["output"]))
    llama = json.loads((DOCS / "lora_llamacpp_results.json").read_text())
    for arm, data in llama["arms"].items():
        for i, s in enumerate(data["samples"]):
            replies.append((("lora_llamacpp_results.json", arm, i), s["reply"]))

    clean = [(key, text) for key, text in replies if key not in broken]
    assert len(clean) == len(replies) - len(broken)
    flagged = [key for key, text in clean if loop_check(text).flagged]
    assert flagged == []


def test_markdown_quote_lines_do_not_count_as_repeats() -> None:
    text = "> **Done**\n>\n> Latency fell.\n>\n> Thanks all.\n>\n"
    assert not loop_check(text).flagged


def test_short_refrain_is_not_flagged() -> None:
    assert not loop_check("Words, words, words.").flagged
