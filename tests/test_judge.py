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


def test_nearest_voice_picks_closest_centroid() -> None:
    import numpy as np

    from imprint.judge import nearest_voice

    refs = {"a": np.array([[1.0, 0.0], [0.9, 0.1]]), "b": np.array([[0.0, 1.0], [0.1, 0.9]])}
    replies = np.array([[0.8, 0.2], [0.3, 0.7]])
    assert nearest_voice(replies, refs) == ["a", "b"]


def test_pair_outcome_needs_both_orders_to_agree() -> None:
    from imprint.judge import pair_outcome

    assert pair_outcome(0.9, 0.2) == "win"
    assert pair_outcome(0.1, 0.8) == "loss"
    assert pair_outcome(0.9, 0.9) == "tie"  # the judge always picked A
    assert pair_outcome(0.2, 0.3) == "tie"  # the judge always picked B


def _rate_pairs_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rate_pairs", Path(__file__).resolve().parents[1] / "scripts" / "rate_pairs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cohen_kappa_matches_known_values() -> None:
    module = _rate_pairs_module()
    same = ["win", "loss", "tie", "win"]
    assert module.cohen_kappa(same, same) == 1.0
    # observed 0.5, expected 0.5 -> 0
    assert module.cohen_kappa(["win", "win", "loss", "loss"], ["win", "loss", "win", "loss"]) == 0.0


def test_rater_outcome_follows_the_tested_setup_across_sides() -> None:
    module = _rate_pairs_module()
    pair = {"id": "p001", "first": "soul_name", "a_arm": "name", "b_arm": "soul_name"}
    assert module.rater_outcome(pair, "b") == "win"
    assert module.rater_outcome(pair, "a") == "loss"
    assert module.rater_outcome(pair, "equal") == "tie"
    with pytest.raises(ValueError):
        module.rater_outcome(pair, "B")


def test_copied_share_counts_word_for_word_reuse_of_known_lines() -> None:
    from imprint.judge import copied_share

    known = ["It is only the sacred things that are worth touching, Dorian."]
    recited = "It is only the sacred things that are worth touching, Dorian. But why?"
    own_words = "Holy things are the only ones worth a fingertip, my boy. Why ask?"
    assert copied_share(recited, known) > 0.5
    assert copied_share(own_words, known) == 0.0
    assert copied_share("Too short.", known) == 0.0


def test_qa_answer_matches_rejects_partial_number_and_substring_false_positives() -> None:
    from imprint.corpus import qa_answer_matches

    assert qa_answer_matches("The answer is 3.", "3") is True
    assert qa_answer_matches("3", "3") is True
    assert qa_answer_matches("It handles 30 requests.", "3") is False
    assert qa_answer_matches("There are 13 items.", "3") is False
    assert qa_answer_matches("Roughly 3.14.", "3") is False
    assert qa_answer_matches("About 0.3 seconds.", "3") is False
    assert qa_answer_matches("Mars is the Red Planet.", "mars") is True
    assert qa_answer_matches("A marsh is a wetland.", "mars") is False
    assert qa_answer_matches("Tokyo.", "tokyo") is True
    # Spelled-out standalone integer words pass without introducing substring false positives
    assert qa_answer_matches("Eight.", "8") is True
    assert qa_answer_matches("It handles thirty requests.", "30") is True
    assert qa_answer_matches("Two hundred and forty.", "240") is True
    assert qa_answer_matches("Zero degrees.", "0") is True
    assert qa_answer_matches("It handles thirty requests.", "3") is False
    assert qa_answer_matches("Thirteen items.", "3") is False
    assert qa_answer_matches("A nonzero value.", "0") is False
    assert qa_answer_matches("Pitch a tent.", "10") is False
