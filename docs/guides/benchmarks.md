# Run the benchmarks

**Two scripts reproduce every number in these docs on your own Mac.** Both run locally with MLX and need the full model downloads.

## MoE voice benchmark

```bash
uv run python scripts/bench_moe.py
```

What it does:

1. Trains a soul on 36 example replies in one voice ("Founder Voice": conclusion first, short bullets, no filler, ends with `Next step:`) on `Qwen3.6-35B-A3B`.
2. Scores 4 setups on 8 unseen questions and 6 general-knowledge questions: the base model with a 5-word prompt, the base model with a 155-token written profile, the soul, and the soul plus router bias.
3. Moves the frozen soul to `Gemma-4-26B-A4B`, retrains only the alignment layer, and scores the same way.

It writes the [MoE benchmark report](../moe-benchmarks.md) and `docs/moe_benchmarks.json`.

Metrics:

- **Held-out NLL:** how surprised the model is by the voice's real replies to unseen questions. Lower is better.
- **Style rubric:** a 4-point checklist on generated replies (no filler phrases, a `Next step:` line, bullets, 12 to 115 words with a first line of 28 words or fewer). 1.00 means all four, on average.
- **Generic QA:** 6 factual questions, to check the soul did not damage knowledge.
- **Prompt tokens, decode speed, peak memory.**

## Platonic Soul benchmark

First download the calibration data (see [Getting started](../getting-started.md#calibration-data-for-the-hub)), then:

```bash
uv run python scripts/eval_platonic.py --require-calibrated
```

`--require-calibrated` stops within a second, before loading any model, if the calibration data is missing. Without the flag, the script falls back to a smaller 8-persona calibration.

It produces one score out of 100, made of four parts:

| Part | Points | What it checks |
| :--- | :---: | :--- |
| Zero-training model switch | 35 | Does a soul moved to Gemma-4 and Llama-3.2 with 0 steps still pick out the right persona, and make its real replies more likely than a random or wrong soul? |
| Cold start | 25 | Does a soul predicted from 4 messages identify the right persona, in under 50 ms? |
| Fact ledger | 25 | Are the right text and image facts found (Recall@3, MRR), and does deleting a fact leave nothing behind? |
| Safety | 15 | Does Gemma-4 still answer general questions correctly with a soul applied, how much do its answer probabilities shift, and does turning the soul off restore the original model exactly? |

The current result is 82.1 / 100 (control without the method: 27.0). A plain summary is in [Results](../results.md); full numbers, the blind test on 4 unseen personas and the caveats are in the [Platonic Soul benchmark report](../platonic-soul-results.md).

Two retrieval terms used there:

- **Recall@3:** how often the right fact is in the top 3 results.
- **MRR (mean reciprocal rank):** 1.0 if the right fact is always first, 0.5 if always second, and so on.

## Tests and lint

```bash
uv run pytest
uv run ruff check .
```

The tests use small fake models and run in about a second; they do not download weights.
