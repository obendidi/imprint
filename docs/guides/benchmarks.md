# Run the benchmarks

**These scripts reproduce every number in these docs on your own Mac.** They run locally with MLX and need the full model downloads.

## MoE voice benchmark

```bash
uv run python scripts/bench_moe.py            # default kl_weight=0.3 (matching the app)
uv run python scripts/bench_moe.py --kl-weight 0.03  # historical 2026-11-27 recipe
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
- **Prompt tokens, end-to-end generation speed (tok/s including prefill + decode), peak memory.**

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

The current result on the reproducible locked dev suite (`U01..U04`) is 82.1 / 100 (control without the method: 27.0). The one-shot blind holdout (`B01..B04`) files were archived outside git to avoid tuning leakage and cannot be rerun from a fresh clone. A plain summary is in [Results](../results.md); full numbers and caveats are in the [Platonic Soul benchmark report](../platonic-soul-results.md).

Two retrieval terms used there:

- **Recall@3:** how often the right fact is in the top 3 results.
- **MRR (mean reciprocal rank):** 1.0 if the right fact is always first, 0.5 if always second, and so on.

## Roleplay benchmark

This benchmark is scored by judges outside Imprint: a loop check, a style encoder, a judge model from another family, and two frontier models that rate a blind sample to check that judge.

```bash
uv run python scripts/build_roleplay_set.py        # optional: rebuild the character set
uv run python scripts/bench_roleplay.py --out docs/roleplay/generations_qwen36_kl03.json  # about 31 min
uv run --group judge python scripts/judge_roleplay.py docs/roleplay/generations_qwen36_kl03.json --pairwise
```

The same scripts run the original characters, with either training recipe:

```bash
D=benchmarks/roleplay/originals.json
uv run python scripts/bench_roleplay.py --dataset $D --out docs/roleplay/generations_qwen36_originals.json
uv run python scripts/bench_roleplay.py --dataset $D --recipe ctx_distill --steps 288 \
    --out docs/roleplay/generations_qwen36_originals_distill.json   # about 2 h 10 min
uv run --group judge python scripts/judge_roleplay.py docs/roleplay/generations_qwen36_originals_distill.json \
    --dataset $D --pairwise
uv run python scripts/judge_head_to_head.py docs/roleplay/generations_qwen36_originals_distill.json \
    docs/roleplay/generations_qwen36_originals.json --dataset $D --out docs/roleplay/headtohead_qwen36_originals.json
```

What it does:

1. **Characters.** [`benchmarks/roleplay/characters.json`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/characters.json) holds 8 famous characters with real lines from public-domain books (Project Gutenberg); [`originals.json`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/originals.json) holds 8 original characters written for the benchmark. The famous ones:
   - Sherlock Holmes
   - Hamlet
   - Long John Silver
   - Ebenezer Scrooge
   - Lord Henry Wotton
   - Elizabeth Bennet
   - Marcus Aurelius
   - Socrates

   Each has 32 training lines and 16 held-out reference lines. A local model wrote the message each training line answers.
2. **Replies.** Every character answers the same 12 modern messages, so the topic doesn't differ between characters. Each message is answered in 6 setups:
   - a generic assistant
   - "You are <name>, from <work>" in the prompt
   - the same plus 8 real lines in the prompt
   - the 8 real lines with no name
   - a soul trained on the 32 lines (KL weight 0.3), with a 3-word prompt and no name
   - the soul plus the name prompt
3. **Scoring.** These checks score the replies:
   - **Loop check:** flags repeated lines, runs of empty bullets and heavy repetition.
   - **Copy check:** the share of a reply's 6-word sequences that appear word for word in the character's training lines. Over 25% counts as reciting.
   - **Style match:** [StyleDistance](https://huggingface.co/StyleDistance/styledistance), an open encoder trained to ignore topic, picks the character whose held-out lines each reply is closest to. Real training lines go through the same test as a ceiling.
   - **Pairwise judge:** Gemma-4 judges Qwen3.6's replies, and the other way round. It's asked which of two replies to the same message sounds more like the character, in both A/B orders; a side wins only when both orders agree. For original characters, the question also shows 4 of their reference lines.
4. **Checking the judge.** `scripts/rate_pairs.py pairs` picks 120 of the judged pairs (3 per character for each comparison) and writes [`pairs_v2_blind.md`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/pairs_v2_blind.md), the instructions and pairs a rater sees, with no setup names. Raters answer A, B or equal and save their answers as `benchmarks/roleplay/ratings_v2_<rater>.json`. `scripts/rate_pairs.py score` reports how often each rater and the judge picked the tested setup, and how often each two of them agree.

   ```bash
   uv run python scripts/rate_pairs.py pairs docs/roleplay/judge_qwen36.json
   uv run python scripts/rate_pairs.py score docs/roleplay/judge_qwen36.json benchmarks/roleplay/ratings_v2_*.json
   ```

   The frontier ratings in the docs were made on the first run (`judge_qwen36.json`, KL weight 0.03).
5. **Training experiments.** `scripts/lab_soul_loops.py` trains souls for 4 development characters with one training variant and prints loops, style match and general QA. It produced the comparisons in [Fixing the loops](../roleplay-benchmark.md#fixing-the-loops).

   ```bash
   uv run --group judge python scripts/lab_soul_loops.py --variant kl10
   uv run --group judge python scripts/lab_soul_loops.py --variant ctx_distill
   ```

6. **Distillation & adapter scaling (`scripts/lab_distill.py`).** Sweeps distillation prompts, steps, adapter depth (`--layers`), rank, attention/linear-attn slots (`--include-attn`), router bias (`--router-bias`), and neutral QA anchors (`--qa-anchors`) on `originals.json` using the shared `imprint.sdft` cache/trainer:

   ```bash
   uv run --group judge python scripts/lab_distill.py \
     --name portal_l24_r16_attn_qa --n-prompts 96 --draws 2 --steps 384 \
     --layers 24 --rank 16 --canonical-dim 256 --alpha 16 \
     --include-attn --router-bias --qa-anchors --full-judge --judge-teacher
   ```

The `judge` dependency group installs `sentence-transformers` and PyTorch for the style encoder. The default install doesn't need them.

## Tests and lint

```bash
uv run pytest
uv run ruff check .
```

The tests use small fake models and run in about a second; they do not download weights.
