# Results

**A soul trained on 36 replies got the model to 0.94 of a 4-point style checklist with a 5-word prompt, against 0.50 for the base model and 1.00 for a 155-token written profile. Moved to another model family with no training, souls were still recognizable 78% of the time.** Every number here was measured locally on one Apple M4 Pro (48 GB) with 4-bit MLX models and $0 of cloud compute. The test sets are small, so read the numbers as evidence that the mechanism works, not as precise rates.

## How to read the numbers

- **Style score:** a 4-point checklist for one target voice, checked on generated replies: no filler phrases, a `Next step:` line, bullets, and a short reply with a short first line. 1.00 means all four. It is not a human rating.
- **Nats per token:** how much more likely the model finds a person's real replies with the soul on than off. Higher is better; 0 means no effect.
- **Persona identified:** given 4 personas' real replies, how often the soul made its own persona's replies the most likely. Chance is 25%.
- **General QA:** factual questions, to check that a soul does not damage what the model knows.

## Voice benchmark

One voice ("Founder Voice": conclusion first, short bullets, no filler, a `Next step:` line), trained on 36 example replies and tested on 8 questions it had not seen. Run on 2026-11-27.

| | Base model, 5-word prompt | Hand-written 155-token profile | Soul, 5-word prompt |
| :--- | :---: | :---: | :---: |
| Style score on Qwen3.6 | 0.50 | 1.00 | 0.94 |
| Style score after moving to Gemma-4 | 0.56 | 1.00 | 0.91 |
| Style score, soul trained directly on Gemma-4 | 0.56 | 1.00 | 0.84 |
| General QA, Qwen3.6 | 5/6 | 6/6 | 6/6 |
| General QA, Gemma-4 | 6/6 | 6/6 | 6/6 |
| Prompt tokens per message | 40 | 155 | 40 |
| Generation speed on Qwen3.6 (end-to-end) | 85.2 tok/s | 67.0 tok/s | 67.4 tok/s |

- The direct Gemma-4 row was measured on 2026-12-04 with the same recipe (36 examples, 108 steps); training took 115 s and peaked at 21.5 GB. In these single runs, moving the Qwen3.6 soul to Gemma-4 (0.91) beat training on Gemma-4 directly (0.84). Raw output: [`docs/gemma_direct_benchmark.json`](https://github.com/obendidi/imprint/blob/main/docs/gemma_direct_benchmark.json).
- For the "after moving to Gemma-4" row, the soul stayed frozen and only the thin per-model alignment layer was retrained. The soul's 256 numbers were bit-identical before and after the move.
- With the soul switched off, the model's outputs matched the original model exactly (measured drift 0.0) on both models.
- The soul is 1 KB. The adapter it generates is 0.94 MiB on Qwen3.6 and 1.80 MiB on Gemma-4.
- An optional 4 KiB router bias changed the style score by less than 0.01.

Reproduce with `uv run python scripts/bench_moe.py`. Raw numbers: [MoE benchmark report](moe-benchmarks.md).

## Loops the checklist misses

The style checklist doesn't look for repetition, so a reply that loops can still score 0.75 or 1.00. `scripts/judge_saved_outputs.py` re-scores the saved replies with a loop check: a line repeated 3 or more times, 3 or more empty bullets in a row, or more than 25% repeated word triples. The MoE runs saved 3 of their 8 replies per arm; the llama.cpp run saved all 8.

| Replies flagged | Base, 5-word prompt | 155-token profile | Soul |
| :--- | :---: | :---: | :---: |
| Qwen3.6 | 0 of 3 | 0 of 3 | 0 of 3 |
| Gemma-4, soul moved from Qwen3.6 | 0 of 3 | 0 of 3 | 1 of 3 |
| Gemma-4, soul trained directly | 0 of 3 | 0 of 3 | 1 of 3 |
| llama.cpp export | 0 of 8 | not run | 2 of 8 |

The flagged replies repeat a line three times, repeat one sentence pattern until the token limit, repeat `Next step:` four times, or print 49 empty bullets. Soul replies also invent figures the question didn't give, such as "10x throughput", which no check here catches. `scripts/bench_moe.py` now saves all 8 replies per arm, each with its loop flag. Raw output: [`docs/judge_saved_outputs.json`](https://github.com/obendidi/imprint/blob/main/docs/judge_saved_outputs.json).

## Roleplay benchmark

Souls trained on 32 real lines each for 8 famous book characters (Sherlock Holmes, Hamlet, Long John Silver, Scrooge, Lord Henry Wotton, Elizabeth Bennet, Marcus Aurelius, Socrates), on Qwen3.6, compared with prompt-only setups on 12 modern messages. Scored by a loop check, a style encoder, a judge model from another family (Gemma-4) and, on a blind sample of 120 pairs, two frontier models.

| | Name prompt | Name + 8 real lines | 8 real lines, no name | Soul | Soul + name |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Replies flagged as loops | 0 of 96 | 0 of 96 | 0 of 96 | 11 of 96 | 1 of 96 |
| Replies that recite the lines | 0 of 96 | 3 of 96 | 51 of 96 | 0 of 96 | 0 of 96 |
| Style match (chance 12.5%, real lines 53%) | 24% | 32% | 53% | 30% | 53% |

Measured 2026-12-05 with a KL weight of 0.3. In the first run, with 0.03, 58 of the 192 soul replies looped.

- Soul + name beat the name prompt in 57% of the judge's comparisons and name + 8 lines in 56%.
- With no name, the soul never beat the name prompt, and the prompt with 8 real lines beat it in 95 of 96 comparisons. Half of that prompt's replies recite the lines, so the gap is partly copying, but not only.
- On the first run's replies, the two frontier models agreed with each other on 85% of pairs and with the local judge on 59% and 60%.
- On 8 original characters written for the benchmark, an 8-layer soul trained with context distillation beat the standard soul in 89 of 96 head-to-head comparisons and never looped, but 8 of the character's lines in the prompt still beat it in 92 of 96. Scaling PorTAL to 24 layers + attention/linear-attn + router bias + 16 QA anchors in offline `scripts/lab_distill.py` lifted `soul vs 8 lines` to 26% (33% vs non-reciting teacher), `soul vs name` to 79%, and kept 0/192 loops and 40/48 general QA. Caveats: this L24 recipe ran in the offline lab script (not yet wired into the interactive app's 8-layer consolidator), and a matched `portal_l24_r16_attn` no-anchor ablation has not been run yet (the 35/48 no-anchor comparison used direct LoRA).

Full results, per-character numbers and caveats: [Roleplay benchmark](roleplay-benchmark.md).

## Zero-training switch and cold start

The research benchmark (`scripts/eval_platonic.py`) checks the hub on three model families: Qwen3.6, Gemma-4 and Llama-3.2. Its final check was a one-shot blind test (`B01..B04`) run once with no tuning: 4 personas the hub had never seen (a German checklist writer, a Socratic coach, a tactical SITREP writer, a Spanish essayist), 4 fresh prompts and 12 fresh facts. *(Archived caveat: `B01..B04` blind holdout files were kept outside git to prevent tuning leakage and cannot be rerun from a fresh clone; `scripts/eval_platonic.py` reproduces the locked `U01..U04` dev suite.)*

| Blind test | Result |
| :--- | :--- |
| Persona identified after a 0-step switch | 78% (Gemma-4 75%, Llama-3.2 81%) |
| Persona identified after a cold start from 4 messages | 75% (Qwen3.6 56%, Gemma-4 88%, Llama-3.2 81%) |
| Cold start time | 35.3 ms per prediction on CPU |
| General QA on Gemma-4 with each of the 4 souls | 48/48; mean shift in answer probabilities (KL) 0.0047 |
| Model output with the soul off | identical to the original model |
| Fact search, research ledger with text and images | right fact in the top 3 for 10 of 12 queries; 2 of 2 cross-language, 2 of 4 image queries; 0 leftovers after deletion |

On its development suite the benchmark scores 82.1 out of 100, against 27.0 for the same pipeline without the method. The breakdown and the per-round history are in the [Platonic Soul benchmark report](platonic-soul-results.md). Reproduce with `uv run python scripts/eval_platonic.py --require-calibrated` after downloading the [calibration data](getting-started.md#calibration-data-for-the-hub).

## In the app

Measured through the app's engine on 2026-12-03, with the 4 held-out personas in `benchmarks/personas.json`. Values are nats per token, soul on versus off.

| Soul | Steered model | U01 | U02 | U03 | U04 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Read on Qwen3.6 from 6 example replies | Gemma-4, 0 training steps | +1.52 | +2.09 | +0.80 | +1.28 |
| Cold start from 4 messages | Gemma-4 | +2.15 | +2.15 | +0.75 | +0.37 |
| Read on Qwen3.6 from 6 example replies | Qwen3.6 | −0.08 | −0.08 | −0.14 | −0.25 |
| Cold start from 4 messages | Qwen3.6 | +0.05 | −0.09 | −0.03 | −0.01 |

Steering Qwen3.6 made replies less likely, so the app reads souls on Qwen3.6 but steers only Gemma-4 and Llama-3.2.

Timings on the same machine:

| Action | Time |
| :--- | :--- |
| Wizard bake: 36 example replies, 32 steps, Qwen3.6 (2026-12-04) | 104 s, of which 89 s training |
| Later soul-only update, 32 steps (2026-12-04) | 87 s |
| 0-step switch from Qwen3.6 to Gemma-4, model files cached | 10.5 s |
| Cold start, after the first call | 33.8 to 34.9 ms |
| Cold start, first call in a session | about 13 s |

## Outside Imprint

The same trained soul, exported as a LoRA adapter and run in llama.cpp 1.1.0 on the same Mac (GGUF `Q4_K_M` base, 2026-12-04): style score 0.50 without the soul and 0.84 with it, general QA 5/6 and 6/6. 2 of the 8 soul replies looped. Inside Imprint the soul reaches 0.94. Details: [Run a soul in llama.cpp](guides/llama-cpp.md).

## What these numbers don't show

- **Small samples.** One voice with 8 test questions; 4 unseen personas with 4 prompts each.
- **Likelihood is not text.** Persona identification and the nats table measure how likely the model finds real replies. On generated text after a 0-step switch, a per-persona format checklist scored 0.175 out of 1 on Gemma-4 (8 replies). The hub moves probabilities more than it changes what the model writes.
- **No human ratings.** Nobody has rated whether replies sound like the person. On the roleplay benchmark, two frontier models stand in.
- **One machine.** Everything ran on one M4 Pro.
- **Not measured:** long conversations (100+ turns), group scenes, effects on safety refusals.

The full list of limits and known issues is in [Limits and status](status.md).
