# Limits and status

**Imprint is a research prototype that runs end to end on one machine.** The app trains a soul from your replies, switches models with or without training, builds a soul from 4 messages, and keeps facts in a ledger you can edit. The image-capable fact ledger is still in the research pipeline only.

## What works in the app today

- Training the adapter from the wizard, imported text and chat corrections, with automatic rollback.
- A 1 KB hub soul, refreshed from your example replies after each kept consolidation, included in the export.
- Switching models with 0 training steps through the hub (to Gemma-4 or Llama-3.2), or by retraining the alignment layer (any listed model).
- Cold start: a soul predicted from up to 4 messages and applied to the loaded model.
- An editable system line per data folder.
- Chat with base and imprinted replies side by side, with ledger facts in the prompt.
- Preview mode without models.

## Measured in the app

Measured on 2026-12-03 on an Apple M4 Pro (48 GB), 4-bit MLX models, with the 4 held-out test personas in `benchmarks/personas.json`. The number is how much more likely the model finds each persona's real replies with the soul on than off, in nats per token (higher is better, 0 means no effect).

| Soul | Steered model | U01 | U02 | U03 | U04 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Read on Qwen3.6 from 6 example replies | Gemma-4 (0 training steps) | +1.52 | +2.09 | +0.80 | +1.28 |
| Cold start from 4 messages | Gemma-4 | +2.15 | +2.15 | +0.75 | +0.37 |
| Read on Qwen3.6 from 6 example replies | Qwen3.6 | −0.08 | −0.08 | −0.14 | −0.25 |
| Cold start from 4 messages | Qwen3.6 | +0.05 | −0.09 | −0.03 | −0.01 |

The hub has a learned gate for Gemma-4 and Llama-3.2 but not for Qwen3.6, and steering Qwen3.6 made replies less likely. So the app reads souls on any of the three models but only steers Gemma-4 and Llama-3.2.

Other measurements from the same run:

- **Cold start:** 33.8 to 34.9 ms per prediction. The first call in a session takes about 13 s because it trains the predictor (11.4 s) and loads the text encoder.
- **0-step switch from Qwen3.6 to Gemma-4:** 10.5 s with the model files already in the OS cache. That covers reading the soul on Qwen3.6, loading Gemma-4, and the 16 calibration prompts a model runs the first time it is steered (cached afterwards).
- **Building the hub** from the calibration bundle: 0.36 s. Its persona coordinates match the published ones to within 2 × 10⁻⁶.

## Known issues

| Issue | Effect | Workaround |
| :--- | :--- | :--- |
| Greedy decoding with a hub soul can loop | At temperature 0 (the chat default), some souls make Gemma-4 repeat a token or a list. In local checks, 1 of 8 souls looped in one run, and persona U01 switched between fluent text and a `<|channel>thought` loop between runs | Not fixed. A non-zero `temperature` (API only) is untested |
| Trained souls can loop too | A loop check on the saved benchmark replies flagged 1 of 3 soul replies on Gemma-4 (both setups), 2 of 8 in llama.cpp and 0 of 3 on Qwen3.6. In the [roleplay benchmark](roleplay-benchmark.md), 58 of 192 replies from character souls on Qwen3.6 looped with a KL weight of 0.03, and 12 of 192 with 0.3. The app's old default (0.04) looped in 12 of 96 test replies on character souls, and 0.3 in 1 of 96. See [Fixing the loops](roleplay-benchmark.md#fixing-the-loops) | Mostly fixed: the benchmark and the app now train with a KL weight of 0.3 |
| Qwen3.6 can't be steered by the hub | A cold start while Qwen3.6 is loaded saves the soul but doesn't apply it | Switch to Gemma-4 with 0 align steps; the saved soul is used |
| Hub features need the calibration bundle | Without it, 0-step switches and cold start return an error that explains how to download it | See [Getting started](getting-started.md#calibration-data-for-the-hub) |
| One active imprint per data folder | No per-message switching between voices | One `IMPRINT_DATA_DIR` per voice |
| A retrieved fact can change the soul's style | In one local check on Qwen3.6, a fact added to the prompt turned the trained voice's reply into a checklist; the same question without the fact got the trained voice | Uncheck *Use facts from the ledger* to see the soul alone. Not measured beyond that one case |
| Llama-3.2-3B isn't in the model picker | It can be steered but isn't listed in the UI | Use `POST /api/port` with `mlx-community/Llama-3.2-3B-Instruct-4bit` |
| The trained adapter's transfer file is about 3.2 MB | The generator core is trained per user, so it travels with the adapter for switches with align steps above 0. The 1 KB soul is separate | None needed |

## Measured, with caveats

From [Platonic Soul results](platonic-soul-results.md) and [MoE benchmarks](moe-benchmarks.md):

- **Small test sets.** The voice benchmark uses 36 training examples, 8 unseen questions and 6 QA checks for one voice. The blind test uses 4 unseen personas, 4 prompts and 12 facts. Treat the numbers as evidence the mechanism works, not as precise rates.
- **Likelihood vs generated text.** Persona identification and the table above measure how likely the model finds real replies. On generated text, a per-persona format checklist scored 0.175 out of 1 on Gemma after a zero-training switch (8 greedy replies). The soul moves the model's probabilities more than it shows in what the model writes.
- **The MoE benchmark's style rubric is a checklist for one voice** (no filler, `Next step:`, bullets, length). It is not a human rating and does not transfer to other voices.
- **Image facts.** The blind test found 2 of 4 image facts. The visual weighting was tuned on the dev set and is sensitive to changes.
- **Static chain check.** `chain_consistency_cos = 1.0` checks a linear round trip between model families, not live generation through all three.

## Not yet measured

- Voice drift over long conversations (100+ turns).
- Original (not famous) characters and multi-character scenes. Famous book characters are in the [roleplay benchmark](roleplay-benchmark.md).
- Human ratings of whether replies sound like the person. On the roleplay benchmark, two frontier models rate a blind sample instead.
- Whether a strong soul changes the base model's safety refusals.
- Models beyond the three calibrated families, and non-Apple hardware.

## What's next

Open work is listed on the [Roadmap](roadmap.md).
