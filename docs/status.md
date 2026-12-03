# Limits and status

**Imprint is a research prototype that runs end to end on one machine.** The app trains and serves a soul with real models. The zero-training model switch, the 4-message cold start and the multimodal ledger are measured in the research pipeline but not yet wired into the app.

## What works in the app today

- Training a soul from the wizard, imported text and chat corrections, with automatic rollback.
- Chat with base and soul replies side by side, with ledger facts in the prompt.
- Adding and deleting text facts, with keyword search.
- Moving the soul to `Gemma-4-26B-A4B` by retraining the alignment layer (set *Align steps* above 0).
- Preview mode without models.

## Known issues in the app

| Issue | Effect | Workaround |
| :--- | :--- | :--- |
| *Align steps* defaults to 0 ("0 = hub") but the app has no hub | A switch at 0 steps loads the soul with an all-zero alignment layer, so the target model answers with no soul | Set *Align steps* above 0 |
| `POST /api/cold-start` computes a style fingerprint only | Its 256 numbers are not the trained cold-start predictor's output and are not applied to any model | Use the research pipeline for real cold starts |
| The system prompt is fixed to `You are a personal assistant.` | Characters and other personas have to pull against that framing | None yet |
| One soul at a time | No per-message switching between voices | One `IMPRINT_DATA_DIR` per voice |
| The exported soul file is about 3.2 MB, not 1 KB | In the app, the first consolidation trains the generator core along with the soul, so the core is per-user and has to travel with it. The 1 KB figure holds when the core is shared, as in the research pipeline | None needed for single-user use |

## Measured, with caveats

From [Platonic Soul results](platonic-soul-results.md) and [MoE benchmarks](moe-benchmarks.md):

- **Small test sets.** The voice benchmark uses 36 training examples, 8 unseen questions and 6 QA checks for one voice. The blind test uses 4 unseen personas, 4 prompts and 12 facts. Treat the numbers as evidence the mechanism works, not as precise rates.
- **Likelihood vs generated text.** The 78% persona identification measures which persona's real replies the steered model finds most likely. On generated text, a per-persona format checklist scored 0.175 out of 1 on Gemma after a zero-training switch (8 greedy replies). The soul moves the model's probabilities more than it shows in what the model writes.
- **The MoE benchmark's style rubric is a checklist for one voice** (no filler, `Next step:`, bullets, length). It is not a human rating and does not transfer to other voices.
- **Greedy decoding loops.** On Gemma-4 at temperature 0 with no repetition penalty, 2 of 8 training personas can get stuck repeating a control token.
- **Image facts.** The blind test found 2 of 4 image facts. The visual weighting was tuned on the dev set and is sensitive to changes.
- **Static chain check.** `chain_consistency_cos = 1.0` checks a linear round trip between model families, not live generation through all three.

## Not yet measured

- Voice drift over long conversations (100+ turns).
- Fictional characters, dialects and multi-character scenes.
- Human ratings of whether replies sound like the person.
- Whether a strong soul changes the base model's safety refusals.
- Models beyond the three calibrated families, and non-Apple hardware.

## Next steps

These are open, not scheduled:

1. Wire the Platonic hub into the app's model switch, so 0 steps means a real zero-training move.
2. Replace the cold-start fingerprint endpoint with the trained predictor and apply its soul.
3. Make the system line configurable, and allow switching souls per message.
4. Bring the multimodal ledger (image facts, embedding search) into the app.
5. Add human-rated and long-session evaluations.
