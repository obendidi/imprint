# Switch models

**Your soul can move to a different model family, so a model upgrade doesn't reset your assistant.** With 0 align steps, the 1 KB hub soul steers the new model with no training. With more steps, the trained adapter moves and only its thin alignment layer is retrained.

![The Soul & portability tab after a 0-step switch to Gemma-4 and a cold start, in preview mode](../assets/soul-tab.png)

## Two ways to switch

| | 0 align steps (hub) | Align steps above 0 |
| :--- | :--- | :--- |
| What moves | The 1 KB hub soul | The trained adapter's soul and generator core |
| Training on the new model | None | Only the thin alignment layer, on your stored example replies |
| Target models | Gemma-4, Llama-3.2 (the families with learned hub gates) | Any listed model |
| Needs | The calibration bundle ([Getting started](../getting-started.md#calibration-data-for-the-hub)) | Example replies in the corrections queue |
| Active imprint afterwards | Hub soul | Trained adapter, if the retrained version passes the eval gate |

## In the app

1. Open *Soul & portability*.
2. Pick the target model, for example `Gemma-4-26B-A4B`.
3. Leave **Align steps** at 0 for a hub switch, or set it above 0 to retrain the alignment layer. The MoE benchmark used 108 steps; fewer run faster, but their quality was not measured.
4. Click *Switch model*.

What happens during a hub switch:

1. Imprint checks that the target can be steered and the calibration bundle is present, before unloading anything.
2. If there is no saved soul yet, it reads one from your example replies on the current model.
3. The current model is unloaded and the target is loaded, so only one model is in memory at a time.
4. The first time a model is steered, Imprint runs 16 neutral questions through it to learn which directions to leave alone, and caches the result.
5. The soul is applied. Turning the imprint off in chat gives the untouched model back exactly.

Through the API:

```bash
# hub switch, no training
curl -X POST http://127.0.0.1:8765/api/port \
  -H 'Content-Type: application/json' \
  -d '{"target_model_id": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit", "steps": 0}'

# retrain the alignment layer instead
curl -X POST http://127.0.0.1:8765/api/port \
  -H 'Content-Type: application/json' \
  -d '{"target_model_id": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit", "steps": 32}'
```

A hub switch to a model the hub can't steer returns HTTP 409 with the reason, and nothing is unloaded.

## Results

- **Hub switch, in the app:** souls read on Qwen3.6 made 4 held-out personas' real replies more likely on Gemma-4 by +0.80 to +2.09 nats per token, with 0 training steps. See [Limits and status](../status.md#measured-in-the-app).
- **Hub switch, research blind test:** on 4 unseen personas, the right persona was identified 78% of the time (chance 25%), and general QA on Gemma-4 stayed at 48/48 with each soul applied. See [Platonic Soul results](../platonic-soul-results.md).
- **Alignment retraining:** moving a soul trained on 36 examples from `Qwen3.6-35B-A3B` to `Gemma-4-26B-A4B` raised Gemma's style score from 0.56 to 0.91, with general QA at 6/6. See [MoE benchmarks](../moe-benchmarks.md).

The hub moves the model's probabilities more than it shows in generated text, and greedy decoding can loop for some souls. See [Known issues](../status.md#known-issues).

## Supported models

| Model | Size on disk (4-bit) | Hub | In the picker |
| :--- | :---: | :--- | :---: |
| `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | Souls can be read on it, not steered | yes (default) |
| `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | 15.6 GB | Read and steered | yes (default target) |
| `mlx-community/Llama-3.2-3B-Instruct-4bit` | 1.7 GB | Read and steered | no, use the API |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | 17.2 GB | Not calibrated; alignment retraining only (not benchmarked) | yes |
| `mlx-community/Qwen3-1.7B-4bit` | 1.0 GB | Not calibrated; alignment retraining only (not benchmarked) | yes |

Set the model loaded at start with `IMPRINT_MODEL` and the default switch target with `IMPRINT_PORT_TARGET_MODEL` (see [API and settings](../reference/api.md)).
