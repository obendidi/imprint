# Switch models

**Your soul can move to a different model family, so a model upgrade doesn't reset your assistant.** In the app, the move keeps the soul frozen and retrains a thin alignment layer on your stored examples. In the research pipeline, it needs no training at all.

## In the app

1. Open *Soul & portability*.
2. Pick the target model, for example `Gemma-4-26B-A4B`.
3. Set **Align steps** to a value above 0. The benchmark used 108. Fewer steps run faster, but their quality was not measured.
4. Click *Port frozen z_user*.

!!! warning "Align steps = 0 gives the plain base model"
    The field defaults to 0 and is labeled "0 = hub", but the app does not use the hub yet. At 0 steps the new model's alignment layer starts at zero, so the soul has no effect and the target answers like the untouched model. Set it above 0 until the hub is wired into the app.

What happens during a move:

1. The current soul and generator core are saved to `data/imprints/soul_portable.npz`.
2. The current model is unloaded, so only one model is in memory at a time.
3. The target model is loaded, and the soul and core are loaded into it unchanged (the benchmark measured a maximum difference of 0.0 in the soul).
4. Only the alignment layer is trained, on your stored example replies, with the same eval gate and rollback as a normal consolidation.

Measured result: moving a soul trained on 36 examples from `Qwen3.6-35B-A3B` to `Gemma-4-26B-A4B` raised Gemma's style score from 0.56 to 0.91 with general QA at 6/6. See [MoE benchmarks](../moe-benchmarks.md).

Through the API:

```bash
curl -X POST http://127.0.0.1:8765/api/port \
  -H 'Content-Type: application/json' \
  -d '{"target_model_id": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit", "steps": 32}'
```

## In the research pipeline (zero training)

The Platonic hub calibrates each model family once on 88 synthetic personas. After that, a soul taken from one calibrated model steers any other calibrated model with 0 training steps on your data.

| Measured on 4 unseen personas | Result |
| :--- | :--- |
| Right persona identified after the move (Gemma-4, Llama-3.2) | 78% (chance 25%) |
| Persona's real replies become more likely than with no soul | yes, by 0.58 nats on average (log-likelihood units, higher is better) |
| General QA on Gemma-4 with each soul applied | 48/48 |

Calibrated families today: `Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B` and `Llama-3.2-3B`. Adding a family means running its calibration once.

The pipeline lives in `src/imprint/platonic.py` and runs end to end through `scripts/eval_platonic.py`; see [Run the benchmarks](benchmarks.md). It is a Python library and benchmark today, not an app feature.

## Supported models

| Model | Size on disk (4-bit) | Role |
| :--- | :---: | :--- |
| `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | Default model |
| `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | 15.6 GB | Default switch target |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | 17.2 GB | Listed alternative, no shared expert (not benchmarked) |
| `mlx-community/Qwen3-1.7B-4bit` | 1.0 GB | Listed light option (not benchmarked) |

Set the default model with `IMPRINT_MODEL` and the default switch target with `IMPRINT_PORT_TARGET_MODEL` (see [API and settings](../reference/api.md)).
