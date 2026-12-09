# Supported models

**Imprint runs 4-bit MLX models on Apple Silicon. Two are benchmarked, three are calibrated for the hub, and the hub can steer two of them.** Set the model loaded at start with `IMPRINT_MODEL` and the one preselected for switches with `IMPRINT_PORT_TARGET_MODEL` (see [Configuration](configuration.md)).

| Model | Download | Peak memory | Trained soul | Hub |
| :--- | ---: | ---: | :--- | :--- |
| `mlx-community/Qwen3.6-35B-A3B-4bit` (default on 48 GB+) | 20.4 GB | 29.2 GB (L8) | Benchmarked: L8 SDFT (0.94), L24-attn distill (1.00 under 11k harness, 0/10 extraction leaks) | Souls are read on it, not steered |
| `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` (32 GB tier) | 15.6 GB | 21.8 GB | Benchmarked: trained directly (0.84) and moved from Qwen3.6 (0.91); `<turn|>` EOT + `<|channel>` mask verified (`0/8` loops) | Read and steered |
| `mlx-community/Llama-3.2-3B-Instruct-4bit` (16 GB tier) | 1.7 GB | 8.8 GiB | Benchmarked under 10.5 GiB cap: L16-attn distill in 81 s (`0.53 -> 1.00` style, 4/6 QA, `0/8` loops) | Read and steered |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | 17.2 GB | not measured | Not benchmarked | Not calibrated |
| `mlx-community/Qwen3-1.7B-4bit` | 1.0 GB | not measured | Not benchmarked | Not calibrated |

Peak memory was measured on an M4 Pro (48 GB) during the MoE benchmark. Only one model is loaded at a time.

## What the columns mean

- **Trained soul:** sleep consolidation trains an adapter on this model, or moves one to it by retraining the alignment layer (align steps above 0).
- **Hub, read:** a soul can be read from example replies on this model.
- **Hub, steered:** a soul applies to this model with 0 training steps, after a switch or a cold start. This needs a learned gate in the calibration bundle. Qwen3.6 has none, and steering it made held-out replies less likely in local tests, so it is read-only.

## Where the adapter goes

On Mixture-of-Experts models, the trained adapter changes only the shared expert in the last 8 layers. That expert runs for every word, while the routed experts that hold most of the knowledge stay frozen. The adapter is 0.94 MiB on Qwen3.6 and 1.80 MiB on Gemma-4. Models without a shared expert, Qwen3-30B-A3B-2507 and the dense Qwen3-1.7B, get it on their attention layers instead.

## Other models

Other MLX models are untested. Adding a family to the hub needs a calibration run over the 88 personas; that process isn't documented yet.
