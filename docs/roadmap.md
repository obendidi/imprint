# Roadmap

**These are open, not scheduled.** The first list comes from the known issues and untested areas in [Limits and status](status.md). The second lists gaps found while writing these docs.

## Open

1. Make a soul match example lines in the prompt with no name. In the [roleplay benchmark](roleplay-benchmark.md), more distillation messages and steps plateaued on the 8-layer shared-expert adapter (held-out KL 0.575 nats/token, 6% vs 8 lines). Extending native PorTAL to the last 24 layers with `self_attn` and `linear_attn` projections, router bias, and 16 neutral QA anchors cut held-out KL to 0.332, lifted `soul vs 8 lines` from 2% to 26% (33% against the non-reciting teacher prompt), flipped `soul vs name` to 79%, beat `name + 8 lines` with `soul + name` (52%), and kept 0 loops and 40/48 general QA. Still open: closing the remaining no-name gap (adapting earlier layers across all 40 blocks, and testing on famous characters and Gemma-4).
2. Train app souls with context distillation. Precomputing top-256 teacher distributions, batched greedy generation, and frozen-prefix caching are now in `run_context_distillation` (cutting 8-layer 288-step distillation from ~13.4 to ~9 minutes per soul on an M4 Pro), but the 24-layer attention setup takes ~23 minutes per soul against 1.5 for the app's current standard recipe. Switching the app needs an async consolidation job with progress reporting, bundle-shape migration for larger adapters, a few-shot teacher prompt builder for 1 to 8 corrections, and a rollback gate on held-out NLL/KL.
3. Make hub-steered generation reliable at temperature 0, or default hub chats to sampling.
4. Switch souls per message, so one conversation can hold several voices or characters.
5. Bring the multimodal fact ledger (image facts, embedding search) from the research pipeline into the app.
6. Add long-session (100+ turns) and human-rated evaluations. The roleplay benchmark checks its judge with two frontier models on a blind sample; no person has rated replies yet.
7. Run souls outside MLX. Done for trained souls in llama.cpp ([guide](guides/llama-cpp.md)). Still open: a vLLM run on a GPU, and hub souls through a PyTorch runtime or llama.cpp control vectors.
8. Support Qwen4-35B-A3B once an `mlx-lm` release can load it. Its layout matches Qwen3.6 (40 layers, a 512-wide shared expert), so souls attach without code changes; then benchmark it and feature it with Gemma-4.
9. Research souls for Inkling-2-Mini. It has no shared expert and loops its 24 layers, so the adapter needs a different target, and its MLX support is still an open `mlx-lm` pull request.

## Proposed

10. Add an OpenAI-compatible chat endpoint to Imprint itself. For trained souls, llama.cpp's server already offers one.
11. List Llama-3.2-3B in the model picker; today it is reachable only through the API.
12. Record the calibration bundle version in the soul file, and add a soul import.
