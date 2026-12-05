# Roadmap

**These are open, not scheduled.** The first list comes from the known issues and untested areas in [Limits and status](status.md). The second lists gaps found while writing these docs.

## Open

1. Make a soul do what example lines in the prompt do. In the [roleplay benchmark](roleplay-benchmark.md), a prompt holding 8 of a character's lines beat the soul with no name in 92 to 96 of 96 comparisons, for famous and original characters alike. Context distillation, which trains the soul to answer the way the model does with lines in its prompt, beat the standard soul in 89 of 96 head-to-head comparisons on original characters and never looped, but its loss stayed at 0.5 to 0.8 nats per token. Next: more distillation messages and steps, then a larger adapter (higher rank, more layers or attention projections), measured on the original characters.
2. Train app souls with context distillation. The app's consolidation still uses the standard recipe; distillation takes 12 to 14 minutes per soul on an M4 Pro, against 1.5.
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
