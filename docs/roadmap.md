# Roadmap

**These are open, not scheduled.** The first list comes from the known issues and untested areas in [Limits and status](status.md). The second lists gaps found while writing these docs.

## Open

1. Make a soul do what example lines in the prompt do. In the [roleplay benchmark](roleplay-benchmark.md), a prompt holding 8 of a character's real lines beat the soul with no name in 95 of 96 comparisons. Context distillation, which trains the soul to answer the way the model does with lines in its prompt, raised soul vs assistant from 70–81% to 95% on 4 development characters with no loops, but only reached 8% against the 8-line prompt. Next: train longer, then test on original characters the model can't recognize from their lines. Then decide the app's KL weight: 0.3 stopped the loops in the app's settings (12 of 96 replies to 1) but weakened the voice with no name (72% to 63% against the assistant).
2. Make hub-steered generation reliable at temperature 0, or default hub chats to sampling.
3. Switch souls per message, so one conversation can hold several voices or characters.
4. Bring the multimodal fact ledger (image facts, embedding search) from the research pipeline into the app.
5. Add long-session (100+ turns) and human-rated evaluations. The roleplay benchmark checks its judge with two frontier models on a blind sample; no person has rated replies yet.
6. Run souls outside MLX. Done for trained souls in llama.cpp ([guide](guides/llama-cpp.md)). Still open: a vLLM run on a GPU, and hub souls through a PyTorch runtime or llama.cpp control vectors.
7. Support Qwen4-35B-A3B once an `mlx-lm` release can load it. Its layout matches Qwen3.6 (40 layers, a 512-wide shared expert), so souls attach without code changes; then benchmark it and feature it with Gemma-4.
8. Research souls for Inkling-2-Mini. It has no shared expert and loops its 24 layers, so the adapter needs a different target, and its MLX support is still an open `mlx-lm` pull request.

## Proposed

9. Add an OpenAI-compatible chat endpoint to Imprint itself. For trained souls, llama.cpp's server already offers one.
10. List Llama-3.2-3B in the model picker; today it is reachable only through the API.
11. Record the calibration bundle version in the soul file, and add a soul import.
