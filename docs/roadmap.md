# Roadmap

**These are open, not scheduled.** The first list comes from the known issues and untested areas in [Limits and status](status.md). The second lists gaps found while writing these docs.

## Open

1. Make hub-steered generation reliable at temperature 0, or default hub chats to sampling.
2. Switch souls per message, so one conversation can hold several voices or characters.
3. Bring the multimodal fact ledger (image facts, embedding search) from the research pipeline into the app.
4. Add human-rated and long-session (100+ turns) evaluations.
5. Run souls outside MLX. Done for trained souls in llama.cpp ([guide](guides/llama-cpp.md)). Still open: a vLLM run on a GPU, and hub souls through a PyTorch runtime or llama.cpp control vectors.
6. Support Qwen4-35B-A3B once an `mlx-lm` release can load it. Its layout matches Qwen3.6 (40 layers, a 512-wide shared expert), so souls attach without code changes; then benchmark it and feature it with Gemma-4.
7. Research souls for Inkling-2-Mini. It has no shared expert and loops its 24 layers, so the adapter needs a different target, and its MLX support is still an open `mlx-lm` pull request.

## Proposed

8. In the wizard, ask for at least 4 messages and say when Founder Voice examples are added.
9. Use the docs' words in the app: "soul" instead of `z_user`, and no "Profile-to-PEFT" labels.
10. Add an OpenAI-compatible chat endpoint to Imprint itself. For trained souls, llama.cpp's server already offers one.
11. List Llama-3.2-3B in the model picker; today it is reachable only through the API.
12. Record the calibration bundle version in the soul file, and add a soul import.
