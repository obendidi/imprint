# Roadmap

**These are open, not scheduled.** The first list comes from the known issues and untested areas in [Limits and status](status.md). The second lists gaps found while writing these docs.

## Open

1. Make hub-steered generation reliable at temperature 0, or default hub chats to sampling.
2. Switch souls per message, so one conversation can hold several voices or characters.
3. Bring the multimodal fact ledger (image facts, embedding search) from the research pipeline into the app.
4. Add human-rated and long-session (100+ turns) evaluations.
5. Run souls outside MLX: export a trained soul as a standard LoRA adapter for Ollama, vLLM and llama.cpp, and apply hub souls through a PyTorch runtime or llama.cpp control vectors.

## Proposed

6. In the wizard, ask for at least 4 messages and say when Founder Voice examples are added.
7. Use the docs' words in the app: "soul" instead of `z_user`, and no "Profile-to-PEFT" labels.
8. Add an OpenAI-compatible chat endpoint, so front-ends such as Open WebUI or SillyTavern can use a soul.
9. List Llama-3.2-3B in the model picker; today it is reachable only through the API.
10. Record the calibration bundle version in the soul file, and add a soul import.
