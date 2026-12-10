# Roadmap

**Open items are prioritized engineering and research work, not scheduled commitments.**

## Shipped in v1

- Immutable `.soul` cartridge format (`imprint-cartridge/v1`) with strict schema validation, zero raw training text, and embedded 8-question `card.md` specimen sheets.
- OpenAI-compatible multi-soul `/v1` server (`/v1/models`, streaming SSE `/v1/chat/completions`, async `/v1/compile` with cancellation) with `5.0 µs` hot-swap and exact rank-concat blending.
- Voice-first CLI (`imprint init`, `new`, `chat`, `sleep`, `card`, `serve`, `souls`, `export`, `ui`) with secret scrubbing, RAM-tier checks, and offline pure-Python commands.
- 16 GB Apple Silicon tier verified on `Llama-3.2-3B-Instruct-4bit` (`8.8 GiB` peak, `81.1 s` compile, `1.000` style).
- Gemma-4 `<turn|>` end-of-turn fix and `<|channel>` / `<|think|>` control-token masking (`0/8` loops and `0/8` leaks).
- Direct `.soul` -> PEFT LoRA export preserving trained `alpha` across MoE and dense models.
- Imprint Studio UI with `.soul` library, specimen card viewer, live SSE streaming, and weight-space blend mixer.

## Open

1. **Norm-aware weight blending:** normalize or expose per-cartridge effective update norms so blending two souls with different training KL shifts works predictably near equal weights.
2. **Close the remaining no-name roleplay gap:** adapt earlier layers across all 40 blocks, run matched L24 anchor vs no-anchor ablations, and test famous characters and Gemma-4 on the deep recipe.
3. **PyTorch / CUDA compilation backend:** add non-MLX training support so Linux and NVIDIA GPU users can compile `.soul` cartridges natively instead of only running exported PEFT adapters.
4. **Live vLLM GPU benchmark:** run `scripts/eval_lora_vllm.py` on a real NVIDIA GPU to verify parity alongside `llama.cpp`.
5. **Multimodal fact ledger in Studio:** bring image facts and SigLIP2 embedding search from `scripts/eval_platonic.py` into the app and Studio UI.
6. **Long-session and human evaluations:** measure 100+ turn voice retention, safety-refusal stability, and blind human preference ratings.
7. **Experimental hub reliability:** stabilize temperature-0 generation for hub vectors and record the calibration bundle version inside `imprint-hub-soul/v1`.
8. **New base model families:** benchmark `Qwen4-35B-A3B` and `Inkling-2-Mini` once `mlx-lm` supports them.
