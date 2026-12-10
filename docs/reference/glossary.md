# Glossary

**Terms used in Imprint Studio, the CLI, and these docs.** The first section covers everyday concepts; the second covers internals and experimental research terms.

## Using Imprint

`.soul` cartridge
: An immutable `imprint-cartridge/v1` ZIP archive containing trained PorTAL weights (`adapter.safetensors`), strict manifest metadata (`manifest.json`), and an optional 8-question `card.md` specimen sheet. Contains zero raw training text.

Soul alias
: A local lowercase name (`[a-z][a-z0-9_-]{0,47}`, reserving `base`) pointing at a content-addressed `.soul` digest in SQLite.

Selector
: The voice string passed in `model` or `X-Imprint-Soul` on `/v1/chat/completions` and `imprint chat`: `base`, a single alias (`wenna`), a scaled soul (`wenna@0.7`), or a blend (`founder@0.8+french@0.5`).

Weight-space blend
: Combining 2 to 4 compatible `.soul` cartridges on one request by exact rank concatenation (`sum(rank) <= 128`), scaled by each soul's weight in `[-2.0, 2.0]`.

Specimen card (`card.md`)
: An optional 8-question base-vs-soul comparison embedded inside a `.soul` archive so anyone can inspect how a voice behaves before serving it.

Fast / Deep recipe
: Compile presets for `imprint new` and `POST /v1/compile`. `fast` adapts the last 8 MLP/shared-expert layers (rank 8); `deep` adapts the last 24 layers including attention projections, router bias, and 16 neutral QA anchors (rank 16, alpha 16).

Fact ledger
: A local SQLite table of short facts retrieved per turn via BM25 keyword search. Deleting a fact deletes the row; facts are never trained into weights.

Sleep consolidation
: A local SDFT training pass (`imprint sleep` or **Train** in Studio) that folds queued `/fix` corrections into the workbench adapter and rolls back automatically if the eval gate fails.

Preview mode
: Running with `IMPRINT_ENGINE=mock`. Every Studio screen and API route runs with canned replies and no model download, isolated from real workbench data.

## Under the hood & experimental lab

Eval gate
: The post-training check during consolidation: preferred replies must not lose likelihood and KL drift must remain below the ceiling, or the prior adapter is restored.

KL divergence
: How far the adapted model's token probabilities moved from the untouched base model. `0.0` means bit-identical output.

LoRA / PEFT
: Low-rank weight matrices (`A` and `B`) added to frozen base layers. Imprint exports `.soul` cartridges offline to standard PEFT files for `llama.cpp` and `vLLM`.

Metal lock (`.imprint-metal.lock`)
: A non-blocking per-data-dir file lock preventing two Imprint processes from loading MLX weights onto the GPU simultaneously.

MoE (Mixture of Experts)
: A model where each token activates a subset of routed experts plus (on Qwen3.6 and Gemma-4) a shared expert/MLP that runs on every token.

PorTAL
: The shared-core plus per-model-alignment adapter generator (Ramp Labs) that generates layer-specific low-rank adapters from a 256-float `z_user` vector.

SDFT (self-distillation fine-tuning)
: Training where a teacher pass sees the example or style note in its prompt while the student learns to match the teacher's token distribution without that prompt.

Hub soul (experimental)
: A 1,024-byte (`imprint-hub-soul/v1`) coordinate vector in the calibrated Platonic Hub space used by 0-step cross-family steering and 4-message User-JEPA cold start under **Lab**.
