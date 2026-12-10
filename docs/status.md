# Limits and status

**Imprint is a local research prototype with a working v1 `.soul` cartridge pipeline, OpenAI-compatible `/v1` server, voice-first CLI, and Studio UI.** Everything runs locally on Apple Silicon MLX (16 GB+ Macs), while offline `.soul` management and PEFT export run pure-Python on any OS.

## What works today

- **Immutable `.soul` cartridges (`imprint-cartridge/v1`):** compile from `.txt`, `.md`, or `.jsonl` replies (`fast` L8 MLP or `deep` L24 attention + QA anchors), scrub common secrets before training, embed an 8-question `card.md` specimen sheet, and store zero raw training text.
- **OpenAI-compatible `/v1` server (`imprint serve`):** streaming SSE and non-streaming `/v1/chat/completions`, `/v1/models`, async `/v1/compile` jobs with cancellation, `~5 µs` cached hot-swap, and weight-space blending (`founder@0.8+french:0.5`, up to 4 souls, combined rank `<= 128`).
- **Imprint Studio (`imprint ui`):** dual-theme web workbench for live A/B comparison, `.soul` streaming and blending, cartridge library & specimen card inspection, async compile job tracking, sleep consolidation, and searchable Fact Ledger management.
- **Hardware-tiered RAM safety (`imprint init`):** automatic model selection and pre-load memory checks for 16 GB (`Llama-3.2-3B`), 32 GB (`Gemma-4-26B`), and 48 GB+ (`Qwen3.6-35B`) Macs, plus process-safe Metal GPU locking (`.imprint-metal.lock`).
- **Offline PEFT LoRA export (`imprint export`):** exports `.soul` cartridges to standard PEFT weights (preserving exact trained `alpha`) for `llama.cpp` (`vLLM` untested) without loading MLX.
- **Deletable Fact Ledger:** local SQLite BM25 retrieval kept outside model weights; deleting a row removes it immediately.
- **Preview mode (`IMPRINT_ENGINE=mock`):** runs Studio and `/v1` endpoints with zero downloads, automatically isolated in `<data_dir>/preview` when real MLX data is present.
- **Experimental Lab:** 0-step Platonic Hub steering (Gemma-4 and Llama-3.2), 4-message User-JEPA cold start, and alignment-retrained cross-family switching.

## Known issues and limits { #known-issues }

| Issue | Effect | Workaround / status |
| :--- | :--- | :--- |
| **Symmetric blends don't normalize strength** | Blending a large-update soul (`founder.soul`) with a smaller-update soul (`french.soul`) at equal weights lets the stronger delta dominate (`0/8` French at `0.7/0.7`) | Use asymmetric weights (for example `founder@0.3+french:1.2`) |
| **No-name roleplay gap vs 8-line prompts** | When no character name is in the prompt, 8 example lines still beat an L24 compiled soul (74% vs 26%), though prompt replies recite lines in 16/96 cases vs 0/96 for souls | Use a 1-line name prompt (`soul + name` ties `name + 8 lines` at 52%), or keep a prompt when 8 lines fit and extraction isn't a risk |
| **Rules belong in text, not weights** | Compiling imperative rules ("never force-push") into a `.soul` drops exact constraints | Keep facts and hard rules in the system prompt or Fact Ledger; `imprint new` warns on rule-like inputs |
| **Experimental hub loops at temperature 0** | Some 0-step hub vectors still loop on Gemma-4 under greedy decoding | Use trained `.soul` cartridges (verified `0/8` loops and `0/8` `<|channel>` leaks on Gemma-4) or pass non-zero `temperature` |
| **Qwen3.6 is read-only in the experimental hub** | The calibration bundle has no learned steering gate for Qwen3.6 | Use trained `.soul` cartridges on Qwen3.6, or steer Gemma-4 / Llama-3.2 in Lab |
| **A retrieved fact can shift voice style** | In one local check on Qwen3.6, adding a retrieved ledger fact turned a trained reply into a checklist | Toggle **Facts** off in Studio to inspect the soul alone |
| **Single-client lock during streaming** | `ModelService` serves one active generation at a time on the Metal GPU; concurrent requests queue (returning HTTP 429 when full) | Built for local single-user / small-team serving on one Mac |
| **Training requires Apple Silicon MLX** | Linux, Windows, and NVIDIA GPUs cannot compile `.soul` cartridges yet | Run `imprint export` offline and convert to GGUF for `llama.cpp` (`vLLM` untested) |

## Not yet measured

- Voice drift over 100+ turn conversations.
- Multi-character group scenes with rapid per-turn switching.
- Human-rated blind evaluations (current benchmarks rely on automated rubrics and cross-family / frontier LLM judges).
- Whether strong compiled voices shift base model safety refusals.
- Live `vLLM` GPU parity benchmarks (`scripts/eval_lora_vllm.py` is built but unrun on an NVIDIA GPU).

Open work is tracked in the [Roadmap](roadmap.md).
