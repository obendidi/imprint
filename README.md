# Imprint

> A local-first personal AI assistant whose voice, formatting, and judgment live inside the model's weights—not in bloated `.md` system prompts.

Imprint runs open-weights Mixture-of-Experts (MoE) models locally on Apple Silicon via MLX (`Qwen3.6-35B-A3B` and `Gemma-4-26B-A4B`) and separates personalization into three layers backed by 2024–2026 research ([docs/research-synthesis.md](./docs/research-synthesis.md)):

1. **Weight Imprint ("Soul"):** A **1 KB** user vector (`z_user`, 256 floats) decoded by a PorTAL hypernetwork into a **0.94 MiB** rank-8 LoRA on the MoE's shared expert (last 8 layers), leaving all 128–256 routed knowledge experts frozen.
2. **Fact Ledger:** Exact facts, people, dates, and constraints stay in local SQLite with BM25 retrieval so they can be cited and deleted in one click—never corrupted by weight-space fact editing.
3. **Sleep-Time Consolidation (SDFT):** Edit any reply to how you would write it, then run local self-distillation with a KL drift guard and eval gate to bake the habit into `z_user` (auto-rolls back on regression).

## Verified Apple M4 Pro (48 GB, MLX 4-bit, $0) Benchmarks

Trained on **8 voice corrections** with a **5-word system prompt** (`"You are a personal assistant."`), then ported **bitwise-frozen** (`z_user` max diff = `0.0`) from Qwen3.6 (35B MoE) onto Gemma-4 (26B MoE). Full numbers and sample outputs in [docs/moe-benchmarks.md](./docs/moe-benchmarks.md) and [docs/moe_benchmarks.json](./docs/moe_benchmarks.json).

| Model | Role | Arm | Held-Out NLL ↓ | Style Rubric ↑ | Generic QA ↑ | Prompt Tokens ↓ | Decode tok/s | Peak RAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B-4bit` | primary source | Base (5-word prompt) | 2.777 | 0.56 | 0.83 | 40 | 72.9 | 24.4 GB |
| `Qwen3.6-35B-A3B-4bit` | primary source | `.md` prompt control | 2.414 | 0.94 | 1.00 | 147 | 61.9 | 24.4 GB |
| `Qwen3.6-35B-A3B-4bit` | primary source | **Shared-Expert PorTAL (1 KB `z_user`)** | **2.328** | **0.69** | 0.83 | **40** | 38.7 | 24.4 GB |
| `gemma-4-26B-A4B-it` | cross-family port | Base (5-word prompt) | 4.859 | 0.56 | 1.00 | 41 | 44.1 | 17.1 GB |
| `gemma-4-26B-A4B-it` | cross-family port | `.md` prompt control | 4.289 | 1.00 | 1.00 | 147 | 57.6 | 17.1 GB |
| `gemma-4-26B-A4B-it` | cross-family port | **Ported 1 KB `z_user` (frozen)** | **3.207** | 0.50 | **1.00** | **41** | 50.7 | 17.1 GB |

**Verified safety properties:**
- Adapter-OFF NLL drift after training: **`0.0`** on both Qwen3.6-35B and Gemma-4-26B (bit-exact base restoration).
- Frozen `z_user` max diff on cross-family port (`Qwen3.6-35B` → `Gemma-4-26B`): **`0.0`**.
- Example unseen prompt (`"Should we hire two generalists or wait 4 months for a niche specialist?"`) with the exact same 5-word prompt:
  - **Base Qwen3.6-35B:** *"This is a classic business dilemma: Speed vs. Depth. There is no one-size-fits-all answer..."*
  - **Imprinted Qwen3.6-35B (1 KB `z_user`):** *"Hire the two generalists. Wait 4 months for a niche specialist only if: ..."*
  - **Cross-family ported Gemma-4-26B (same frozen 1 KB `z_user`):** *"Hire the two generalists now. Wait 4 months for a specialist only if..."*

## Quickstart & Live Demo

```bash
cp .env.example .env
uv sync --extra dev
uv run python scripts/seed_demo.py   # seeds sample Fact Ledger + 6 voice corrections
uv run imprint                        # opens live MLX workbench on http://127.0.0.1:8765
```

To demo the UI instantly without downloading the 20 GB MoE weights:

```bash
IMPRINT_ENGINE=mock uv run imprint
```

### 3-Minute Demo Flow

1. **Chat & A/B compare:** Click *Try demo prompt* → *Send*. Left card runs the untouched base MoE model (`PorTAL OFF`); right card runs your 1 KB `z_user` imprint (`PorTAL ON`) with the exact same 5-word prompt + BM25 ledger chips.
2. **Edit & teach weights:** Click *Edit & teach weights* on any reply, rewrite it in your own voice, and queue it.
3. **Sleep consolidation:** Open *Sleep consolidation* → click *Consolidate into weights* to run local SDFT with KL guard and eval gate.
4. **Fact ledger:** Add or delete an exact fact in one click—proving mutable facts live outside weights.
5. **Soul & portability:** Open *Soul & portability* to export your portable 1 KB soul bundle or port it across model families (`Qwen3.6-35B-A3B` ↔ `Gemma-4-26B-A4B`).

## Commands

- **Dev server:** `uv run imprint`
- **Tests:** `uv run pytest`
- **Lint:** `uv run ruff check .`
- **MoE benchmark:** `uv run python scripts/bench_moe.py`
