# Imprint

> A local-first personal AI assistant whose voice, formatting, and judgment live inside the model's weights—not in bloated `.md` system prompts.

Imprint runs open-weights Mixture-of-Experts (MoE) models locally on Apple Silicon via MLX (`Qwen3.6-35B-A3B` and `Gemma-4-26B-A4B`) and separates personalization into three layers backed by 2024–2026 research:

1. **Weight Imprint ("Soul"):** A **1 KB** user vector (`z_user`, 256 floats) decoded by a PorTAL hypernetwork into a **0.94 MiB** rank-8 LoRA on the MoE's shared expert (last 8 layers), leaving all 128–256 routed knowledge experts frozen.
2. **Fact Ledger:** Exact facts, people, dates, and constraints stay in local SQLite with BM25 retrieval so they can be cited and deleted in one click—never corrupted by weight editing.
3. **Sleep-Time Consolidation (SDFT):** Edit any reply to how you would write it, then run local self-distillation with a KL drift guard and eval gate to bake the habit directly into `z_user`.

## Quickstart

```bash
cp .env.example .env
uv sync --extra dev
uv run imprint
```

Open `http://127.0.0.1:8765`. To preview the UI immediately without downloading 20 GB model weights:

```bash
IMPRINT_ENGINE=mock uv run imprint
```

## Commands

- **Dev server:** `uv run imprint`
- **Tests:** `uv run pytest`
- **Lint:** `uv run ruff check .`
- **MoE Benchmark:** `uv run python scripts/bench_moe.py`

See [docs/research-synthesis.md](./docs/research-synthesis.md) and [docs/moe-benchmarks.md](./docs/moe-benchmarks.md) for the full literature review and measured Apple M4 Pro results.
