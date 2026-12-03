# Imprint

> A local-first personal AI assistant whose voice, formatting, and judgment live inside the model's weights—not in bloated `.md` system prompts.

**Documentation:** <https://obendidi.github.io/imprint/> covers the vision, use cases (including roleplay), setup and current limits. Sources are in [`docs/`](./docs).

Imprint runs open-weights Mixture-of-Experts (MoE) models locally on Apple Silicon via MLX (`Qwen3.6-35B-A3B` and `Gemma-4-26B-A4B`) and separates personalization into three layers backed by 2024–2026 research ([docs/research-synthesis.md](./docs/research-synthesis.md)):

1. **Weight Imprint ("Soul"):** A **1 KB** user vector (`z_user`, 256 floats) decoded by a PorTAL hypernetwork into a **0.94 MiB** rank-8 LoRA on the MoE's shared expert (last 8 layers), leaving all 128–256 routed knowledge experts frozen.
2. **Fact Ledger:** Exact facts, people, dates, and constraints stay in local SQLite with BM25 retrieval so they can be cited and deleted in one click—never corrupted by weight-space fact editing.
3. **Sleep-Time Consolidation (SDFT):** Edit any reply to how you would write it, then run local self-distillation with a KL drift guard and eval gate to bake the habit into `z_user` (auto-rolls back on regression).

## Verified Apple M4 Pro (48 GB, MLX 4-bit, $0) Benchmarks

Trained on **36 voice examples** and evaluated on **8 unseen held-out scenarios** + 6 generic QA checks using a **5-word system prompt** (`"You are a personal assistant."`), then ported **bitwise-frozen** (`z_user` max diff = `0.0`) from `Qwen3.6-35B-A3B` onto `Gemma-4-26B-A4B`. Full report in [docs/moe-benchmarks.md](./docs/moe-benchmarks.md) and [docs/moe_benchmarks.json](./docs/moe_benchmarks.json).

| Model (4-bit MLX) | Role | Arm | Held-Out NLL ↓ | Style Rubric ↑ | Generic QA ↑ | Prompt Tokens ↓ | Decode tok/s | Peak RAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B` | Source | Base (5-word prompt) | 2.861 | 0.50 | 0.83 | 40 | 85.2 | 29.2 GB |
| `Qwen3.6-35B-A3B` | Source | `.md` prompt control | 2.475 | 1.00 | 1.00 | 155 | 67.0 | 29.2 GB |
| `Qwen3.6-35B-A3B` | Source | **PorTAL (1 KB `z_user`)** | **2.105** | **0.94** | **1.00** | **40** | **67.4** | 29.2 GB |
| `Qwen3.6-35B-A3B` | Source | **PorTAL + 4 KiB Router Bias** | **2.103** | **0.94** | **1.00** | **40** | **68.5** | 29.2 GB |
| `Gemma-4-26B-A4B` | Cross-family port | Base (5-word prompt) | 4.518 | 0.56 | 1.00 | 42 | 66.1 | 21.8 GB |
| `Gemma-4-26B-A4B` | Cross-family port | `.md` prompt control | 3.875 | 1.00 | 1.00 | 155 | 51.7 | 21.8 GB |
| `Gemma-4-26B-A4B` | Cross-family port | **Ported 1 KB `z_user` (frozen)** | **2.565** | **0.91** | **1.00** | **42** | **49.6** | 21.8 GB |

**Verified safety & speed properties:**
- **Zero drift when toggled off:** Adapter-OFF NLL drift after training is **`0.0`** on both Qwen3.6-35B and Gemma-4-26B.
- **Cross-family portability:** `z_user` max diff during the Qwen3.6-35B → Gemma-4-26B port is **`0.0`**, lifting Gemma-4 held-out style rubric from **0.56 → 0.91** and cutting NLL by **-1.953 nats** (`-1.310` better than the `.md` prompt control) with **100% generic QA retention**.
- **Faster than the `.md` prompt:** Pre-scaling cached PorTAL slots to `bfloat16` runs Qwen3.6-35B at **67.4 tok/s** with **74% fewer prompt tokens** (`40` vs `155`).

## Platonic Soul Protocol (0-Step Portability, `<40 ms` User-JEPA & Multimodal GCPA Ledger)

Beyond per-user SDFT consolidation, Imprint includes the **Platonic Soul Protocol** across three model families (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`, `Llama-3.2-3B`) plus offline `SigLIP2` ONNX (`$0` cloud spend). Full report, blind hold-out audit, and caveats in [docs/platonic-soul-results.md](./docs/platonic-soul-results.md) and [docs/platonic_benchmarks.json](./docs/platonic_benchmarks.json).

- **Locked Dev Suite (`scripts/eval_platonic.py`):** **`82.132 / 100`** (up from `27.027` control) with `guardrails_ok = true`:
  - **0-Step Unseen Cross-Family Port (`platonic.py`):** `0.8125` mean 4-way ID (`Llama-3.2 = 1.000`, `Gemma-4 = 0.625`), `+0.776` nats vs worst placebo (`+1.127` Gemma-4, `+0.426` Llama-3.2).
  - **`<40 ms` Good-View User-JEPA Cold Start (`user_jepa.py`):** `36.0 ms` CPU latency, `0.729` mean cold ID (`Gemma-4 = 0.750`, `Llama-3.2 = 0.813`, `Qwen3.6 = 0.625`), `+0.756` nats vs worst placebo, `0` gradient steps.
  - **Multimodal GCPA Fact Ledger (`gcpa_ledger.py`, `storage.py`):** `Recall@3 = 0.875` (`21/24`), `MRR = 0.632`, `0` post-deletion leaks via SQLite `ON DELETE CASCADE`.
  - **Null-Space QA Safety:** `1.00 (12/12)` Gemma-4 generic QA, `0.0029` QA KL, `0.0` bit-exact toggle-off drift.
- **Single-Shot Blind Hold-Out Confirmation** (4 fresh unseen personas `B01..B04`, 4 fresh prompts, 12 fresh facts/PNGs/queries, zero tuning): `0.781` port ID (`+0.578` nats below base), `0.750` cold ID (`+0.815` nats below base, `35.3 ms`), `10/12` ledger `Recall@3` (`0.736` MRR, `0` leaks), and `48/48 (1.00)` Gemma-4 QA across all 4 souls (`mean KL = 0.0047`, `0.0` drift).
- **Calibration Artifacts:** Optional 88-persona calibration artifacts live outside git in `~/.cache/imprint/platonic` (override via `IMPRINT_PLATONIC_DIR`, or set `IMPRINT_PLATONIC_DIR=""` for clean fallback mode). Download them from the `v0.2.0-platonic` release ([Getting started](https://obendidi.github.io/imprint/getting-started/#calibration-data-for-the-hub)). Use `--require-calibrated` on `scripts/eval_platonic.py` to fail loudly if the full 88-persona artifacts are missing.
- **In the app:** the same bundle powers 0-step model switches (the 1 KB hub soul steers Gemma-4 and Llama-3.2 with no training) and cold start from up to 4 messages. Qwen3.6 souls can be read but not steered: it has no learned hub gate, and steering it lowered persona likelihood for 8 of 8 local test souls.

**Concrete unseen output** (`"Should we rewrite our Python ingestion script in Rust right now?"`, exact same 5-word prompt):
- **Base Qwen3.6-35B (PorTAL OFF):** *"The short answer is: Probably not right now, unless you have a specific, measurable bottleneck. Rewriting a working Python script in Rust is a high-effort, high-risk decision..."*
- **Imprinted Qwen3.6-35B (1 KB `z_user`, rubric 1.00):**
  > No.
  > - Rust adds 2-3x development time and 10x maintenance complexity for a 10-20% throughput gain.
  > - Python's ecosystem handles 90% of ingestion edge cases in 1 hour vs. 3 weeks in Rust.
  > - Benchmark your current script first; if it's under 500MB/hr, optimize Python caching before rewriting.
  > Next step: Profile the script with cProfile and set a 10x throughput threshold before considering Rust.

## Quickstart & Live Demo

```bash
cp .env.example .env
uv sync --extra dev
uv run python scripts/seed_demo.py   # seeds sample Fact Ledger + starter corrections
uv run imprint                        # opens live MLX workbench on http://127.0.0.1:8765
```

To preview the UI immediately without downloading the 20 GB MoE weights:

```bash
IMPRINT_ENGINE=mock uv run imprint
```

To train your own private voice from local writing samples (stays in gitignored `data/imprint.db`):

```bash
uv run python scripts/import_messages.py ~/notes/my-replies.md
```

### 3-Minute Demo Flow

1. **Onboarding wizard:** Walk through the 3-step Profile-to-PEFT wizard (answer 3 questions or load the 36-pair Founder Voice preset → review synthesis → bake into 1 KB `z_user` with live SVG loss curve).
2. **Chat & A/B compare:** Click *Try demo prompt* → *Send*. Left card runs the untouched base MoE model (`PorTAL OFF`); right card runs your 1 KB `z_user` imprint (`PorTAL ON`) with the exact same 5-word prompt + BM25 ledger chips.
3. **Edit & teach weights:** Click *Edit & teach weights* on any reply to queue a correction for **Sleep consolidation** (local SDFT with KL guard and eval-gate rollback).
4. **Fact ledger:** Add or delete exact facts in one click—proving mutable facts live outside weights.
5. **Soul & portability:** Export your portable 1 KB soul bundle or port it across model families (`Qwen3.6-35B-A3B` ↔ `Gemma-4-26B-A4B`).

## Commands

- **Dev server:** `uv run imprint`
- **Tests:** `uv run pytest`
- **Lint:** `uv run ruff check .`
- **Docs preview:** `uv run --only-group docs mkdocs serve`
- **MoE benchmark:** `uv run python scripts/bench_moe.py`
- **Platonic Soul benchmark:** `uv run python scripts/eval_platonic.py` (pass `--require-calibrated` to enforce full 88-persona artifacts)
- **Import local samples:** `uv run python scripts/import_messages.py <files...>`
