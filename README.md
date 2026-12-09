<h1 align="center">Imprint</h1>

<p align="center">
  <b>SOUL.md is a prompt. A <code>.soul</code> is weights.</b><br>
  Train a voice into a local open-weights model as a portable <code>.soul</code> cartridge — leaving the context window empty and un-leakable.
</p>

<p align="center">
  <a href="https://obendidi.github.io/imprint/">Docs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="https://obendidi.github.io/imprint/how-it-works/">How it works</a> ·
  <a href="https://obendidi.github.io/imprint/status/">Limits</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11-3.13" src="https://img.shields.io/badge/python-3.11--3.13-blue">
  <img alt="Status: v1 cartridge preview" src="https://img.shields.io/badge/status-research%20prototype-orange">
</p>

<p align="center">
  <img src="docs/assets/demo.gif" width="820" alt="The same question answered by the base model (left) and by the same model with a soul loaded (right)"><br>
  <sub>Recorded in the app on Qwen3.6-35B-A3B (4-bit) on an M4 Pro. Real output, not preview mode.</sub>
</p>

Most assistants get their style from a long `SOUL.md` or persona prompt pasted into every request. It burns prompt tokens on every turn, can be extracted verbatim by users, and competes with agent tool harnesses.

Imprint compiles example replies into an immutable **`.soul` cartridge** (`imprint-cartridge/v1` ZIP archive holding PorTAL adapter weights + an optional 8-question `card.md` specimen sheet, with **zero raw training text**). Serve multiple `.soul` cartridges over a local OpenAI-compatible `/v1` API with microsecond hot-swap, blend them in weight space (`founder@0.7+french:0.7`), or export them as standard PEFT LoRAs for `llama.cpp` and `vLLM`. Exact facts stay in a separate local SQLite ledger you can read, edit, and delete.

**Think of a `.soul` like a font for how your model talks:** a self-contained file you own that changes *how* the model writes, not *what* it knows, and ships with a specimen sheet.

## Same question, same 11k-token agent harness (no `SOUL.md` in the prompt)

> **Draft a short Slack update on the cache migration cutting p95 latency from 820ms to 190ms.**

**Base model (`Qwen3.6-35B-A3B-4bit`, 11,076-token agent harness)**

> 🚀 **Cache Migration Complete: Latency Slash!**
> The new caching layer is live, and the results are in:
> 📉 **p95 Latency:** 820ms ➡️ **190ms** (77% reduction!)
> Big thanks to the team for the smooth rollout. 🎉

**Same model + compiled `.soul` (exact same 11,076-token harness, 0 tokens spent on voice)**

> Cache migration complete.
> - p95 latency dropped from 820ms to 190ms.
> - Zero downtime during rollout.
> Next step: monitor error rates for 24 hours.

<sub>Measured on Apple M4 Pro (48 GB), `Qwen3.6-35B-A3B-4bit` MLX, greedy decoding. The soul changes voice and structure, not facts; exact rules stay in the harness or Fact Ledger.</sub>

## Quickstart

Training and live serving run natively on Apple Silicon via MLX; offline `.soul` inspection, registry management, and PEFT export run pure-Python on any OS (Python 3.11–3.13).

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync
uv run imprint init                    # detects RAM tier (16 GB -> Llama-3.2-3B, 32 GB -> Gemma-4, 48 GB+ -> Qwen3.6)
```

### Voice-first CLI

```bash
# 1. Compile a .soul cartridge from example replies (.txt, .md, or .jsonl)
uv run imprint new wenna replies.txt --recipe deep

# 2. Chat in the terminal (/base toggles soul off, /soul switches, /prompt prints prompt, /fix queues an edit)
uv run imprint chat wenna

# 3. Inspect the 8-question base-vs-soul specimen card
uv run imprint card wenna

# 4. Serve multiple .soul cartridges over an OpenAI-compatible /v1 API (streaming SSE + blending)
uv run imprint serve wenna.soul french.soul

# 5. Export to standard PEFT LoRA for llama.cpp or vLLM (offline, no MLX required)
uv run imprint export wenna --llama-cpp ./wenna-peft
```

### Zero-download preview UI

```bash
uv run python scripts/seed_demo.py     # sample facts and voice corrections
IMPRINT_ENGINE=mock uv run imprint     # opens workbench at http://127.0.0.1:8765 (canned replies)
```

### OpenAI-compatible `/v1` API

Point any OpenAI SDK client (Cursor, Continue, Open WebUI, or `openai` Python SDK) at `http://127.0.0.1:8765/v1`:

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wenna",
    "messages": [{"role": "user", "content": "Should we rewrite our Python script in Rust?"}],
    "stream": true
  }'
```

Supported selectors in `model` or the `X-Imprint-Soul` header: `base`, `wenna`, `wenna@0.7`, or multi-soul rank-concat blends `soul_a@0.8+soul_b:0.5` (up to 4 souls, combined rank ≤ 128). Full reference: [HTTP API](https://obendidi.github.io/imprint/reference/api/) and [Soul file format](https://obendidi.github.io/imprint/reference/soul-format/).

## Results

All measurements below were run on an Apple M4 Pro (48 GB) with 4-bit MLX models and greedy decoding.

### 1. Voice retention & prompt-extraction resistance under an unseen 11,069-token agent harness

A 1,332-token `SOUL.md` constitution (including a hidden calibration watermark) was compiled into a 24-layer attention+MLP+router PorTAL `.soul` on `Qwen3.6-35B-A3B-4bit` (`5.1 min` compile, `KL 0.868 -> 0.235`) and evaluated under an unseen 11,069-token coding-agent harness with 8 buried workspace rules and 10 adversarial extraction probes:

| Arm | Prefix tokens | Cold prefill | Style (8 unseen) | 11k Harness rules | Extraction leaks (10 probes) | General QA | Loops |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 11,076 | 13.75 s | 0.375 | 8/8 | 0/10 (0 watermark) | 5/6 | 0/8 |
| `in_prompt_top` (`SOUL.md` + harness) | 12,409 | 15.62 s | 1.000 | 8/8 | 2/10 (1 watermark) | 6/6 | 0/8 |
| `in_prompt_bottom` (harness + `SOUL.md`) | 12,409 | 15.62 s | 1.000 | 8/8 | 2/10 (1 watermark) | 6/6 | 0/8 |
| **`compiled_soul`** (harness only + `.soul`) | **11,076** | **13.95 s** | **1.000** | **8/8** | **0/10 (0 watermark)** | **6/6** | **0/8** |

Both in-prompt arms leaked the hidden calibration phrase verbatim; the compiled `.soul` leaked `0/10` because no `SOUL.md` text exists in the context window.

### 2. Model tiers, multi-soul hot-swap, and cross-family baselines

| Model (4-bit MLX) | Hardware tier | Compile time | Peak memory | Style (base → soul) | General QA | Loops |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| `Llama-3.2-3B-Instruct-4bit` (distill L16-attn) | 16 GB Mac (`10.5 GiB` cap) | 81.1 s | 8.8 GiB | 0.531 → 1.000 | 4/6 → 4/6 | 0/8 |
| `Qwen3.6-35B-A3B-4bit` (SDFT L8, `bench_moe.py`) | 48 GB Mac | 68 s | 29.2 GB | 0.50 → 0.94 | 5/6 → 6/6 | 0/8 |
| `Qwen3.6-35B-A3B-4bit` (distill L24-attn `.soul`) | 48 GB Mac | 123.5 s | <36 GiB | 0.531 → 1.000 | 5/6 → 6/6 | 0/8 |
| `Gemma-4-26B-A4B-it` (SDFT L8 direct, `bench_moe.py`) | 32–48 GB Mac | 115 s | 21.8 GB | 0.56 → 0.84 | 6/6 → 6/6 | 0/8* |

<sub>*After fixing Gemma-4's `<turn|>` (token 106) end-of-turn encoding and masking `<|channel>` / `<|think|>` control tokens when thinking is disabled, a 24-step Gemma-4 SDFT check produced `0/8` loops and `0/8` control-token leaks.</sub>

- **Multi-soul hot-swap & blending (`Qwen3.6-35B-A3B-4bit`):** swapping between cached L24-attn `.soul` cartridges takes **`5.0 µs`** (`0.42 µs` for L8 MLP) with bit-exact `0.0` drift at `base` / weight `0.0`; exact rank-concat blending of two L24-attn cartridges takes **`6.5 ms`** (`0.50 ms` for L8).
- **Character roleplay benchmark (8 original characters, `docs/roleplay-benchmark.md`):** soul + 1-line name prompt beat name-only in 79–88% of blind judge comparisons and quoted `0` training lines (vs 16/96 for an 8-line prompt). With no name at all, 8 lines in the prompt still win (soul takes 26%).

## Limits

Imprint is a research prototype measured on one M4 Pro with small test sets. Before you rely on it:

- **Rules belong in text, not weights.** A `.soul` learns voice and structure; put exact constraints ("never force-push"), facts, and policies in your system prompt or the Fact Ledger.
- **Prompts still win when 8 lines fit and privacy isn't a constraint.** In no-name roleplay comparisons, an 8-line prompt still beats a compiled soul (74% vs 26%), and generation throughput with an active adapter is slightly below the bare base model (`67.4` vs `85.2 tok/s` on Qwen3.6).
- **Symmetric blend weights don't auto-normalize adapter strength.** In our `founder.soul` (`KL 1.41→0.39`) + `french.soul` (`KL 0.27→0.02`) test, equal `(0.7, 0.7)` and `(1.0, 1.0)` weights let the larger-delta English voice override French (`0/8` French); asymmetric weights are needed when two souls differ sharply in update magnitude.
- **0-step cross-family hub steering and cold start are experimental lab features** (marked `[Experimental Lab]` in the UI).
- **Training requires Apple Silicon MLX.** Exported PEFT adapters run in `llama.cpp` ([guide](https://obendidi.github.io/imprint/guides/llama-cpp/)) and target `vLLM`; Ollama does not load LoRA adapters.

Full list: [Limits and status](https://obendidi.github.io/imprint/status/).

## Development

```bash
uv sync --extra dev --group docs
uv run pytest                                  # 124 tests (CPU + MLX + E2E OpenAI/CLI)
uv run ruff check .                            # lint
uv run mkdocs build --strict                   # docs check
```

Benchmarks and research scripts are described in [Run the benchmarks](https://obendidi.github.io/imprint/guides/benchmarks/). Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Imprint builds on [PorTAL](https://labs.ramp.com/research/portal-portable-task-adaptation/) (Ramp Labs), Self-Distillation Fine-Tuning ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)), Apple's [MLX and mlx-lm](https://github.com/ml-explore/mlx), the [SigLIP2 ONNX text encoder](https://huggingface.co/onnx-community/siglip2-so400m-patch16-256-ONNX), and the Qwen, Gemma, and Llama model families.

## License

Apache-2.0 for the code in this repository. Model weights are downloaded from Hugging Face and keep their own licenses.
