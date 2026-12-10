# Install

**Imprint trains and serves `.soul` cartridges natively on Apple Silicon Macs starting at 16 GB of unified memory.** Offline `.soul` inspection, registry management, PEFT LoRA export, and preview mode run pure-Python on macOS, Linux, and Windows (Python 3.11–3.13).

## Hardware tiers

Run `uv run imprint init` to detect your machine's memory and pin the matching default model:

| Hardware tier | Default model | Download | Peak memory | What works |
| :--- | :--- | ---: | ---: | :--- |
| **48 GB+ Apple Silicon** | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB | 29.2 GB (L8) / <36 GiB (L24) | Full L8 fast & L24 deep `.soul` compiles, multi-soul `/v1` serving, Studio UI |
| **32 GB Apple Silicon** | `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | 15.6 GB | 21.8 GB | Direct `.soul` compiles, multi-soul `/v1` serving, Studio UI |
| **16–24 GB Apple Silicon** | `mlx-community/Llama-3.2-3B-Instruct-4bit` | 1.8 GB | 8.8 GiB | L16-attn `.soul` compiles (`~81 s`), `/v1` serving, Studio UI |
| **Any OS / <16 GB** | Preview mode (`IMPRINT_ENGINE=mock`) or offline CLI | <1 GB | Small | Studio UI preview, `imprint souls`, `imprint export`, `imprint new --dry-run` |

Imprint checks physical RAM before loading a model and refuses oversized models unless you pass `--force` or pick a smaller `--model`. Finished `.soul` cartridges export offline to PEFT LoRA for [llama.cpp](guides/llama-cpp.md) (Linux, Windows, CPU, NVIDIA; `vLLM` untested).

## Install

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync
uv run imprint init
```

## Quickstart

=== "Voice-first CLI"

    ```bash
    # 1. Compile a .soul cartridge from example replies (.txt, .md, or .jsonl)
    uv run imprint new wenna replies.txt --recipe fast

    # 2. Chat in the terminal (/base toggles soul off, /soul switches, /fix queues an edit)
    uv run imprint chat wenna

    # 3. Inspect the 8-question base-vs-soul specimen card
    uv run imprint card wenna

    # 4. Serve multiple souls over an OpenAI-compatible /v1 API (and Studio UI)
    uv run imprint serve wenna.soul french.soul
    ```

    Use `--recipe deep` on 48 GB Macs for 24-layer attention+MLP distillation with neutral QA anchors. See [CLI reference](reference/cli.md) for every subcommand and flag.

=== "Studio UI (real model)"

    ```bash
    uv run imprint ui
    ```

    Open <http://127.0.0.1:8765>. Bare `uv run imprint` is an alias for `uv run imprint ui`. The first real generation downloads the active model from Hugging Face (ungated; no token needed).

=== "Preview mode (zero download)"

    ```bash
    uv run python scripts/seed_demo.py     # optional: sample facts and voice corrections
    IMPRINT_ENGINE=mock uv run imprint
    ```

    Opens Imprint Studio at <http://127.0.0.1:8765> with canned replies and placeholder metrics. Preview mode automatically diverts to `<data_dir>/preview` whenever `<data_dir>` holds real MLX workbench data so it never overwrites trained weights or queues.

## Calibration data for the hub (experimental) { #calibration-data-for-the-hub }

The experimental 0-step cross-family hub switch and 4-message cold start (under **Lab** in Studio) use a 24.6 MB calibration bundle attached to the `v0.2.0-platonic` GitHub release:

```bash
mkdir -p ~/.cache/imprint/platonic && curl -fsSL https://github.com/obendidi/imprint/releases/download/v0.2.0-platonic/platonic-calibration-v0.2.0.tar.gz | tar -xz -C ~/.cache/imprint/platonic
```

Set `IMPRINT_PLATONIC_DIR` if you extract it elsewhere. Cold start also uses the SigLIP2 text encoder ONNX files (vision ONNX loads lazily only for image facts):

```bash
uv run hf download onnx-community/siglip2-so400m-patch16-256-ONNX onnx/text_model_int8.onnx tokenizer.json
```

Without these downloads, all `.soul` cartridge compilation, `/v1` serving, blending, Studio UI, and Fact Ledger features work normally.

## Next

- Walk through creating and testing a voice in [Your first soul](tutorials/first-soul.md).
- Explore every command in the [CLI reference](reference/cli.md).
- Point OpenAI SDK clients at `http://127.0.0.1:8765/v1` with the [HTTP API reference](reference/api.md).
