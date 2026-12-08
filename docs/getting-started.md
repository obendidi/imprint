# Install

**Preview mode runs every screen with no model download. Real models need, for now, an Apple Silicon Mac with about 48 GB of memory and a 20 GB download, or less memory if you start with Gemma-4.**

## What you need

| | Preview mode | Real models |
| :--- | :--- | :--- |
| Machine | Mac with Apple Silicon | Mac with Apple Silicon, 48 GB unified memory recommended; 32 GB may work with Gemma-4 (see below) |
| Disk | under 1 GB | 20.4 GB for `Qwen3.6-35B-A3B`, plus 15.6 GB for `Gemma-4-26B-A4B` to try a model switch |
| Memory in use | small | 29.2 GB peak with Qwen3.6, 21.8 GB with Gemma-4 (one model is loaded at a time) |
| Replies | canned sample replies | real model output |
| Tools | [`uv`](https://docs.astral.sh/uv/), Python 3.11+ | same |

This version trains and runs models interactively with MLX, Apple's machine-learning library, so training needs Apple Silicon. Finished trained adapters can be exported as PEFT LoRA weights and run in llama.cpp ([Run a soul in llama.cpp](guides/llama-cpp.md)); vLLM export/eval is built (not yet run on a GPU), while Ollama no longer loads LoRA adapters. Smaller models are listed in [Supported models](reference/models.md) but not benchmarked.

## Install

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync
uv run python scripts/seed_demo.py   # optional: sample facts and voice corrections
```

## Run

=== "Preview mode"

    ```bash
    IMPRINT_ENGINE=mock uv run imprint
    ```

    The engine returns sample replies and placeholder training numbers, so you can click through every screen without a model. Don't read anything into the scores it shows.

=== "Real models"

    ```bash
    uv run imprint
    ```

    The first chat downloads `Qwen3.6-35B-A3B` (4-bit) from Hugging Face, and progress shows in the terminal. The models are ungated, so no token is needed.

### With less memory: start on Gemma-4

Load Gemma-4-26B-A4B instead of Qwen3.6 and train your soul on it directly:

```bash
IMPRINT_MODEL=lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit uv run imprint
```

On an M4 Pro (48 GB), a soul trained directly on Gemma-4 from 36 example replies raised the style score from 0.56 to 0.84, with general questions at 6/6. Training took 115 s and memory peaked at 21.5 GB. That is close to the share of memory macOS lets the GPU use on a 32 GB Mac, so it should fit there but hasn't been tried. Close other large apps first.

Then open <http://127.0.0.1:8765>. Settings such as the port, the model and the data folder are environment variables: see [Configuration](reference/configuration.md).

## Calibration data for the hub

The 0-step model switch, cold start and the research scripts use calibration data (24.6 MB) that is not stored in git. It is attached to the `v0.2.0-platonic` GitHub release:

```bash
mkdir -p ~/.cache/imprint/platonic && curl -fsSL https://github.com/obendidi/imprint/releases/download/v0.2.0-platonic/platonic-calibration-v0.2.0.tar.gz | tar -xz -C ~/.cache/imprint/platonic
```

To keep it elsewhere, extract it to another folder and set `IMPRINT_PLATONIC_DIR` to that path. Without it, those features return an error that says what is missing; everything else works.

Cold start also needs the SigLIP2 text encoder ONNX files (vision ONNX is lazy-loaded only when encoding image facts):

```bash
uv run hf download onnx-community/siglip2-so400m-patch16-256-ONNX onnx/text_model_int8.onnx tokenizer.json
```

The first time a model is steered, Imprint runs 16 short calibration prompts through it and caches the result in the same folder.

## Next

[Your first soul](tutorials/first-soul.md) walks through the app, from describing a voice to checking what the soul changed. Your data stays in the `data/` folder: see [Data folder](reference/data-folder.md).
