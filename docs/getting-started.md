# Getting started

**Preview mode runs the full workbench in about 3 minutes without downloading any model. The full setup needs an Apple Silicon Mac and about 36 GB of model downloads.**

## What you need

| | Preview mode | Full local models |
| :--- | :--- | :--- |
| Machine | Mac with Apple Silicon | Mac with Apple Silicon, 48 GB unified memory recommended |
| Disk | under 1 GB | 20.4 GB for `Qwen3.6-35B-A3B`, plus 15.6 GB for `Gemma-4-26B-A4B` to try a model switch |
| Memory in use | small | 29.2 GB peak with Qwen, 21.8 GB with Gemma (one model is loaded at a time) |
| Replies | canned sample replies | real model output |
| Tools | [`uv`](https://docs.astral.sh/uv/), Python 3.11+ | same |

Imprint uses MLX, Apple's machine-learning library, so it runs on Apple Silicon only. A small `Qwen3-1.7B` option is listed in the settings for 16 GB machines, but it has not been benchmarked.

## Install

```bash
git clone git@github.com:obendidi/imprint.git
cd imprint
cp .env.example .env
uv sync --extra dev
uv run python scripts/seed_demo.py   # sample facts and voice corrections
```

## Run

=== "Preview mode"

    ```bash
    IMPRINT_ENGINE=mock uv run imprint
    ```

    The engine returns sample replies and placeholder training numbers, so you can click through every screen without a model. Don't read anything into the scores it shows.

=== "Full local models"

    ```bash
    uv run imprint
    ```

    The first chat downloads `Qwen3.6-35B-A3B` (4-bit) from Hugging Face, which takes a while. Models are ungated, so no token is needed.

Then open <http://127.0.0.1:8765>.

## A 3-minute tour

The workbench has six tabs:

1. **Onboarding wizard.** Answer three questions about how you write (or load the "Founder Voice" preset with 36 example replies), review the generated training pairs, then bake them into a soul. A loss curve shows the training.
2. **Chat & A/B compare.** Click *Try demo prompt*, then *Send*. The left card is the untouched model, the right card is the same model with your soul. Both get the same 5-word system prompt. Chips under the reply show which ledger facts were used.
3. **Fact ledger.** Add or delete facts. Deleted facts stop appearing in replies on the next message.
4. **Sleep consolidation.** On any chat reply, click *Edit & teach weights* and write the reply you wanted. The correction joins a queue; *Consolidate into weights* trains it into the soul, with automatic rollback if the result is worse.
5. **Soul & portability.** See your 1 KB soul, switch model families (0 align steps means no training), build a soul from up to 4 messages, edit the system line, and download everything as JSON. See [Switch models](guides/switch-models.md).
6. **MoE benchmarks.** The measured results from this repo.

## Calibration data for the hub

The 0-step model switch, cold start and the research scripts use calibration data (24.6 MB) that is not stored in git. It is attached to the `v0.2.0-platonic` GitHub release:

```bash
mkdir -p ~/.cache/imprint/platonic && gh release download v0.2.0-platonic -R obendidi/imprint -p 'platonic-calibration-v0.2.0.tar.gz' -O - | tar -xz -C ~/.cache/imprint/platonic
```

To keep it elsewhere, extract it to another folder and set `IMPRINT_PLATONIC_DIR` to that path. Without it, those features return an error that says what is missing; everything else works.

Cold start also needs the SigLIP2 text encoder (1.1 GB):

```bash
uv run hf download onnx-community/siglip2-so400m-patch16-256-ONNX onnx/text_model_int8.onnx onnx/vision_model_int8.onnx tokenizer.json
```

The first time a model is steered, Imprint runs 16 short calibration prompts through it and caches the result in the same folder.

## Where your data lives

Everything stays in the `data/` folder (set by `IMPRINT_DATA_DIR`), which git ignores:

| Path | Contents |
| :--- | :--- |
| `data/imprint.db` | SQLite: profile, facts, corrections, chat history, consolidation runs |
| `data/imprints/soul.json` | Your 1 KB hub soul: 256 numbers plus where they came from |
| `data/imprints/active_imprint.npz` | The trained adapter for the active model |
| `data/imprints/portal_transfer.npz` | The trained adapter's soul and generator core, used for switches with align steps above 0 |

To start fresh, stop the app and move the `data/` folder away.
