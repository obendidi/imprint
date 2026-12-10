# Configuration

**Imprint reads defaults from environment variables and lets CLI flags override them per run.** It does not read `.env` files by itself.

Set variables for one run:

```bash
IMPRINT_DATA_DIR=./data/work IMPRINT_PORT=8766 uv run imprint serve
```

Or pass CLI flags directly:

```bash
uv run imprint --data-dir ./data/work serve --port 8766 --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

Or keep variables in a `.env` file and pass it through `uv`:

```bash
cp .env.example .env    # then edit .env
uv run --env-file .env imprint
```

## Environment variables

| Variable | Default | What it sets |
| :--- | :--- | :--- |
| `IMPRINT_ENGINE` | `mlx` | `mlx` runs real Apple Silicon models; `mock` runs preview mode with canned replies and no download. |
| `IMPRINT_DATA_DIR` | `./data` | The [data folder](data-folder.md): SQLite database, `.soul` object store, and workbench adapters. |
| `IMPRINT_MODEL` | `mlx-community/Qwen3.6-35B-A3B-4bit` | Base model loaded at start (overridden by the model saved in `imprint.db` by `imprint init` or a model switch unless `IMPRINT_MODEL` or `--model` is explicitly set). See [Supported models](models.md). |
| `IMPRINT_PORT_TARGET_MODEL` | `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | Default target preselected in Lab *Switch base model*. |
| `IMPRINT_HOST` | `127.0.0.1` | Bind address for the HTTP server. Keep it local: the API has no authentication. |
| `IMPRINT_PORT` | `8765` | HTTP server port (serves `/v1/*`, `/api/*`, and Studio UI). |
| `IMPRINT_PLATONIC_DIR` | unset | Experimental hub calibration folder. Unset means `~/.cache/imprint/platonic`. Empty disables hub features. A nonexistent path is an error. |
| `IMPRINT_ADAPTED_LAYERS` | `8` | Default number of trailing layers adapted by legacy workbench consolidation (`fast` `.soul` compiles also use 8; `deep` compiles use 24). |
| `IMPRINT_LORA_RANK` | `8` | Default PorTAL rank for legacy workbench consolidation (`deep` `.soul` compiles use rank 16, alpha 16). |
| `IMPRINT_LATENT_DIM` | `256` | Size of `z_user` in float32 values. |
| `IMPRINT_ROUTER_BIAS` | `0` | `1` enables the optional 4 KiB MoE router bias in workbench mode. |
| `HF_TOKEN` | unset | Hugging Face token, only needed for gated checkpoints. Default models are ungated. |

## Memory fit check

Before loading a real MLX model, CLI commands (`imprint new`, `imprint chat`, `imprint sleep`, `imprint serve`) check host physical RAM against the target model tier (`16 GiB` for Llama-3.2-3B / Qwen3-1.7B, `32 GiB` for Gemma-4-26B / Qwen3-30B, `48 GiB` for Qwen3.6-35B). Pass `--model <id>` to select a fitting checkpoint or `--force` to override.

## Per-request settings

Voice selector (`model` or `X-Imprint-Soul`), `temperature`, `max_tokens`, `repetition_penalty`, and streaming (`stream`) are set per request on `/v1/chat/completions`, or from the **Parameters** popover in Imprint Studio. See [HTTP API](api.md).
