# Configuration

**Imprint reads its settings from environment variables when it starts.** It does not read `.env` files by itself.

Set variables for one run:

```bash
IMPRINT_DATA_DIR=./data/mara IMPRINT_PORT=8766 uv run imprint
```

Or keep them in a file and pass it to uv:

```bash
cp .env.example .env    # then edit .env
uv run --env-file .env imprint
```

## Variables

| Variable | Default | What it sets |
| :--- | :--- | :--- |
| `IMPRINT_ENGINE` | `mlx` | `mlx` runs real models; `mock` is preview mode, with canned replies and no download. |
| `IMPRINT_DATA_DIR` | `./data` | The [data folder](data-folder.md): database and soul files. Use one per voice or character. |
| `IMPRINT_MODEL` | `mlx-community/Qwen3.6-35B-A3B-4bit` | Model loaded at start. See [Supported models](models.md). |
| `IMPRINT_PORT_TARGET_MODEL` | `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | Model preselected for *Switch model*. |
| `IMPRINT_HOST` | `127.0.0.1` | Address the server listens on. Keep it local: the API has no authentication. |
| `IMPRINT_PORT` | `8765` | Server port. |
| `IMPRINT_PLATONIC_DIR` | unset | Folder with the hub calibration bundle. Unset means `~/.cache/imprint/platonic`. An empty value turns hub features off. A path that doesn't exist is an error. |
| `IMPRINT_ADAPTED_LAYERS` | `8` | How many of the model's last layers get the trained adapter. |
| `IMPRINT_LORA_RANK` | `8` | Rank of the trained adapter, the width of its two thin matrices. |
| `IMPRINT_LATENT_DIM` | `256` | Length of the trained soul in numbers. The hub soul is always 256. |
| `IMPRINT_ROUTER_BIAS` | `0` | `1` turns on the 4 KiB router bias at start. It changed the benchmark's style score by less than 0.01. |
| `HF_TOKEN` | unset | Hugging Face token, only for gated models. The default models are ungated. |

The benchmarks used the defaults for every training setting. Other values work but were not measured.

## Per-request settings

Chat settings such as `temperature`, `max_tokens` and whether to use the ledger are set per request, not at start. See [HTTP API](api.md).
