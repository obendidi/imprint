# CLI reference

**`imprint` ships a voice-first CLI for compiling, inspecting, chatting with, serving, and exporting `.soul` cartridges.** Offline commands (`init`, `souls`, `export`, `new --dry-run`) never import MLX and run on any OS.

Global flag before any subcommand: `--data-dir PATH` overrides `IMPRINT_DATA_DIR` (default `./data`). Bare `imprint` with no subcommand starts the Studio UI (`imprint ui`).

## Commands

| Command | Requires MLX | What it does |
| :--- | :---: | :--- |
| `imprint init` | No | Detect host RAM tier, initialize `data_dir`, and record the recommended model in SQLite. |
| `imprint new <name> <source>` | Yes (unless `--dry-run`) | Scrub secrets, compile a `.soul` cartridge from `.txt`, `.md`, or `.jsonl` examples, and install it under `<name>`. |
| `imprint chat [soul]` | Yes | Interactive terminal chat with live soul switching and `/fix` correction queuing. |
| `imprint sleep` | Yes | Fold queued `/fix` corrections into the active workbench adapter with eval-gate rollback. |
| `imprint card <name>` | Only with `--regenerate` | Print a soul's 8-question `card.md` specimen sheet (or regenerate it against the active model). |
| `imprint serve [files...]` | Yes (unless `IMPRINT_ENGINE=mock`) | Install optional `.soul` files and start the OpenAI-compatible `/v1` API and Studio UI. |
| `imprint souls {ls,add,rm,show}` | No | Manage installed `.soul` cartridges in the local content-addressed registry. |
| `imprint export <name> --llama-cpp <dir>` | No | Export a `.soul` cartridge (alias or file path) to standard PEFT LoRA weights. |
| `imprint ui` | Yes (unless `IMPRINT_ENGINE=mock`) | Start the Imprint Studio web workbench and `/v1` API on `127.0.0.1:8765`. |

## `imprint init`

```bash
uv run imprint init [--force]
```

Detects physical RAM (`16–24 GiB` -> `Llama-3.2-3B-Instruct-4bit`, `32 GiB` -> `Gemma-4-26B-A4B-4bit`, `48+ GiB` -> `Qwen3.6-35B-A3B-4bit`, `<16 GiB` -> preview mode) and initializes `imprint.db`.

## `imprint new`

```bash
uv run imprint new <name> <source> \
  [--recipe fast|deep] [--steps N] [--lr 4e-4] [--kl-weight 0.3] \
  [--no-card] [--replace] [--dry-run] [--model MODEL_ID] [--force]
```

- `name`: lowercase soul alias (`[a-z][a-z0-9_-]{0,47}`, reserving `base`).
- `source`: `.txt` / `.md` (replies separated by blank lines) or `.jsonl` (`{"prompt": "...", "response": "..."}`). Common secret tokens (OpenAI, Anthropic, GitHub, Hugging Face, AWS, Slack, Google API keys, PEM blocks, emails, phone numbers) are scrubbed before training; `--dry-run` prints the scrubbed preview and redaction count without loading a model.
- `--recipe fast` trains the 8-layer MLP/shared-expert PorTAL adapter (default `32` steps); `--recipe deep` runs 24-layer attention + MLP + router-bias context distillation with 16 disjoint neutral QA anchors (default `144` steps).
- Warns if the input looks like imperative rules rather than example replies in a voice.

## `imprint chat`

```bash
uv run imprint chat [soul] [--base] [--model MODEL_ID] [--temperature 0.7] [--max-tokens 220] [--force]
```

Accepts any valid selector (`base`, `wenna`, `wenna@0.7`, `founder@0.8+french:0.5`). Inside the session:

| Slash command | What it does |
| :--- | :--- |
| `/base` | Switch to the untouched base model (bit-exact `0.0` drift). |
| `/soul <selector>` | Hot-swap to another installed soul or weight-space blend. |
| `/prompt` | Print the active minimal system prompt (`Reply to the user.`). |
| `/fix <preferred reply>` | Queue a rewrite of the last reply for `imprint sleep`. |
| `/quit` or `/exit` | Exit the session. |

## `imprint serve`

```bash
uv run imprint serve [file1.soul file2.soul ...] \
  [--host 127.0.0.1] [--port 8765] [--model MODEL_ID] [--force]
```

Installs any passed `.soul` paths under sanitized stem aliases (refusing silent overwrites if an alias already points to different bytes) and starts the single-owner `ModelService` serving `/v1/*`, `/api/*`, and Studio UI. Acquires `<data_dir>/.imprint-metal.lock` in MLX mode so two processes never load models onto the Metal GPU at once.

## `imprint souls`

```bash
uv run imprint souls ls
uv run imprint souls add path/to/wenna.soul --name wenna [--replace]
uv run imprint souls show wenna
uv run imprint souls rm wenna
```

Installs validate the archive against `imprint-cartridge/v1`, verify every member SHA-256 and float32 finiteness, and publish atomically into `<data_dir>/cartridges/objects/<sha256>.soul`.

## `imprint export`

```bash
uv run imprint export <name-or-path> --llama-cpp <out_dir> [--allow-drop-router-bias]
```

Writes `adapter_config.json` and `adapter_model.safetensors` with the exact trained `alpha` from the cartridge manifest. Refuses to silently drop nonzero MoE router bias unless `--allow-drop-router-bias` is passed. See [Run a soul in llama.cpp](../guides/llama-cpp.md).
