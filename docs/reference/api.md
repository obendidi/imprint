# API and settings

**The workbench is a thin page over a local HTTP API on `http://127.0.0.1:8765`.** Anything the page does, a script can do. Requests and responses are JSON.

## Endpoints

### Chat

| Method and path | What it does |
| :--- | :--- |
| `POST /api/chat` | Answer a message. Body: `message` (required), `compare_ab` (default `true`: returns both base and imprinted replies), `use_imprint` (default `true`), `use_ledger` (default `true`), `max_tokens` (16–1024, default 220), `temperature` (0–1.5, default 0). Returns 409 if the active imprint is a hub soul the loaded model can't use. |
| `GET /api/messages` | The last 60 messages. |
| `DELETE /api/messages` | Clear the chat history. |

```bash
curl -X POST http://127.0.0.1:8765/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Should we rewrite the ingestion script in Rust?", "compare_ab": true}'
```

### Fact ledger

| Method and path | What it does |
| :--- | :--- |
| `GET /api/facts` | List all facts. |
| `POST /api/facts` | Add a fact. Body: `category` (default `project`), `title`, `content`. |
| `DELETE /api/facts/{id}` | Delete a fact. Returns 404 if it doesn't exist. |

### Voice training

| Method and path | What it does |
| :--- | :--- |
| `GET /api/corrections` | List example replies and corrections. |
| `POST /api/corrections` | Add one. Body: `prompt`, `preferred_response` (both required), `base_response`, `note`. |
| `DELETE /api/corrections/{id}` | Delete one. |
| `POST /api/consolidate` | Train the queue into the soul. Body: `mode` (`source`, `z_only` or `port`), `steps` (2–120, default 32), `lr` (default 0.0004), `kl_weight` (default 0.04). See [Teach it your voice](../guides/teach-your-voice.md#run-sleep-consolidation). |
| `GET /api/consolidations` | History of consolidation runs with before/after scores. |

### Onboarding

| Method and path | What it does |
| :--- | :--- |
| `GET /api/presets/founder` | The Founder Voice sample profile. |
| `POST /api/onboarding/synthesize` | Turn answers (`decision_style`, `formatting_rules`, `pet_peeves`, `sample_messages`) into training pairs to review. |
| `POST /api/onboarding` | Save the profile and pairs; with `run_consolidation: true`, also train. |

### Soul and models

| Method and path | What it does |
| :--- | :--- |
| `POST /api/port` | Switch to another model. Body: `target_model_id`, `steps` (0–80, default 0). `steps: 0` steers the target with the hub soul and no training; above 0 retrains the trained adapter's alignment layer. Returns 409, before unloading anything, if the hub can't serve the switch. See [Switch models](../guides/switch-models.md). |
| `POST /api/router-bias` | Turn the 4 KiB router bias on or off. Body: `enabled`. |
| `GET /api/export/soul` | Profile, facts, corrections and the 1 KB hub soul (`soul`, or `null`) as JSON, plus engine status. |
| `POST /api/cold-start` | Predict a 1 KB hub soul from 1–4 `messages` with no training, save it, and apply it if the loaded model can be steered. The response's `applied_to_model` is `null` otherwise, with the reason in `note`. Returns 409 if the calibration data is missing. |
| `GET /api/status` | Engine mode, loaded model, active imprint (`imprint_kind`: `trained` or `hub`), hub soul metadata, hub errors, adapter sizes and profile. |
| `PATCH /api/profile` | Set the system line. Body: `system_prompt` (1–2000 characters). |

### Benchmarks

| Method and path | What it does |
| :--- | :--- |
| `GET /api/benchmarks` | The MoE benchmark report. |
| `GET /api/platonic/benchmarks` | The Platonic Soul benchmark report. |

## Settings

Set these in `.env` or the environment.

| Variable | Default | What it sets |
| :--- | :--- | :--- |
| `IMPRINT_HOST` | `127.0.0.1` | Address the server listens on. Keep it local: the API has no authentication. |
| `IMPRINT_PORT` | `8765` | Server port. |
| `IMPRINT_DATA_DIR` | `./data` | Where the database and soul files live. Use one folder per voice or character. |
| `IMPRINT_ENGINE` | `mlx` | `mlx` for real models, `mock` for preview mode. |
| `IMPRINT_MODEL` | `mlx-community/Qwen3.6-35B-A3B-4bit` | Model loaded at start. |
| `IMPRINT_PORT_TARGET_MODEL` | `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | Default target for model switches. |
| `IMPRINT_ADAPTED_LAYERS` | `8` | How many of the last layers get the adapter. |
| `IMPRINT_LORA_RANK` | `8` | Adapter rank (size of the thin matrices). |
| `IMPRINT_LATENT_DIM` | `256` | Soul length in numbers. |
| `IMPRINT_ROUTER_BIAS` | `0` | `1` to enable the router bias at start. |
| `IMPRINT_PLATONIC_DIR` | unset | Folder with the hub calibration data. Unset: `~/.cache/imprint/platonic`. Empty string: turn hub features off. |
| `HF_TOKEN` | unset | Only for gated models; the defaults are ungated. |
