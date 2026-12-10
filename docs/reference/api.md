# HTTP API

**Imprint serves both an OpenAI-compatible multi-soul API under `/v1/*` and the local workbench API under `/api/*` on `http://127.0.0.1:8765`.** The API has no authentication, so keep it bound to `127.0.0.1`.

Server settings such as the port and data folder are environment variables: see [Configuration](configuration.md).

## OpenAI-compatible multi-soul API (`/v1`)

Start the server with `imprint serve` (optionally passing `.soul` files to install on startup). All operations serialize on a single model-owner thread so concurrent requests never touch MLX weights simultaneously.

| Method and path | What it does |
| :--- | :--- |
| `GET /v1/models` | List `"base"` plus every installed soul alias matching the active base model and revision. |
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming SSE and non-streaming). Supports `developer` role, multipart text content, `stream_options.include_usage`, `temperature` (default `0.7`), and `X-Imprint-Soul` header override. Pre-stream validation errors (`unknown_soul`, `incompatible_base`, `queue_full`) return structured HTTP error JSON before SSE headers commit. |
| `POST /v1/compile` | Queue an asynchronous `.soul` cartridge compile job (`202 Accepted`) from `examples` or `teacher_prompt` using `recipe` (`fast` L8 MLP or `deep` L24 attention + anchors). |
| `GET /v1/compile/{job_id}` | Poll compile job status (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`). |
| `DELETE /v1/compile/{job_id}` | Cooperatively cancel a queued or running compile job. |

### Soul selector and blending grammar

Pass any of the following in `model` (or the `X-Imprint-Soul` header):

- `base` (or `imprint:base`) — base model with zero adapter drift.
- `wenna` — single installed `.soul` cartridge (sub-microsecond pointer swap).
- `wenna@0.7` — scaled single soul (weights in `[-2.0, 2.0]`).
- `founder@0.8+french:0.8` — exact rank-concatenated blend of up to 4 souls (`sum(rank) <= 128`).

```bash
curl -X POST http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "founder@0.8+french:0.8",
    "messages": [{"role": "user", "content": "Should we rewrite our parser in Rust?"}],
    "stream": true
  }'
```

## Workbench endpoints (`/api`)

Anything the workbench UI does, a script can do. Errors come back as `{"detail": "..."}` with a 4xx status.

### Chat

| Method and path | What it does |
| :--- | :--- |
| `POST /api/chat` | Answer a message using bounded multi-turn history from SQLite (base and imprinted arms keep isolated histories in A/B mode; user messages are persisted only after generation succeeds). Body: `message` (required), `compare_ab` (default `true`: returns both base and imprinted replies), `use_imprint` (default `true`), `use_ledger` (default `true`), `max_tokens` (16–1024, default 220), `temperature` (0–1.5, default 0). Returns 409 if the active imprint is a hub soul the loaded model can't use. |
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
| `POST /api/consolidate` | Train the queue into the soul. Body: `mode` (`source`, `z_only` or `port`), `steps` (2–120, default 32), `lr` (default 0.0004), `kl_weight` (default 0.3). See [Teach it a voice](../guides/teach-your-voice.md#run-sleep-consolidation). |
| `GET /api/consolidations` | History of consolidation runs with before/after scores. |

### Onboarding

| Method and path | What it does |
| :--- | :--- |
| `GET /api/presets/founder` | The Founder Voice sample profile. |
| `POST /api/onboarding/synthesize` | Turn answers (`decision_style`, `formatting_rules`, `pet_peeves`, `sample_messages`, `include_founder_pack`) into training pairs to review. |
| `POST /api/onboarding`, `POST /api/onboarding/imprint` | Save the profile and pairs; with `run_consolidation: true`, also train. |

### Soul registry and compile jobs (Studio)

| Method and path | What it does |
| :--- | :--- |
| `GET /api/souls` | List installed `.soul` cartridges with SHA-256 digest, pinned base model/revision, active-base compatibility flag, PorTAL architecture, and file size. Never triggers a lazy model download. |
| `GET /api/souls/{name}` | Return full metadata plus the embedded `card.md` specimen sheet for one installed soul. |
| `GET /api/souls/{name}/download` | Download the immutable `.soul` ZIP archive (`application/octet-stream`). |
| `POST /api/souls/install?name=<alias>&replace=false` | Validate and install a raw `.soul` binary request body (up to 64 MiB) into the local registry. |
| `DELETE /api/souls/{name}` | Remove an alias and garbage-collect its object file once no alias references it. |
| `POST /api/souls/{name}/card` | Regenerate an 8-question base-vs-soul specimen card against the active model. |
| `GET /api/compile/jobs` | List async `/v1/compile` jobs from SQLite, newest first. |

### Soul and models (workbench & experimental lab)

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
