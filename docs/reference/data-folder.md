# Data folder

**Everything Imprint stores stays in one local folder, set by `IMPRINT_DATA_DIR` or `--data-dir` (default `./data`).** Git ignores it. One data folder holds an entire registry of `.soul` cartridges, facts, chat history, and compile jobs.

## Files

| Path | Contents |
| :--- | :--- |
| `imprint.db` | SQLite database (WAL mode, schema version 1): cartridge aliases, compile jobs, facts, corrections, chat history, profile, and consolidation runs |
| `cartridges/objects/<sha256>.soul` | Immutable, content-addressed `.soul` archives published atomically via `os.replace` |
| `cartridges/staging/` | Temporary copies validated and hashed before atomic publish (cleaned up on completion) |
| `.imprint-metal.lock` | Non-blocking per-data-dir advisory lock (`flock`) ensuring only one MLX process owns the Metal GPU at a time |
| `preview/` | Isolated data directory automatically used when `IMPRINT_ENGINE=mock` starts against a folder holding real MLX workbench data |
| `imprints/active_imprint.npz` and `.json` | Legacy workbench adapter and metadata written by sleep consolidation |
| `imprints/portal_transfer.npz` and `.json` | Workbench PorTAL generator bundle used for alignment-retrained cross-family switches |
| `imprints/soul.json` | Experimental 1 KB hub vector (`imprint-hub-soul/v1`) written by hub extraction or cold start |

## Database tables (`imprint.db`)

SQLite starts in WAL mode with `busy_timeout=5000` and migrates legacy databases (`user_version 0 -> 1`) automatically on open:

| Table | One row per |
| :--- | :--- |
| `cartridges` | Content-addressed `.soul` object (`digest`, `base_model`, `revision`, `payload_kind`, `has_card`, `created_at`) |
| `soul_names` | Local alias mapped to a cartridge digest (deleted objects are garbage-collected once unreferenced) |
| `compile_jobs` | Async `/v1/compile` job (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`) |
| `profile` | Workspace display name, style summary, active system line, active model ID, and workbench imprint kind |
| `facts` | Exact fact in the Fact Ledger (`category`, `title`, `content`) |
| `fact_embeddings` | Stored multimodal embedding for the research pipeline (`ON DELETE CASCADE` with `facts`) |
| `corrections` | Example reply or `/fix` correction queued for sleep consolidation |
| `messages` | Studio workbench chat history (base and imprinted columns kept separate for A/B history isolation) |
| `consolidations` | Workbench sleep consolidation run with NLL before/after, KL drift, and eval-gate outcome |

## Shared caches outside the data folder

| Path | Contents |
| :--- | :--- |
| `~/.cache/huggingface/` | Downloaded Hugging Face model snapshots and optional SigLIP2 text encoder ONNX files |
| `~/.cache/imprint/platonic/` | Optional experimental hub calibration bundle (or the path in `IMPRINT_PLATONIC_DIR`) |
| `~/.cache/imprint/platonic/cache/qa_calib_<model>.npz` | Cached 16-prompt neutral QA activation statistics for experimental hub steering |
