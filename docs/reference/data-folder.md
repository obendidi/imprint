# Data folder

**Everything Imprint learns about you stays in one folder on your machine, set by `IMPRINT_DATA_DIR` (default `./data`).** Git ignores it. Copy it to back up a voice; move it away to start fresh.

## Files

| Path | Contents |
| :--- | :--- |
| `imprint.db` | SQLite database: profile and system line, facts, corrections, chat history, consolidation runs |
| `imprints/soul.json` | The 1 KB hub soul. Format: [Soul file format](soul-format.md) |
| `imprints/active_imprint.npz` and `.json` | The trained adapter for the loaded model, and its metadata |
| `imprints/portal_transfer.npz` and `.json` | The trained soul and its per-user generator core (about 3.2 MB), used for model switches with align steps above 0 |

`soul.json` is rewritten by a cold start and by every kept consolidation, which reads a fresh hub soul from your example replies. The `.npz` files are rewritten by every kept consolidation and every switch.

## Database tables

| Table | One row per |
| :--- | :--- |
| `profile` | Data folder: name, style summary, system line, active imprint kind (`trained` or `hub`), loaded model |
| `facts` | Fact in the ledger |
| `fact_embeddings` | Stored embedding of a fact, used by the research pipeline's multimodal ledger. Deleted together with its fact |
| `corrections` | Example reply or correction, with whether a kept consolidation has used it |
| `messages` | Chat message |
| `consolidations` | Consolidation run, with its before and after scores |

Older databases get new columns added when the app starts. There is no downgrade.

## Outside the data folder

These are shared by every data folder on the machine:

| Path | Contents |
| :--- | :--- |
| `~/.cache/huggingface/` | Downloaded models and the SigLIP2 text encoder |
| `~/.cache/imprint/platonic/` | The hub calibration bundle (or the folder in `IMPRINT_PLATONIC_DIR`) |
| `~/.cache/imprint/platonic/cache/qa_calib_<model>.npz` | Written the first time a model is steered: its internal states on 16 neutral questions, so steering can leave those directions alone |
