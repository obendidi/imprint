# Troubleshooting

**Most issues come from RAM tier limits, a second process holding the Metal GPU lock, a mismatched base model revision, or missing optional lab downloads.** OpenAI `/v1` routes return `{"error": {"code": "...", "message": "..."}}`; `/api/*` routes return `{"detail": "..."}` and surface the same text in a Studio toast.

## "... requires at least 48 GiB RAM, but this machine has ..."

Imprint checks host physical RAM before loading MLX weights. Run `uv run imprint init` to pick the checkpoint matching your Mac (`Llama-3.2-3B-Instruct-4bit` on 16–24 GB, `Gemma-4-26B-A4B` on 32 GB, `Qwen3.6-35B-A3B` on 48 GB+), pass `--model <id>`, or pass `--force` to override.

## "Another Imprint process already owns the model (lock .../.imprint-metal.lock)"

Only one process can hold MLX weights on the Metal GPU per data folder at a time. Stop the other `imprint serve`, `imprint ui`, `imprint chat`, or `imprint new` process, or use a separate `--data-dir` if you are running preview mode (`IMPRINT_ENGINE=mock`).

## `incompatible_base`: "Soul '...' targets ... but the active base is ..."

A `.soul` cartridge pins both the base model ID and 40-hex Hugging Face snapshot revision. Either start Imprint with that base model (`--model <id>`), or recompile the soul against the currently loaded base model.

## "Compile failed" or "Rolled back"

- **Compile failed:** inspect the error detail in the **Souls** compile jobs tray or `GET /v1/compile/{job_id}`. Check that the alias is lowercase (`[a-z][a-z0-9_-]{0,47}`, not `base`) and that you passed `--replace` if overwriting an existing alias.
- **`training_rejected`:** the eval gate rolled training back because NLL worsened, KL drift exceeded the ceiling, or the loss became NaN. No soul is written, and with `--replace` the existing soul is kept. Use 20–36 example replies, or lower `--lr` if you raised it.
- **Consolidation rolled back:** the eval gate restored the previous adapter because NLL worsened or KL drift exceeded the ceiling. Add fresh corrections, lower **Steps**, or keep `kl_weight >= 0.3`.

## The reply loops or repeats tokens

- For trained `.soul` cartridges and workbench consolidation, keep `kl_weight >= 0.3` (the default). Gemma-4's `<turn|>` end-of-turn encoding and `<|channel>` / `<|think|>` control-token masking are fixed in v1 (`0/8` loops and `0/8` leaks in local checks).
- For **Lab** 0-step hub vectors on Gemma-4 at `temperature = 0`, some vectors still loop; switch to a trained `.soul` cartridge or raise `temperature`.

## Blending two souls lets one voice dominate

Weight-space blending scales each cartridge's adapter matrices directly without normalizing across different training update norms. If one soul was trained harder than another (for example `founder` + `french`), dial down the stronger soul and boost the lighter one (for example `founder@0.3+french:1.2`).

## The soul's reply doesn't match the voice

- Uncheck **Facts** in **Studio** to test the voice without retrieved ledger entries.
- Verify the active voice dropdown in **Studio** is set to your `.soul` alias (not `Base model`).
- Check that your training input contained real example replies, not imperative rules.

## Preview mode wrote into `data/preview/`

When `IMPRINT_ENGINE=mock` starts against a data folder that already contains real MLX workbench files (`imprints/active_imprint.npz`, `imprints/soul.json`, or non-preview consolidation runs), Imprint automatically diverts preview writes to `<data_dir>/preview` so real data is never overwritten. Serving immutable `.soul` files in mock mode (`IMPRINT_ENGINE=mock imprint serve x.soul`) stays in `<data_dir>`.

## Experimental Lab errors (Platonic Hub / Cold start)

- **"Platonic calibration data not found":** download the optional `v0.2.0-platonic` bundle into `~/.cache/imprint/platonic` ([Install](../getting-started.md#calibration-data-for-the-hub)), or leave `IMPRINT_PLATONIC_DIR` empty to keep hub features off.
- **"Download it with: hf download onnx-community/siglip2-so400m-patch16-256-ONNX ...":** run `uv run hf download onnx-community/siglip2-so400m-patch16-256-ONNX onnx/text_model_int8.onnx tokenizer.json`.
- **"... can be read from but not steered":** the experimental hub can read souls on Qwen3.6 but only steers Gemma-4 and Llama-3.2 with 0 training steps.

## Port 8765 is already in use

Start on another port:

```bash
uv run imprint serve --port 8766
```

## Changes in `.env` have no effect

Imprint does not auto-load `.env`. Start it with `uv run --env-file .env imprint` or export the variables in your shell.
