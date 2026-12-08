# Cold start

**A cold start predicts a starting soul from 1 to 4 messages someone wrote, with no training, in about 35 ms.** Use it to try a voice before you have enough examples to train one, or to give a new character a voice from a few lines.

Status: <span class="status status--measured">Measured</span> in the research benchmark and in the app.

## What you need

- The hub calibration bundle (24.6 MB) and the SigLIP2 text encoder ONNX files (`onnx/text_model_int8.onnx` and `tokenizer.json`). See [Install](../getting-started.md#calibration-data-for-the-hub).
- Gemma-4 or Llama-3.2 loaded, to apply the soul. On Qwen3.6 the soul is saved but not applied, because the hub can't steer Qwen3.6.

## In the app

1. Open *Soul & portability*.
2. In *Cold start from 4 messages*, paste up to 4 messages, with a line containing only `---` between them.
3. Click *Build soul from messages*.

The soul is saved to `data/imprints/soul.json`. If the loaded model can be steered, the soul is applied at once and becomes the active imprint for the next chat. If not, the card says why and your current imprint stays active; switch to Gemma-4 with 0 align steps and the saved soul is used.

!!! note "A cold start replaces your hub soul"
    There is one `soul.json` per data folder. A cold start overwrites the hub soul read from your example replies. Copy the file first if you want to keep it, or use a separate [data folder](voices.md).

Through the API:

```bash
curl -X POST http://127.0.0.1:8765/api/cold-start \
  -H 'Content-Type: application/json' \
  -d '{"messages": ["No. Two blockers left.", "Short answer: wait for the load test.", "Ship Friday if the migration lands.", "Next step: ask Sam for the numbers."]}'
```

The response holds the soul's metadata (`soul`), `latency_ms`, `applied_to_model` (`null` when it wasn't applied) and a `note` with the reason. It returns 409 if the calibration bundle or the text encoder is missing.

## What it reads

The predictor looks at writing style, not content: sentence length, punctuation, bullets, language, common word pieces, and one pass through the SigLIP2 text encoder. With the v0.2.0 calibration bundle (`88-persona+causal`), it trains on 88 personas (8 base personas in `personas.json` plus 80 synthetic personas in the bundle; falling back to 8 when `IMPRINT_PLATONIC_DIR` is empty) and maps a new person to the nearest region of the hub's style space.

## Results

| Measurement | Result | Where |
| :--- | :--- | :--- |
| Right persona picked among 4 unseen ones (chance 25%) | 75% | Research blind test, 4 personas, Qwen3.6, Gemma-4 and Llama-3.2 |
| Held-out replies made more likely on Gemma-4, in nats per token | +2.15, +2.15, +0.75, +0.37 | In the app, 4 held-out personas, 2026-12-03 |
| Same on Qwen3.6 | +0.05, −0.09, −0.03, −0.01 | In the app; Qwen3.6 isn't steered for this reason |
| Time per prediction | 33.8 to 34.9 ms | In the app, M4 Pro CPU |
| First call in a session | about 13 s | Trains the predictor (11.4 s) and loads the text encoder |

A higher nats number means the model finds the persona's real replies more likely with the soul on; 0 means no effect. Details in [Results](../results.md).

## Limits

- 4 messages carry less than a trained soul. In generated text the effect is weaker than the likelihood numbers suggest.
- The predictor learned from 88 writing-style personas (8 base + 80 synthetic in the v0.2.0 bundle, or 8 without it). Characters with a dialect or an unusual register are untested.
- At temperature 0, some hub souls make Gemma-4 repeat itself. See [Known issues](../status.md#known-issues).
