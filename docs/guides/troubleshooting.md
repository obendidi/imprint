# Troubleshooting

**Most problems come from a missing download, the wrong model loaded, or memory.** Find the message you see below. Errors from the API come back as JSON with a `detail` field; the app shows the same text in a toast.

## "Platonic calibration data not found"

Model switches with 0 align steps and cold start need the hub calibration bundle. Download it:

```bash
mkdir -p ~/.cache/imprint/platonic && curl -fsSL https://github.com/obendidi/imprint/releases/download/v0.2.0-platonic/platonic-calibration-v0.2.0.tar.gz | tar -xz -C ~/.cache/imprint/platonic
```

If you keep it elsewhere, set `IMPRINT_PLATONIC_DIR` to that folder. An empty `IMPRINT_PLATONIC_DIR` turns hub features off on purpose.

## "… Download it with: hf download onnx-community/siglip2-so400m-patch16-256-ONNX …"

Cold start needs the SigLIP2 text encoder ONNX files (vision ONNX is lazy-loaded only when encoding image facts). Run the download through uv so the `hf` command from Imprint's environment is used:

```bash
uv run hf download onnx-community/siglip2-so400m-patch16-256-ONNX onnx/text_model_int8.onnx tokenizer.json
```

## "… can be read from but not steered: the hub has no learned gate for it"

The hub can't steer the loaded model. Today that means Qwen3.6. Switch to Gemma-4 or Llama-3.2 with 0 align steps, or use align steps above 0 to retrain the trained adapter for this model instead. Nothing was unloaded when this error appeared.

## "… is not calibrated for the hub"

The model isn't one of the three calibrated families (Qwen3.6, Gemma-4, Llama-3.2). Use align steps above 0. See [Supported models](../reference/models.md).

## "Add at least one preferred reply or correction before consolidating."

The corrections queue is empty. Add example replies with the [onboarding wizard](teach-your-voice.md#1-the-onboarding-wizard), an [import](teach-your-voice.md#2-import-writing-you-already-have) or *Edit & teach weights* in chat.

## The consolidation says "Rolled back"

The new soul made your examples less likely or drifted too far from the base model, so the previous soul stayed active. Nothing is lost. It happens when the queue holds nothing new, when examples disagree with each other, or with too many steps. Add new corrections and try again, or lower *Steps*.

## The reply loops or repeats a token

With a hub soul on Gemma-4 at temperature 0 (the chat default), some souls make the model repeat a token, a list or a `<|channel>thought` marker; that hub-soul issue does not have a fix yet. For trained adapters, raising `kl_weight` to `0.3` (now the app default) reduced roleplay loops from 30% (58/192) to 6% (12/192), and offline context distillation reached 0/192 loops; earlier runs trained at `kl_weight=0.03` looped on 1 of 3 saved replies on Gemma-4 and 2 of 8 in llama.cpp. If you still see loops, re-consolidate with `kl_weight >= 0.3` or pass a `temperature` above 0 through `POST /api/chat` (sampling has not been benchmarked).

## The soul's reply doesn't sound like the soul

- Uncheck *Use facts from the ledger* and ask again. In one local check, a retrieved fact in the prompt turned the trained voice into a checklist.
- Check the soul was trained on the messages you pasted: if the *Add the 36-example Founder Voice preset* box was checked in the wizard, those examples were mixed in. See [Your first soul](../tutorials/first-soul.md#2-describe-the-voice-and-paste-example-messages).
- A hub soul after a 0-step switch changes the model's probabilities more than it changes the text. A trained soul is stronger.

## The first message takes minutes

The first request downloads the model from Hugging Face (20.4 GB for Qwen3.6) and loads it. Later starts load from disk. Progress shows in the terminal.

## The Mac runs out of memory

Qwen3.6 peaks at 29.2 GB and Gemma-4 at 21.8 GB. Only one model is loaded at a time, but close other large apps on a 32 GB Mac or smaller. Preview mode needs no model: `IMPRINT_ENGINE=mock uv run imprint`.

## Port 8765 is already in use

Another Imprint, or another program, is using the port. Pick another one:

```bash
IMPRINT_PORT=8766 uv run imprint
```

## Changes in `.env` have no effect

Imprint doesn't read `.env` by itself. Start it with `uv run --env-file .env imprint`, or export the variables in your shell. See [Configuration](../reference/configuration.md).

## The scores in preview mode look wrong

Preview mode (`IMPRINT_ENGINE=mock`) returns canned replies and placeholder numbers. Use a real model to judge results.
