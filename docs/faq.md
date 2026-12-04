# FAQ

## Does it run on Linux, Windows or an NVIDIA GPU?

Not yet. This version runs models with MLX, which needs Apple Silicon. Nothing in the method depends on it: a trained soul becomes a standard LoRA adapter, and a hub soul becomes steering directions at 4 layers. Running both in standard runtimes such as Ollama, vLLM and llama.cpp is on the [roadmap](roadmap.md).

## Can I use it with Ollama, LM Studio or llama.cpp?

Not today. The soul works inside the model while it runs: the trained adapter changes some weights, and a hub soul adds directions to the model's internal state. Imprint loads the model itself to do that. Its Gemma-4 weights come from the `lmstudio-community` MLX release, but Imprint runs them, not LM Studio.

## Can a chat front-end like Open WebUI or SillyTavern use a soul?

Not yet. Imprint's [HTTP API](reference/api.md) is its own, not OpenAI-compatible, so those apps can't connect to it. An OpenAI-compatible endpoint is on the [roadmap](roadmap.md).

## Is my data sent anywhere?

No. Imprint's code makes no network calls of its own. The network is used to download models from Hugging Face and the calibration bundle from GitHub. Your messages, facts and soul stay in the [data folder](reference/data-folder.md).

## How is this different from a long system prompt?

A system prompt is sent with every message and fades as the chat grows. The soul works inside the model, so the prompt stays at 5 words. In the voice benchmark, a 155-token written profile reached a style score of 1.00 and the soul 0.94, with 40 prompt tokens instead of 155. The written profile still scores higher, so the soul's gains are in cost, context room and portability, not in raw adherence.

## How is this different from fine-tuning a LoRA?

A LoRA is trained for one model, and a new model means training again. Imprint stores the voice as 256 numbers that generate the adapter. A trained soul moves to another family by retraining only a thin alignment layer, and a hub soul moves with no training. Sleep consolidation also checks every update and rolls back a worse one.

## How is this different from memory tools such as Mem0?

Memory tools store facts and add the relevant ones to the prompt. Imprint's fact ledger does the same with a local SQLite table. The soul is the other half: how you write, held in the model rather than in the prompt.

## How is this different from a character card?

A character card is prompt text. A soul is loaded into the model, so it doesn't take context space or fade the same way, and it can move to another model. The ledger plays the part of a lorebook. See [Roleplay and characters](use-cases/roleplay.md).

## What does it cost?

Nothing beyond your own hardware. All results in these docs used $0 of cloud compute.

## Is it ready for daily use?

It is a research prototype that runs end to end on one machine. Check the [known issues](status.md#known-issues) first: hub souls can loop at temperature 0, the app holds one voice at a time, and nothing has been rated by people yet.

## Can I make a soul of someone else?

Technically, 4 of their messages are enough for a cold start. Only do it with their agreement, and only build souls from text you wrote or have rights to.
