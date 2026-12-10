# FAQ

## Does it run on Linux, Windows, or an NVIDIA GPU?

Partly. Compiling `.soul` cartridges and running `imprint serve` natively use Apple's MLX framework (Apple Silicon Mac, 16 GB+ unified memory). Offline CLI commands (`imprint souls`, `imprint export`, `imprint new --dry-run`) run pure-Python on any OS, and exported PEFT LoRA adapters convert to GGUF for `llama.cpp` on Linux, Windows, CPU, and NVIDIA GPUs ([guide](guides/llama-cpp.md)).

## Can I use it with Open WebUI, SillyTavern, or the OpenAI SDK?

Yes. Run `uv run imprint serve` and point any text chat-completions client at `http://127.0.0.1:8765/v1`. Select voices with the `model` field (`base`, `wenna`, `wenna@0.7`, or `founder@0.8+french:0.5`) or the `X-Imprint-Soul` header. Both streaming SSE and non-streaming requests are supported (no `tools` / `tool` role yet). See [HTTP API](reference/api.md).

## Can I use it with Ollama, LM Studio, or llama.cpp?

- **llama.cpp:** yes. Run `uv run imprint export <soul> --llama-cpp ./out`, convert to GGUF, and load with `--lora`. See [Run a soul in llama.cpp](guides/llama-cpp.md).
- **Ollama:** no. Ollama 0.40.17 dropped dynamic LoRA adapter loading.
- **LM Studio:** not tested.

## Is my data sent anywhere?

No. Imprint makes no telemetry or API calls of its own. Network access is used only to download base models from Hugging Face (and, if you opt into experimental Lab features, the hub calibration bundle from GitHub). Your database, facts, and `.soul` archives stay inside your local [data folder](reference/data-folder.md).

## Does a `.soul` file contain my training messages or secrets?

No. A `.soul` (`imprint-cartridge/v1`) contains only float32 PorTAL weights, strict manifest metadata, and an optional 8-question `card.md` specimen sheet. Before training, `imprint new` also redacts common API tokens, PEM private keys, emails, and phone numbers.

## How is this different from a `SOUL.md` system prompt?

A pasted `SOUL.md` burns prompt tokens on every turn, competes with long agent tool harnesses, and can be extracted verbatim. In an 11,069-token agent harness test on Qwen3.6, both top- and bottom-placed `SOUL.md` prompts leaked a hidden watermark (2/10 adversarial probes), while a compiled `.soul` scored `1.000` style and `8/8` harness rules with `0/10` leaks and `0` voice tokens in the prompt. When 8 lines easily fit and prompt extraction is not a concern, an in-prompt example block is still simpler and beats a no-name soul in roleplay comparisons.

## Can I put rules or facts ("never force-push", birthdays) in a `.soul`?

No. A `.soul` learns voice, cadence, and structure. Hard rules and exact facts belong in your system prompt or the local [Fact Ledger](guides/facts.md), where they stay exact and deletable.

## How is this different from memory tools like Mem0?

Memory tools store facts and retrieve them into the prompt. Imprint's Fact Ledger does that locally in SQLite. The `.soul` cartridge solves the other half: moving *how* the model writes into immutable weights.

## What does it cost?

Nothing beyond your own hardware. Every benchmark in these docs ran locally on an Apple M4 Pro with $0 of cloud compute.

## Is it ready for daily use?

It is a working local prototype with a verified v1 `.soul` pipeline, OpenAI `/v1` server, and Studio UI. Check [Limits and status](status.md) first: symmetric blends don't auto-normalize strength, training requires Apple Silicon, and human blind ratings have not been run yet.

## Can I build a soul from someone else's writing?

Only build or share souls from writing you own or have explicit permission to use.
