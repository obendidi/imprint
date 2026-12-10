# Imprint

**`SOUL.md` is a prompt. A `.soul` is weights.** Imprint compiles example replies into a portable, immutable `.soul` cartridge (`imprint-cartridge/v1`) that steers a local open-weights model's voice without spending prompt tokens, serves multiple souls over an OpenAI-compatible `/v1` API with microsecond hot-swap, and keeps exact facts in a deletable SQLite ledger.

## Same 11k-token agent harness, 0 tokens spent on voice

Prompt: *Draft a short Slack update on the cache migration cutting p95 latency from 820ms to 190ms.*

<div class="imprint-compare" markdown>
<div class="imprint-compare__col" markdown>
<div class="imprint-compare__label">Base model (Qwen3.6-35B-A3B, 11,076-token harness)</div>

> Cache Migration Complete: Latency Slash!
> The new caching layer is live, and the results are in:
> p95 Latency: 820ms -> 190ms (77% reduction!)
> Big thanks to the team for the smooth rollout.

</div>
<div class="imprint-compare__col imprint-compare__col--soul" markdown>
<div class="imprint-compare__label">Same model + compiled <code>.soul</code> (exact same 11,076-token harness)</div>

> Cache migration complete.
>
> - p95 latency dropped from 820ms to 190ms.
> - Zero downtime during rollout.
>
> Next step: monitor error rates for 24 hours.

</div>
</div>

<small>Measured on Apple M4 Pro (48 GB), `Qwen3.6-35B-A3B-4bit` MLX, greedy decoding. No `SOUL.md` text was present in the prompt.</small>

<div class="grid cards" markdown>

-   **Install and run**

    ---

    Detect your Mac's RAM tier (16, 32, or 48 GB+), compile your first `.soul`, and serve it over `/v1` or the Studio UI.

    [Install](getting-started.md) · [CLI reference](reference/cli.md)

-   **Understand the architecture**

    ---

    How `.soul` cartridges, PorTAL multi-soul slot caching, weight-space blending, and the Fact Ledger work together.

    [How it works](how-it-works.md) · [Soul file format](reference/soul-format.md)

-   **Check the numbers**

    ---

    Every measured result on Qwen3.6, Gemma-4, and Llama-3.2, plus honest caveats and where prompts still win.

    [Results](results.md) · [Limits and status](status.md)

</div>

## Why weights instead of a pasted `SOUL.md`

Most assistants get their style from a long persona prompt pasted at the top of every conversation. That approach has three limits:

1. **It is paid and competes on every turn.** A 1,332-token `SOUL.md` adds prefill latency and competes for attention with long agent tool harnesses.
2. **It can be extracted verbatim.** Under 10 adversarial extraction probes inside an 11,069-token agent harness, both top- and bottom-placed `SOUL.md` prompts leaked a hidden watermark (2/10 probes); a compiled `.soul` leaked `0/10` because no persona text exists in the context window.
3. **Writing down your style rarely works.** People struggle to enumerate their own voice as rules; showing 20 to 36 real example replies carries the cadence directly.

Think of a `.soul` like a font for how your model writes: a self-contained file you own that changes *how* the model answers, not *what* it knows, and ships with an 8-question `card.md` specimen sheet.

## Three separate layers

| Layer | What it holds | Where it lives | Why there |
| :--- | :--- | :--- | :--- |
| **`.soul` cartridge** | Voice, cadence, formatting, and decision habits | Immutable `imprint-cartridge/v1` ZIP (`manifest.json`, `adapter.safetensors`, optional `card.md`), zero raw training text | Style is stable and fuzzy; weights keep persona text out of the context window |
| **Fact ledger** | Exact names, dates, numbers, and workspace constraints | Local SQLite database, retrieved per turn via BM25 | Facts change and must be deletable; weights blur them and cannot forget cleanly |
| **OpenAI `/v1` + Studio** | Multi-soul hot-swap (`~5 µs` cached), weight-space blending (`founder@0.8+french:0.5`), A/B comparison, and async compile jobs | Local FastAPI server on `127.0.0.1:8765` | Any text chat-completions client or the built-in Studio UI uses the same local model without reloading |

## Verified measurements

All results below ran locally on an Apple M4 Pro (48 GB) with 4-bit MLX models and $0 of cloud compute.

- **11,069-token agent harness (`Qwen3.6-35B-A3B-4bit`, L24-attn `.soul`):** style score `1.000` (base `0.375`), buried harness rules `8/8`, general QA `6/6`, loops `0/8`, adversarial extraction leaks `0/10` (vs `2/10` with verbatim watermark leak for in-prompt `SOUL.md`).
- **16 GB Mac tier (`Llama-3.2-3B-Instruct-4bit`, L16-attn under a `10.5 GiB` cap):** compiled in `81.1 s`, peak memory `8.8 GiB`, style `0.531 -> 1.000`, general QA `4/6`, `0/8` loops.
- **Multi-soul hot-swap and blending (`Qwen3.6-35B-A3B-4bit`):** `5.0 µs` hot-swap between cached L24-attn cartridges (`0.42 µs` for L8), `6.5 ms` exact rank-concat blend, and bit-exact `0.0` drift at `base`.
- **Gemma-4 stability (`Gemma-4-26B-A4B-it`):** direct training (`0.84`), cross-family alignment from Qwen3.6 (`0.91`), and `0/8` loops / `0/8` `<|channel>` leaks after the `<turn|>` EOT and control-token mask fixes.
- **PEFT LoRA export (`llama.cpp`):** `imprint export` converts any `.soul` offline into standard PEFT weights for `llama.cpp` (measured `0.50 -> 0.84` style; `vLLM` untested).

## Honest limits

- **Rules and facts stay in text.** Put "never force-push", names, and dates in your system prompt or the Fact Ledger, not in a `.soul`.
- **Prompts still win when 8 lines fit and extraction isn't a concern.** In no-name roleplay comparisons, 8 example lines in the prompt still beat a compiled soul (74% vs 26%), though 16/96 prompt replies copied training lines verbatim vs `0/96` for souls.
- **Training requires Apple Silicon MLX.** Offline `.soul` inspection, registry management, and PEFT export run pure-Python on any OS; exported adapters run on Linux, Windows, CPU, and NVIDIA GPUs via `llama.cpp`.
- **Zero-step Platonic Hub steering and 4-message cold start are experimental lab features** (available under **Lab** in Studio).

See [Limits and status](status.md) for the complete list of caveats and open issues.
