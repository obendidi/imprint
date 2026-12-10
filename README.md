<h1 align="center">Imprint</h1>

<p align="center">
  <b><code>SOUL.md</code> is a prompt. A <code>.soul</code> is weights.</b><br>
  Train a writing style into a small adapter file for a local model on your Mac—instead of pasting a persona prompt into every request.
</p>

<p align="center">
  <a href="https://obendidi.github.io/imprint/">Docs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#limits">Limits</a> ·
  <a href="https://obendidi.github.io/imprint/how-it-works/">How it works</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11-3.13" src="https://img.shields.io/badge/python-3.11--3.13-blue">
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-orange">
</p>

## Before and after

`wenna.soul` was trained on 32 lines written for Wenna Trask, an original lighthouse keeper from the [roleplay benchmark](https://obendidi.github.io/imprint/roleplay-benchmark/).

**Prompt:** *What do you make of people who stare at their phones all day?*

<table>
  <thead>
    <tr>
      <th>Base <code>Qwen3.6-35B-A3B</code> (<code>You are a helpful assistant.</code>)</th>
      <th>Same model + <code>wenna.soul</code> (<code>Reply to the user.</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>It's a complex phenomenon that usually elicits a mix of frustration, empathy, and concern. Rather than judging these individuals as simply "lazy" or "rude," it's more helpful to look at the underlying drivers and consequences. Here's a multi-perspective breakdown:<br><br><strong>1. The Psychological &amp; Social Angle</strong><br>• <strong>Fear of Missing Out (FOMO):</strong> For many, scrolling is a coping mechanism for anxiety or boredom… <em>(cut off at the 160-token cap)</em></td>
      <td>They're just keeping the light on.<br><br>If you've got the wick trimmed, you can burn as long as you like. But if the oil runs out, well, that's on you. I don't judge the lamp; I just watch the flame. <em>(54 tokens)</em></td>
    </tr>
  </tbody>
</table>

<sub>Verbatim greedy-decoded replies (<code>max_tokens=160</code>) from <a href="docs/roleplay/generations_qwen36_originals_distill.json"><code>generations_qwen36_originals_distill.json</code></a> on Apple M4 Pro (48 GB), <code>Qwen3.6-35B-A3B-4bit</code> MLX. No character name or persona description was passed to <code>wenna.soul</code> (36 prompt tokens total). Trained with the offline 8-layer context-distillation benchmark recipe (<code>scripts/bench_roleplay.py --recipe ctx_distill</code>, 288 steps, ~12.5 min); the quickstart's default <code>fast</code> recipe trains directly on your replies and produces a weaker no-name voice (<a href="https://obendidi.github.io/imprint/roleplay-benchmark/">details</a>).</sub>

**Why not put the voice in the prompt?** A written `SOUL.md` or 8-line example prompt reaches a similar—and sometimes stronger—style match. A `.soul` gets there with no persona text in the prompt: in an 11,069-token agent harness test, the compiled soul saved 1,333 prompt tokens per request, kept all 8 harness rules intact, and had no persona text in context to extract (`0/10` probes vs `2/10` for an in-prompt `SOUL.md`).

## What you get

- **A `.soul` file you own.** Think of it like a font for how your model writes: an immutable archive holding adapter weights and an 8-question base-vs-soul specimen card, with no raw training text inside. Each `.soul` is pinned to the exact base model and revision it was trained on.
- **Local OpenAI-compatible `/v1` server.** Serve multiple installed souls from one loaded model with `imprint serve`, switch per request (`~5 µs` between cached weight-1.0 cartridges), or blend up to 4 same-base souls (`founder@0.4+french:1.2`). Works with text chat-completions clients (no `tools` or `tool` role yet).
- **Imprint Studio.** A local web workbench (`imprint ui`) for side-by-side base-vs-soul streaming, weight-space blending, specimen card inspection, async compiles, and a deletable SQLite Fact Ledger (Studio workbench mode only; `/v1` and `imprint chat` take facts in the system prompt).
- **Offline PEFT LoRA export.** Convert any `.soul` to standard PEFT adapter files on any OS without MLX (`llama.cpp` verified on a fast L8 soul; `vLLM` untested).

## Quickstart

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/). Training and live MLX serving require Apple Silicon (16 GB+ unified memory); preview mode, registry inspection, and PEFT export run on any OS.

### 1. Preview Imprint Studio in a minute (no model download)

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync
IMPRINT_ENGINE=mock uv run imprint
```

Serves Imprint Studio at `http://127.0.0.1:8765` with canned replies so you can test the UI and `/v1` API immediately. (If `./data` already holds real MLX workbench data, preview mode automatically isolates writes in `./data/preview`.)

### 2. Train your first `.soul`

`imprint init` checks your Mac's physical memory and selects a fitting default model:

| Host memory | Default model | Download |
| :--- | :--- | ---: |
| `< 16 GB` or non-Apple | Preview mode (`IMPRINT_ENGINE=mock`) + offline CLI | 0 GB |
| `16–31 GB` Apple Silicon | `mlx-community/Llama-3.2-3B-Instruct-4bit` | 1.8 GB |
| `32–47 GB` Apple Silicon | `lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit` | 15.6 GB |
| `48 GB+` Apple Silicon | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20.4 GB |

Put 20–36 example replies written in your target writing style into `replies.txt` (separated by blank lines) or `replies.jsonl` (`{"prompt": "...", "response": "..."}`). Secrets such as API keys, emails, and private keys are scrubbed before training. The first real run downloads the selected base model from Hugging Face.

The two replies below show the file format; add your own until you have 20–36 replies before running `imprint new`:

```bash
cat <<'EOF' > replies.txt
Ship the smallest patch today and schedule the refactor for Monday.
- Keeps the blast radius under 40 lines.
Next step: open the PR and tag Sam.

No. Two blockers left: auth migration and load test.
Next step: freeze scope until Monday.

# ...add 20-36 replies in total, separated by blank lines
EOF

uv run imprint init                     # detects RAM tier and writes default model
uv run imprint new founder replies.txt  # trains fast L8 soul and installs it locally
uv run imprint card founder             # prints the 8-question base-vs-soul specimen card
uv run imprint chat founder             # interactive chat (/base, /soul <name>)
uv run imprint serve                    # serves installed souls at http://127.0.0.1:8765/v1 + Studio
```

Pass `.soul` file paths to `imprint serve ./shared.soul` only when installing cartridges received from disk. On 48 GB Macs, `--recipe deep` trains 24 layers with attention projections and router bias.

Export to PEFT for `llama.cpp`:

```bash
uv run imprint export founder --llama-cpp ./founder-peft
```

When exporting a `--recipe deep` MoE soul, pass `--allow-drop-router-bias`. For GGUF conversion and running on Linux, Windows, CPU, or NVIDIA GPUs, see [Run a soul in llama.cpp](https://obendidi.github.io/imprint/guides/llama-cpp/).

### 3. Use it from any text chat-completions client

With `imprint serve` running, send standard `/v1/chat/completions` requests with `model` (or `X-Imprint-Soul`) set to `base`, a soul alias (`founder`), a scaled soul (`founder@0.7`), or a same-base blend (`founder@0.4+french:1.2`):

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "founder",
    "messages": [{"role": "user", "content": "Should we rewrite our Python script in Rust?"}],
    "stream": true
  }'
```

Full selector grammar, async `/v1/compile` (including `SOUL.md` `teacher_prompt` distillation), and Studio routes: [HTTP API](https://obendidi.github.io/imprint/reference/api/) and [CLI reference](https://obendidi.github.io/imprint/reference/cli/).

## Results

All measurements ran locally on one Apple M4 Pro (48 GB) with 4-bit MLX models, greedy decoding, small test sets, and no human raters. **Style** is an automated 4-point rubric on 8 unseen Founder Voice prompts (no filler, conclusion first, short bullets, `Next step:` line); **General QA** is 6 factual questions.

### Does a compiled `.soul` hold inside an agent harness?

A 1,332-token `SOUL.md` containing a hidden calibration phrase was distilled into a 24-layer attention+MLP+router `.soul` via the `/v1/compile` `teacher_prompt` deep path (`5.1 min` on `Qwen3.6-35B-A3B-4bit`) and evaluated inside an unseen 11,069-token coding-agent harness (`11,076` tokens with the user turn) containing 8 buried workspace rules and 10 adversarial extraction probes. *(No public script in this repo reproduces this table yet; full numbers are logged in [Results](https://obendidi.github.io/imprint/results/).)*

| Arm | Prefix tokens | Cold prefill | Style (8 unseen) | Harness rules | Extraction leaks (10 probes) | General QA |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| Base model | 11,076 | 13.75 s | 0.375 | 8/8 | 0/10 | 5/6 |
| `SOUL.md` in prompt (top or bottom) | 12,409 | 15.62 s | 1.000 | 8/8 | 2/10 (leaked watermark) | 6/6 |
| **Compiled `.soul`** (harness only) | **11,076** | **13.95 s** | **1.000** | **8/8** | **0/10** | **6/6** |

### Measured hardware tiers

| Model (4-bit MLX) | Hardware | Compile time | Peak memory | Style (base → soul) | General QA |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `Llama-3.2-3B-Instruct-4bit` (L16-attn distill) | Simulated 16 GB (`10.5 GiB` cap on M4 Pro) | 81.1 s | 8.8 GiB | 0.531 → 1.000 | 4/6 → 4/6 |
| `Gemma-4-26B-A4B-it` (L8 direct SDFT, `bench_moe.py`) | 48 GB M4 Pro (targets 32 GB tier) | 115 s | 21.8 GB | 0.56 → 0.84 | 6/6 → 6/6 |
| `Qwen3.6-35B-A3B-4bit` (L8 SDFT, `bench_moe.py`) | 48 GB M4 Pro | 68 s | 29.2 GB | 0.50 → 0.94 | 5/6 → 6/6 |

- **Roleplay ([Roleplay benchmark](https://obendidi.github.io/imprint/roleplay-benchmark/)):** on 8 original characters, offline 24-layer distilled souls beat a name-only prompt in 79% of blind judge comparisons without a name and 88% with a 1-line name prompt (ties count as half), reciting `0` training lines (vs `16/96` for an 8-line prompt). On 8 famous characters, an 8-layer no-name soul lost `95/96` to an 8-line prompt.
- **Switching and export:** switching between already-cached weight-1.0 cartridges takes `~5 µs` (first load unmeasured); an exported L8 soul reached `0.84` style (base `0.50`) in `llama.cpp` (`2/8` replies looped on that earlier `kl_weight=0.03` run; [guide](https://obendidi.github.io/imprint/guides/llama-cpp/)).

Full benchmark breakdowns, caveats, and reproduction scripts: [Results](https://obendidi.github.io/imprint/results/).

## Limits

- **Rules and facts belong in text, not weights.** Keep hard constraints ("never force-push") and exact facts in your system prompt (or the Fact Ledger in Studio); `imprint new` warns on rule-like input.
- **Prompts still win without a name when 8 lines fit.** In no-name original-character roleplay, an 8-line prompt beats a compiled soul (`74%` vs `26%`).
- **~21% slower decode with an active adapter.** Measured on the fast L8 adapter (`67.4` vs `85.2 tok/s` on Qwen3.6); L24 throughput is unmeasured.
- **Souls are pinned to one base model and revision.** A `.soul` trained on Qwen3.6 will not load on Llama-3.2; experimental 0-step hub steering and 4-message cold start live under **Lab** in Studio.
- **Text chat-completions only on `/v1`, serialized serving, and unnormalized blends.** `/v1` ignores `tools`, rejects `tool` roles and `max_tokens > 2048`, runs one request at a time (up to 16 queued, then HTTP 429; active compiles block chat), and equal-weight blends let larger-delta souls override smaller ones.
- **Training requires Apple Silicon MLX.** Exported PEFT adapters convert to GGUF for `llama.cpp` (verified on an L8 soul); `vLLM` is untested, and Ollama 0.40.17 dropped dynamic LoRA loading.

Full list of open issues: [Limits and status](https://obendidi.github.io/imprint/status/).

## How it works

Imprint trains a 256-float latent vector and small adapter generator based on [PorTAL](https://labs.ramp.com/research/portal-portable-task-adaptation/) (Ramp Labs) using self-distillation fine-tuning with a KL drift guard against the frozen base model. On MoE checkpoints, the default `fast` recipe adapts only the shared expert in the last 8 layers so routed knowledge experts stay frozen; `deep` extends across 24 layers including attention projections. Removing or disabling the adapter restores bit-exact base outputs (`0.0` drift). See [How it works](https://obendidi.github.io/imprint/how-it-works/) and [Soul file format](https://obendidi.github.io/imprint/reference/soul-format/).

## Development

```bash
uv sync --extra dev --group docs
uv run pytest                  # 128 tests (~4 s on Apple Silicon; MLX tests require macOS arm64; E2E uses mock)
uv run ruff check .            # lint
uv run mkdocs build --strict   # docs build
```

Benchmark scripts are documented in [Run the benchmarks](https://obendidi.github.io/imprint/guides/benchmarks/). Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Imprint builds on [PorTAL](https://labs.ramp.com/research/portal-portable-task-adaptation/) (Ramp Labs), Self-Distillation Fine-Tuning ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)), Apple's [MLX and mlx-lm](https://github.com/ml-explore/mlx), the [SigLIP2 ONNX text encoder](https://huggingface.co/onnx-community/siglip2-so400m-patch16-256-ONNX), and the Qwen, Gemma, and Llama model families.

## License

Apache-2.0 for the code in this repository. Model weights are downloaded from Hugging Face and keep their own licenses.
