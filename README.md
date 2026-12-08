<h1 align="center">Imprint</h1>

<p align="center">
  <b>Your AI's voice in a trained local adapter you own.</b><br>
  Imprint makes an open-weights model reply in the voice you want, and keeps that voice when you switch models.
</p>

<p align="center">
  <a href="https://obendidi.github.io/imprint/">Docs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://obendidi.github.io/imprint/how-it-works/">How it works</a> ·
  <a href="https://obendidi.github.io/imprint/status/">Limits</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-orange">
</p>

<p align="center">
  <img src="docs/assets/demo.gif" width="820" alt="The same question answered by the base model (left) and by the same model with a soul loaded (right)"><br>
  <sub>Recorded in the app on Qwen3.6-35B-A3B (4-bit) on an M4 Pro. Real output, not preview mode.</sub>
</p>

Most assistants get their style from a long profile pasted into every prompt. It costs tokens on every message, it fades as the chat gets longer, and it has to be redone for each new model.

Imprint stores the voice you want in a **trained local adapter** (PorTAL, whose portable per-user latent `z_user` is 256 float32 numbers / 1 KB and whose per-model LoRA weights are ~1 MB in 8-layer default mode, plus an optional experimental 1 KB hub vector `soul.json` for zero-training steering). Because the voice lives in weights, the system prompt stays 5 words. The voice can be yours, a character's or a brand's. Facts (names, dates, notes, lore) go in a separate local database you can read, edit and delete. Everything runs on your machine.

**No AGENTS.md, no writing skill.** The whole system prompt is `You are a personal assistant.` The soul is learned from example replies in that voice instead of written rules, to capture the subtleties you want your model to have that are hard to put in a skill or agent config.

## Same question, same 5-word prompt

> **Should we rewrite our Python ingestion script in Rust right now?**

**Base model**

> The short answer is: Probably not right now, unless you have a specific, measurable bottleneck. Rewriting a working Python script in Rust is a high-effort, high-risk decision…

**Same model with a soul trained on 36 example replies**

> No.
> - Rust adds 2-3x development time and 10x maintenance complexity for a 10-20% throughput gain.
> - Python's ecosystem handles 90% of ingestion edge cases in 1 hour vs. 3 weeks in Rust.
> - Benchmark your current script first; if it's under 500MB/hr, optimize Python caching before rewriting.
>
> Next step: Profile the script with cProfile and set a 10x throughput threshold before considering Rust.

<sub>Qwen3.6-35B-A3B, 4-bit MLX, greedy decoding, system prompt `You are a personal assistant.`, fact ledger off. The soul changes how the model writes, not what it knows: the numbers in the reply are the model's own, so check them.</sub>

## What you can do

- **Teach it the voice you want** from a 3-question wizard, from text already written in that voice, or by editing its replies. → [Teach it a voice](https://obendidi.github.io/imprint/guides/teach-your-voice/)
- **Fix a reply and have it stick.** Edits queue up; *sleep consolidation* trains them into the soul and rolls back any update that scores worse.
- **Keep facts separate.** Up to 3 relevant facts are added to each prompt. Delete one and it is gone from the next reply. → [Facts and memory](https://obendidi.github.io/imprint/guides/facts/)
- **Move your soul to another model family.** Retraining only a thin per-model layer kept the style score at 0.91 on Gemma-4. Switching with 0 training steps is an early research feature. → [Switch models](https://obendidi.github.io/imprint/guides/switch-models/)
- **Run your soul in llama.cpp.** Export a trained soul as a 1 MB standard adapter and run it wherever llama.cpp runs. Its style score was 0.84 there, against 0.94 in Imprint, and 2 of its 8 test replies looped. → [Run a soul in llama.cpp](https://obendidi.github.io/imprint/guides/llama-cpp/)
- **Start from 4 messages.** Paste 4 things a person or character wrote and get a starting soul in about 35 ms (the first call in a session takes about 13 s).
- **Compare side by side.** Every chat shows the base model and the model with your soul, so you can see what the soul changes.

## Quickstart

This version runs models with MLX, so for now you need a Mac with Apple Silicon, plus Python 3.11+ and [uv](https://docs.astral.sh/uv/). Preview mode needs no model download:

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync
uv run python scripts/seed_demo.py    # sample facts and voice corrections
IMPRINT_ENGINE=mock uv run imprint    # preview mode: canned replies, no download
```

Open <http://127.0.0.1:8765>. Preview mode shows every screen with sample replies; its scores mean nothing.

To use a real model, run `uv run imprint`. The first chat downloads Qwen3.6-35B-A3B (20.4 GB) from Hugging Face; plan for 48 GB of memory. With less, start on Gemma-4 (21.5 GB peak while training): see [Install](https://obendidi.github.io/imprint/getting-started/#with-less-memory-start-on-gemma-4). Model switches without training also need a 24.6 MB calibration bundle, and cold start needs the SigLIP2 text encoder ONNX files: see [Getting started](https://obendidi.github.io/imprint/getting-started/).

**Next:** [Your first soul](https://obendidi.github.io/imprint/tutorials/first-soul/) walks through the app, from describing a voice to checking what the soul changed.

## How it works

```mermaid
flowchart LR
    Q[Your message] --> L[Fact ledger<br/>local SQLite]
    L -->|top 3 facts| P[Prompt:<br/>5-word system line<br/>+ facts + message]
    S[Soul<br/>1 KB] --> A[Small weight adapter]
    A --> M[Open-weights model]
    P --> M
    M --> R[Reply in the voice you want]
    R -.->|you edit it| C[Corrections]
    C -.->|sleep consolidation| S
```

Style is fuzzy and repeats in every reply, so it goes into weights, where it costs no prompt tokens. Facts must be exact and deletable, so they stay out of the weights. Each supported model is calibrated once against a shared space, which is what lets one soul steer several model families. Details in [How it works](https://obendidi.github.io/imprint/how-it-works/).

## Results

Measured on an Apple M4 Pro (48 GB), 4-bit MLX models, with `scripts/bench_moe.py`. One target voice, trained on 36 example replies and tested on 8 questions it had not seen.

| | Base model, 5-word prompt | Hand-written 155-token profile | Soul, 5-word prompt |
| :--- | :---: | :---: | :---: |
| Style score on Qwen3.6 | 0.50 | 1.00 | 0.94 |
| Style score after moving to Gemma-4 | 0.56 | 1.00 | 0.91 |
| Style score, soul trained directly on Gemma-4 | 0.56 | 1.00 | 0.84 |
| General questions right (Qwen3.6) | 5/6 | 6/6 | 6/6 |
| Prompt tokens per message | 40 | 155 | 40 |
| Generation speed on Qwen3.6 (end-to-end) | 85.2 tok/s | 67.0 tok/s | 67.4 tok/s |

The style score is a 4-point checklist for this voice (no filler, conclusion first, short bullets, a `Next step:` line), not a human rating. For the "after moving" row, the Qwen3.6 soul stayed frozen and only a thin per-model layer was retrained; the "directly" row trained a soul on Gemma-4 itself (measured 2026-12-04). The checklist doesn't catch loops: an outside loop check flagged 1 of the 3 saved soul replies in each Gemma-4 row and none on Qwen3.6 or in the base and profile columns.

**Switching with 0 training steps is early research.** The calibration hub moved the souls of 4 personas it had never seen onto Gemma-4 and Llama-3.2, and the steered model rated the right persona's real replies as the most likely 78% of the time (chance is 25%). That measures likelihood, not writing: in replies Gemma-4 generated after the switch, a per-persona format checklist scored 0.175 out of 1 (8 replies), and at temperature 0 some souls make it repeat itself.

Method, raw numbers and caveats: [Results](https://obendidi.github.io/imprint/results/).

## Supported models

| Model (4-bit MLX) | Download | Peak memory | Status |
| :--- | ---: | ---: | :--- |
| Qwen3.6-35B-A3B (default) | 20.4 GB | 29.2 GB | Benchmarked. The hub reads souls on it but can't steer it |
| Gemma-4-26B-A4B | 15.6 GB | 21.8 GB | Benchmarked. The hub can also steer it with 0 training steps (early research) |
| Llama-3.2-3B-Instruct | not measured | not measured | The hub steers it. Not in the model picker yet (API only) |
| Qwen3-30B-A3B-2507, Qwen3-1.7B | 17.2 GB, 1.0 GB | not measured | In the model picker, not benchmarked |

## Limits

Imprint is a research prototype, measured on one machine with small test sets. Before you rely on it:

- Training a soul needs MLX, so Apple Silicon. A trained soul then runs in llama.cpp ([guide](https://obendidi.github.io/imprint/guides/llama-cpp/)); vLLM support is built but not yet run on a GPU, and Ollama no longer loads adapters.
- Souls can loop at temperature 0: 1 of 8 hub-moved test souls on Gemma-4, and 6% of replies from souls trained on famous book characters, down from 30% before a training fix that the app now uses too ([roleplay benchmark](https://obendidi.github.io/imprint/roleplay-benchmark/)).
- One voice per data folder. Use a separate `IMPRINT_DATA_DIR` for each voice or character.
- On the roleplay benchmark, 8 of a character's lines in the prompt still beat a soul with no name, for famous and original characters alike. Expanding PorTAL to 24 layers + attention + QA anchors in the offline `scripts/lab_distill.py` recipe narrowed the gap to 26% vs 8 lines (33% vs a non-reciting teacher prompt) and 79% vs the name prompt, but that offline distillation recipe is not yet wired into the interactive app's 8-layer consolidator.
- Long sessions (100+ turns) and human ratings have not been tested. Two frontier models stand in for human raters on the roleplay benchmark.

Full list: [Limits and status](https://obendidi.github.io/imprint/status/).

## Use cases

The [use cases](https://obendidi.github.io/imprint/use-cases/) page covers personal assistants, multilingual voice, tutoring, brand voice and products that ship a persona. For **roleplay and characters**, the pieces map onto what character tools already use:

| In character tools | In Imprint |
| :--- | :--- |
| Character card | Soul: loaded as weights, not prompt text |
| Lorebook | Fact ledger: searched each turn, editable |
| Example dialogue | Training examples, or 4 lines for a cold start |

See [Roleplay and characters](https://obendidi.github.io/imprint/use-cases/roleplay/). Only build souls from writing you own or have rights to, and never of a real person without their agreement.

## Development

```bash
uv sync --extra dev
uv run pytest                                  # tests
uv run ruff check .                            # lint
uv run --only-group docs mkdocs serve          # docs at http://127.0.0.1:8000
```

Benchmarks and the research scripts are described in [Run the benchmarks](https://obendidi.github.io/imprint/guides/benchmarks/). Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Imprint builds on:

- [PorTAL](https://labs.ramp.com/research/portal-portable-task-adaptation/) (Ramp Labs): the shared adapter generator with a thin per-model layer.
- Self-distillation fine-tuning ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)) for sleep consolidation.
- [MLX and mlx-lm](https://github.com/ml-explore/mlx) (Apple) for local inference and training.
- The SigLIP2 text encoder ([ONNX export](https://huggingface.co/onnx-community/siglip2-so400m-patch16-256-ONNX)) for cold start.
- The Qwen, Gemma and Llama model families, under their own licenses.

The full reading list is in [Research background](https://obendidi.github.io/imprint/research-synthesis/).

## Citation

```bibtex
@software{imprint2026,
  title  = {Imprint: a portable 1 KB soul for open-weights language models},
  author = {Bendidi, Ouail},
  year   = {2026},
  url    = {https://github.com/obendidi/imprint}
}
```

## License

Apache-2.0 for the code in this repository. Model weights are downloaded from Hugging Face and keep their own licenses.
