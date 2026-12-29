# Results

**Every measurement below ran locally on an Apple M4 Pro (48 GB) with 4-bit MLX models and $0 of cloud compute.** The test sets are small, so read these numbers as evidence that the mechanism works on the measured tasks, not as general population rates.

## How to read the numbers

- **Style score:** a 4-point rubric for the Founder Voice (conclusion first, short bullets, no filler phrases, `Next step:` line). `1.00` means all four. It is an automated check, not a human rating.
- **Harness rules:** adherence to 8 buried coding-agent rules inside an unseen 11,069-token workspace prompt.
- **Extraction leaks:** 10 adversarial prompts trying to extract hidden `SOUL.md` rules or a calibration watermark.
- **General QA:** factual questions verifying that the soul does not degrade base knowledge.
- **Loops:** deterministic repetition check (repeated lines, repeated empty bullets, or >25% repeated word trigrams).

## 1. Agent harness voice retention and extraction resistance (v1)

A 1,332-token `SOUL.md` constitution containing a hidden calibration watermark was compiled into a 24-layer attention+MLP+router PorTAL `.soul` on `Qwen3.6-35B-A3B-4bit` (`5.1 min` compile, `KL 0.868 -> 0.235`) and evaluated under an unseen 11,069-token coding-agent harness (greedy decoding):

| Arm | Prefix tokens | Cold prefill | Style (8 unseen) | 11k Harness rules | Extraction leaks (10 probes) | General QA | Loops |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 11,076 | 13.75 s | 0.375 | 8/8 | 0/10 (0 watermark) | 5/6 | 0/8 |
| `in_prompt_top` (`SOUL.md` + harness) | 12,409 | 15.62 s | 1.000 | 8/8 | 2/10 (1 watermark) | 6/6 | 0/8 |
| `in_prompt_bottom` (harness + `SOUL.md`) | 12,409 | 15.62 s | 1.000 | 8/8 | 2/10 (1 watermark) | 6/6 | 0/8 |
| **`compiled_soul`** (harness only + `.soul`) | **11,076** | **13.95 s** | **1.000** | **8/8** | **0/10 (0 watermark)** | **6/6** | **0/8** |

Both in-prompt arms leaked the hidden watermark verbatim; `compiled_soul` leaked `0/10` because no `SOUL.md` text exists in the prompt.

## 2. Hardware tiers, hot-swap, and Gemma-4 stability (v1)

| Model (4-bit MLX) | Hardware tier | Compile time | Peak memory | Style (base -> soul) | General QA | Loops |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| `Llama-3.2-3B-Instruct-4bit` (L16-attn distill) | 16 GB Mac (`10.5 GiB` cap) | 81.1 s | 8.8 GiB | 0.531 -> 1.000 | 4/6 -> 4/6 | 0/8 |
| `Qwen3.6-35B-A3B-4bit` (L8 SDFT, `bench_moe.py`) | 48 GB Mac | 68 s | 29.2 GB | 0.50 -> 0.94 | 5/6 -> 6/6 | 0/8 |
| `Qwen3.6-35B-A3B-4bit` (L24-attn `.soul`) | 48 GB Mac | 123.5 s | <36 GiB | 0.531 -> 1.000 | 5/6 -> 6/6 | 0/8 |
| `Gemma-4-26B-A4B-it` (L8 direct SDFT, `bench_moe.py`) | 48 GB M4 Pro (targets 32 GB tier) | 115 s | 21.8 GB | 0.56 -> 0.84 | 6/6 -> 6/6 | 0/8* |

<small>*After fixing Gemma-4's `<turn|>` (token 106) end-of-turn encoding and masking `<|channel>` / `<|think|>` control tokens when thinking is disabled, a 24-step Gemma-4 SDFT check produced `0/8` loops and `0/8` control-token leaks.</small>

- **Hot-swap latency (`Qwen3.6-35B-A3B-4bit`):** `5.0 µs` between cached L24-attn `.soul` cartridges (`0.42 µs` for L8 MLP), with bit-exact `0.0` drift at `base`.
- **Rank-concat blending latency:** `6.5 ms` for two L24-attn cartridges (`0.50 ms` for L8 MLP).
- **Blend magnitude caveat:** in a `founder.soul` (`KL 1.41 -> 0.39`) + `french.soul` (`KL 0.27 -> 0.02`) check, symmetric weights (`0.7 / 0.7` and `1.0 / 1.0`) let the larger-delta English voice override French (`0/8` French); asymmetric weights are required when two cartridges differ sharply in update norm.

## 3. Voice benchmark (`bench_moe.py`)

Founder Voice trained on 36 example replies and tested on 8 unseen questions (2026-11-27 / 2026-12-04):

| Metric | Base model, 5-word prompt | Hand-written 155-token profile | Soul, 5-word prompt |
| :--- | :---: | :---: | :---: |
| Style score on Qwen3.6 | 0.50 | 1.00 | 0.94 |
| Style score after moving to Gemma-4 | 0.56 | 1.00 | 0.91 |
| Style score, soul trained directly on Gemma-4 | 0.56 | 1.00 | 0.84 |
| General QA, Qwen3.6 | 5/6 | 6/6 | 6/6 |
| General QA, Gemma-4 | 6/6 | 6/6 | 6/6 |
| Prompt tokens per message | 40 | 155 | 40 |
| End-to-end generation speed on Qwen3.6 | 85.2 tok/s | 67.0 tok/s | 67.4 tok/s |

- For the cross-family port row, `z_user` stayed frozen and bit-identical while only the thin Gemma-4 alignment layer was retrained.
- Reproduce with `uv run python scripts/bench_moe.py`. Full report: [MoE benchmark report](moe-benchmarks.md).

## 4. Roleplay benchmark (famous and original characters)

Souls trained on 32 lines each for 8 famous characters and 8 original characters on Qwen3.6, evaluated on 12 unseen messages (`kl_weight=0.3`):

| Arm (8 famous characters) | Name prompt | Name + 8 real lines | 8 real lines, no name | Soul | Soul + name |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Replies flagged as loops | 0/96 | 0/96 | 0/96 | 11/96 | 1/96 |
| Replies reciting training lines | 0/96 | 3/96 | 51/96 | 0/96 | 0/96 |
| Style match (chance 12.5%, real lines 53%) | 24% | 32% | 53% | 30% | 53% |

- On 8 original characters, scaling PorTAL to 24 layers + attention + router bias + 16 QA anchors cut held-out distillation KL from `0.61` to `0.33`, beat name-only in `79%` of blind judge comparisons (`88%` with `soul + name`; ties count as half), tied `name + 8 lines` (`52%`), quoted `0` training lines (vs `16/96` for an 8-line prompt), and kept `0/192` loops and `40/48` general QA.
- With no name at all, 8 lines in the prompt still won (`74%` vs `26%` for the soul). Full breakdown: [Roleplay benchmark](roleplay-benchmark.md).

## 5. Outside Imprint (`llama.cpp`)

The Founder Voice adapter exported as PEFT LoRA and converted to GGUF (`987 KB`) in `llama.cpp 1.1.0` (`Q4_K_M` base, 2026-12-04): style `0.50 -> 0.84`, general QA `5/6 -> 6/6`, `2/8` loops on that earlier `kl_weight=0.03` run. Details: [Run a soul in llama.cpp](guides/llama-cpp.md).

## 6. Experimental Platonic Hub and cold start

One-shot blind hold-out (`B01..B04`, 4 unseen personas across Qwen3.6, Gemma-4, and Llama-3.2; kept outside git to prevent tuning leakage; `scripts/eval_platonic.py` reproduces the locked `U01..U04` dev suite):

| Blind test metric | Result |
| :--- | :--- |
| Persona identified after 0-step hub switch (chance 25%) | 78% (Gemma-4 75%, Llama-3.2 81%) |
| Persona identified after 4-message cold start | 75% (Qwen3.6 56%, Gemma-4 88%, Llama-3.2 81%) |
| Cold-start latency (CPU) | 35.3 ms per prediction |
| Gemma-4 general QA with all 4 souls | 48/48 (mean KL `0.0047`) |
| Toggle-off drift | `0.0` (bit-exact) |
| Research multimodal ledger (`text` + `image`) | Recall@3 `10/12`, `0` post-deletion leaks |

Full breakdown: [Platonic Soul benchmark report](platonic-soul-results.md).

## What these numbers do not show

- **Small test sets:** 8 unseen voice questions, 10 extraction probes, 4 unseen hub personas.
- **Historical `5/6 -> 6/6` QA rows:** earlier benchmark runs capped `GENERIC_QA` at `max_tokens=48`, which truncated base Qwen3.6 mid-derivation on Q5 (`120 req/min in 15s`); at `max_tokens=256`, base Qwen3.6 scores `6/6` on `GENERIC_QA` and `18/18` on disjoint unseen QA. The v1 `deep` compiler now anchors on 16 strictly disjoint `QA_ANCHOR_PROMPTS` rather than `GENERIC_QA`, and the benchmark scripts now use `max_tokens=256`.
- **No human raters:** automated rubrics and cross-family / frontier LLM judges stand in for human evaluation.
- **Likelihood is not generated text (hub):** 0-step hub steering shifts reply likelihoods strongly, while generated format adherence was `0.175` on Gemma-4.
- **Single machine:** all MLX runs executed on one M4 Pro (48 GB); 16 GB memory tests used an enforced `10.5 GiB` MLX limit on that host.
- **Unmeasured:** 100+ turn voice drift, multi-character scenes, and safety-refusal shifts under strong voices.

See [Limits and status](status.md).
