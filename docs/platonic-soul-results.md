# Platonic Soul benchmark report

This is the raw report from `scripts/eval_platonic.py`. For a plain summary of what the numbers mean, see [Results](results.md).

## Overview

Imprint stores your writing style in a **1 KB "soul" vector** (256 numbers). Think of it like a universal color profile (an ICC profile) for monitors: calibrate each model family once on public examples, and then any new user's 1 KB soul moves across completely different model architectures (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`, `Llama-3.2-3B`) with **zero per-user training steps**.

Three components work together locally on Apple Silicon (`$0` cloud spend):

1. **Platonic Soul Hub (`src/imprint/platonic.py`)**: Aligns the residual streams of `Qwen3.6`, `Gemma-4`, and `Llama-3.2` into one shared 256-d coordinate frame (4 depth slots × 64 dims) using multi-way Generalized Procrustes Alignment (`PureGPA`) on 88 training personas (`P01..P08 + S01..S80`) with per-axis cross-family reliability shrinkage, a learned residual-state gate, a rank-16 soul-linear dynamic residual term (`z = 0 => delta = 0`), and neutral-QA null-space projection on both static and dynamic output matrices.
2. **Good-View User-JEPA Cold Start (`src/imprint/user_jepa.py`)**: Reads 1–4 raw user messages and predicts that user's 1 KB hub vector in **`36.0 ms` on CPU** with **0 gradient steps anywhere**, fusing 64 stylometric descriptors, a 4096-d 3-partition hashed subword/structure sketch, one 64-token SigLIP2 ONNX call, and an InfoNCE + Epps-Pulley SIGReg JEPA representation via exact fold-centered per-slot multi-kernel ridge.
3. **Multimodal GCPA Fact Ledger (`src/imprint/gcpa_ledger.py`, `src/imprint/storage.py`)**: Aligns offline `SigLIP2` (1152-d text + image) facts with `Llama-3.2` (3072-d) queries in a shared hub using public anchors, combines calibrated dense similarity with Unicode-folded stemmed BM25, and enforces `PRAGMA foreign_keys = ON` + `ON DELETE CASCADE` in SQLite so 1-click deletion leaves zero orphaned embeddings.

---

## Development suite, round by round (Apple M4 Pro 48 GB, MLX 4-bit, `$0` cloud)

| Round | Metric (0–100) | P1 Port (35) | P2 JEPA (25) | P3 Ledger (25) | P4 Safety (15) | Port ID (0-step) | Cold ID / ms | Ledger R@3 / MRR | Gemma QA / KL | Toggle Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Control (`03de04f`) | 27.027 | 0.638 | 0.000 | 11.389 | 15.000 | 0.000 | 0.000 / — | 0.500 / 0.389 | 1.00 / 0.0000 | 0.0 |
| Round 1 (`4c07f1f`) | 54.831 | 15.990 | 15.134 | 10.208 | 13.498 | 0.625 | 0.625 / 34.7 ms | 0.500 / 0.271 | 0.92 / 0.0669 | 0.0 |
| Round 2 (`b312f90`) | 66.005 | 17.832 | 15.773 | 18.750 | 13.650 | 0.625 | 0.604 / 34.8 ms | 0.833 / 0.625 | 1.00 / 0.1350 | 0.0 |
| Round 3 (`942be6c`) | 72.392 | 21.577 | 17.344 | 18.750 | 14.721 | 0.781 | 0.604 / 34.5 ms | 0.833 / 0.625 | 1.00 / 0.0279 | 0.0 |
| Round 4 (`f7389dc`) | 82.471 | 27.388 | 20.667 | 19.444 | 14.973 | 0.813 | 0.729 / 32.6 ms | 0.875 / 0.632 | 1.00 / 0.0027 | 0.0 |
| **Post-Council Final** | **82.132** | **27.050** | **20.667** | **19.444** | **14.971** | **0.8125** | **0.7292 / 36.0 ms** | **0.875 / 0.632** | **1.00 / 0.0029** | **0.0** |

Per-target detail on the post-Council verified run (`82.132 / 100`):
- **Gemma-4-26B-A4B (0 user steps):** `port_id_acc = 0.625`, `port_delta_nll_vs_placebo = +1.127`, `cold_id_acc = 0.750`, `cold_delta_nll_vs_placebo = +1.093`, `style_rubric = 0.175`, `generic_qa_acc = 1.00 (12/12)`, `generic_qa_kl = 0.0029`.
- **Llama-3.2-3B (0 user steps):** `port_id_acc = 1.000 (16/16)`, `port_delta_nll_vs_placebo = +0.426`, `cold_id_acc = 0.8125`, `cold_delta_nll_vs_placebo = +0.418`.
- **Qwen3.6-35B-A3B (source cold start):** `cold_id_acc = 0.625`.
- **Multimodal Ledger:** `Recall@3 = 21/24 (0.875)`, `MRR = 0.6319`, `post_deletion_leaks = 0`.

---

## Blind test, run once with no tuning

To audit generalization against selection bias on the locked dev suite, the frozen `f7389dc` checkpoint was scored **once** on 4 brand-new unseen personas (`B01` German checklist, `B02` Socratic coach, `B03` tactical SITREP, `B04` Spanish essayist), 4 fresh prompts, 12 brand-new facts (8 text + 4 new visual-note PNGs), and 12 fresh queries, including full adapter-OFF `dBase` comparisons and all-4-soul Gemma-4 QA checks:

| Blind Hold-Out Metric | Result | Notes |
| :--- | :---: | :--- |
| **Phase 1: 0-step Port ID** (`Gemma-4` / `Llama-3.2`) | **0.7812** (`0.750` / `0.8125`) | Beats adapter-OFF base by **`+0.5779` nats** (`+0.905` Gemma, `+0.251` Llama) and worst placebo by **`+0.5938` nats** |
| **Phase 3: `<40 ms` User-JEPA Cold ID** (`Q / G / L`) | **0.7500** (`0.563` / `0.875` / `0.813`) | Beats adapter-OFF base by **`+0.8151` nats** (`+1.337` Gemma, `+0.293` Llama); latency **`35.29 ms`** |
| **Phase 2: Blind Multimodal Ledger** (12 queries) | **R@3 = 0.833 (10/12), MRR = 0.736** | Dense-only `8/12`, cross-lingual `2/2`, visual `2/4`, `post_deletion_leaks = 0` |
| **Phase 4: All-4-Soul Gemma-4 QA** (`B01..B04`) | **48/48 (1.00)** | Per-soul QA KL: `0.0073, 0.0010, 0.0049, 0.0056` (mean `0.0047`); `max_toggle_off_drift = 0.0` |

---

## Limits

1. **Calibration artifacts are not committed as raw `.npz` blobs in git.** On a fresh clone without `~/.cache/imprint/platonic` (or `IMPRINT_PLATONIC_DIR`), `platonic.py`, `user_jepa.py`, and `gcpa_ledger.py` fall back cleanly to the caller-supplied 8-persona / 64-anchor tier instead of crashing. Run `scripts/eval_platonic.py --require-calibrated` to enforce the full 88-persona + causal tier.
2. **`chain_consistency_cos = 1.0` is a static linear round-trip check**, not an end-to-end activation hop through live gates and rank-16 dynamic terms.
3. **Visual ledger scoring sensitivity:** The `k_vis = 32` slice and `0.7` visual weight in `gcpa_ledger.py` were selected on the 24-query dev suite and are sensitive to perturbation; on the blind hold-out they still achieved `2/4` visual hits (`10/12` overall, `8/12` dense-only).
4. **Greedy generation stability:** At `temperature = 0.0` without repetition penalty, 2 of 8 training personas (`P02`, `P07`) can loop on Gemma-4's `<|channel>thought` control token when steered strongly; the other 6 produce clean 0-step style transfers (e.g., lowercase `TLDR:` dev steps, French structured replies, ELI5 analogies).
