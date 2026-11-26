# Research Synthesis: Weight-Level Personalization & Native MoE Adaptation

*Compiled November 2026 from two independent deep literature surveys (2024–2026 arXiv papers + Hugging Face open-weights MoE audit) and verified Stage A/B experiments.*

## Plain-English Takeaway

Today's "personal AI assistants" copy-paste massive `.md` profile files into every system prompt. That fails in three ways: it slows down every message, drifts over 10–50 turns (`PrefEval`, arXiv:2502.09597 shows zero-shot implicit preference adherence is only 27–37% vs 84–91% with reminders), and breaks whenever you switch models.

The research evidence from 2024–2026 does **not** support stuffing your entire life into model weights either—weight-space fact editing breaks after ~1,000 updates. Instead, the evidence points squarely to a **clean 3-layer split**:

| Layer | What lives here | Why | Size / Speed |
| :--- | :--- | :--- | :--- |
| **1. Weight Imprint ("Soul")** | Voice, brevity, formatting, decision style, routing & tool habits, stable constraints | Lossy-tolerant; portable across base models via PorTAL; behavior-only adapters leak only 1–2% of training text (arXiv:2611.09454) vs 39–44% for doc-trained adapters | **1 KB** (`z_user` 256-d latent) → **0.94 MiB** shared-expert rank-8 LoRA |
| **2. Fact Ledger (Retrieved Text)** | Exact dates, numbers, names, schedules, quotes, anything deletable or citable | Model editing collapses on realistic tests (arXiv:2502.11177: 96.8% → 38.5%); TTT/Doc-to-LoRA trail exact text on needle recall | Tiny SQLite + BM25 (<1 ms), 1-click deletion |
| **3. Sleep-Time Consolidation (SDFT)** | Overnight or on-demand weight updates from user edits & corrections | Teacher sees your correction in prompt → student updates **only** `z_user` / shared-expert LoRA without the prompt (arXiv:2601.19897) with a KL drift guard (arXiv:2509.04259) and eval rollback | Seconds on Apple Silicon Metal GPU |

---

## 1. Hypernetworks & Cold-Start Onboarding (Context → Weights)

- **Profile-to-PEFT / P2P** ([arXiv:2510.16282](https://arxiv.org/abs/2510.16282), ACL 2026): Maps an encoded user profile summary directly to LoRA weights in 0.57 s (~33× faster than per-user fine-tuning OPPU). Key finding: **the LLM-written summary of the user drives almost all of the gain**; raw retrieved history is much weaker.
- **On-device LoRA Hypernetwork** ([arXiv:2609.24979](https://arxiv.org/abs/2609.24979), Google, Sept 2026): Reuses frozen Gemma3-1B as encoder from 8 user examples; beats in-context examples (34.08 vs 32.57 ROUGE-1) and per-user fine-tuning (33.27) on LongLaMP-3. Caveat: mismatched contexts score *below* the unpersonalized model.
- **Generative Adapter** ([arXiv:2411.05877](https://arxiv.org/abs/2411.05877), ICLR 2025): One-pass context-to-adapter matching prompt-based Multi-Session Chat at 4× lower cost.
- **Text-to-LoRA** ([arXiv:2506.06105](https://arxiv.org/abs/2506.06105)) & **Doc-to-LoRA** ([arXiv:2602.15902](https://arxiv.org/abs/2602.15902), ICML 2026) & **SHINE** ([arXiv:2602.06358](https://arxiv.org/abs/2602.06358)): Internalize documents in <1 s, reaching ~82.5% of in-context SQuAD accuracy (D2L) or 55.6 vs 69.4 F1 (SHINE). Useful for bulk disposable project "Rooms", not exact fact recall.
- **PorTAL** ([Ramp Labs](https://labs.ramp.com/research/portal-portable-task-adaptation/)): Generates LoRA weights from a tiny frozen latent `z` through a shared FiLM trunk + model-specific alignment (`P_in`/`P_out`). Recovers ~98% of LoRA gain on unseen Qwen3-8B and ~94% on Gemma-3-4B after refitting only alignment—solving base-model upgrade lock-in.

## 2. Parametric Memory, Sleep-Time Consolidation & Forgetting

- **Parametric RAG / DyPRAG** ([arXiv:2501.15915](https://arxiv.org/abs/2501.15915), [arXiv:2503.23895](https://arxiv.org/abs/2503.23895)): **Weights + text in context beats either alone** and reduces RAG hallucination. Imprint keeps compact retrieved facts alongside weight-encoded voice/habits.
- **SEAL** ([arXiv:2506.10943](https://arxiv.org/abs/2506.10943), MIT): Model writes its own synthetic study edits (47.0% vs 33.5% raw fine-tuning), but suffers sequential forgetting and 30–45 s per reward step.
- **RL's Razor** ([arXiv:2509.04259](https://arxiv.org/abs/2509.04259)): Forgetting scales directly with KL divergence from the base model.
- **SDFT (Self-Distillation Fine-Tuning)** ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)): The model with the demonstration/correction in its prompt acts as teacher for the same model *without* the prompt. Learns sequential behavioral skills with low drift when paired with a KL penalty and rollback gate.
- **Sleep-Time Compute** ([arXiv:2504.13171](https://arxiv.org/abs/2504.13171)) & **Cartridges** ([arXiv:2506.06266](https://arxiv.org/abs/2506.06266)): Offline precomputation slashes query-time compute (5×) and KV memory (38.6×).
- **Why NOT weight-space fact editing or Titans/TTT-E2E?**
  - *The Mirage of Model Editing* ([arXiv:2502.11177](https://arxiv.org/abs/2502.11177)): reported 96.8% drops to 38.5% under realistic evaluation and collapses after ~1,000 sequential edits.
  - *TTT-E2E* ([arXiv:2512.23675](https://arxiv.org/abs/2512.23675)): 2.7× faster at 128K but fails needle-in-a-haystack because test-time weights are lossy compression.
  - *Titans / ATLAS* ([arXiv:2501.00663](https://arxiv.org/abs/2501.00663), [arXiv:2505.23735](https://arxiv.org/abs/2505.23735)) & *Sparse Memory Fine-Tuning* ([arXiv:2510.15103](https://arxiv.org/abs/2510.15103)): require custom pretraining from scratch.
- **Privacy & Deletion:** Behavior-only adapters leak only 1–2% of training text vs 39–44% for doc-trained adapters ([arXiv:2611.09454](https://arxiv.org/abs/2611.09454)). Deletion is clean regeneration: remove a fact from SQLite and re-distill `z_user` from clean replay—no fragile unlearning.

## 3. Native MoE Personalization (Why 26B–35B / 3B–4B Active MoE Changes the Game)

- **Shared-Expert LoRA + Frozen Routed Experts:** Modern open-weights MoE models (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`) pair 128–256 routed knowledge experts with a **shared dense expert/MLP** that runs on every token. Adapting *only* the shared expert in the last 8 layers leaves all 128–256 routed experts untouched, costs **0.94 MiB/user** at rank 8 (or **1 KB** as a PorTAL `z_user`), and restores the bit-exact base model when toggled off.
- **Per-User Router Bias** ([arXiv:2610.22127](https://arxiv.org/abs/2610.22127), [arXiv:2508.19594](https://arxiv.org/abs/2508.19594)): Tuning MoE routing lifts personalization on Qwen3-30B-A3B-2507 (MFBench METEOR 0.31 → 0.35; LaMP ROUGE 0.23 → 0.35) and OLMoE NQ-Swap exact match (28.1 → 76.4). A static per-user router bias across the last 8 layers adds just **4 KiB/user**.
- **MoE Adapter Precedents:** MoLE ([arXiv:2404.13628](https://arxiv.org/abs/2404.13628)), HydraLoRA ([arXiv:2404.19245](https://arxiv.org/abs/2404.19245)), LoRAMoE ([arXiv:2312.09979](https://arxiv.org/abs/2312.09979)), PER-PCS ([arXiv:2406.10471](https://arxiv.org/abs/2406.10471)), FLEx ([arXiv:2506.00965](https://arxiv.org/abs/2506.00965)), and BAR ([arXiv:2604.18473](https://arxiv.org/abs/2604.18473)).

### Open-Weights MoE Shortlist (Verified Nov 2026, Ungated Apache-2.0)

| Model | Total / Active | 4-bit MLX Size | Shared Expert? | Hardware Role |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3.6-35B-A3B` | 35B / 3B | 20.4 GB | Yes (256 routed + 1 shared) | Primary local Mac M4 Pro 48 GB (73.4 SWE-bench Verified) |
| `google/gemma-4-26B-A4B-it` | 26B / 4B | 15.6 GB | Yes (128 routed + shared MLP) | Cross-family Mac M4 Pro 48 GB target (82.6 MMLU-Pro) |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 30.5B / 3.3B | 17.2 GB | No (128 routed) | Router-bias comparison baseline |
| `thinkingmachines/Inkling-2-Mini` | 26.4B / 3.4B | 17.3 GB | Looped 24→48 layers | Inference-ready; MLX support pending `mlx-lm#2086` |
| `openai/gpt-oss-20b` | 21B / 3.6B | ~12 GB | MXFP4 experts | Colab L4 (24 GB) QLoRA training candidate |
