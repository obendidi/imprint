# Research background

**Imprint's design follows from three findings in 2024–2026 research: long written profiles fade, facts edited into weights break, and adapters can be generated from a small vector and moved between models.** This page lists the work each part builds on and what Imprint took from it. Numbers are as reported by each paper, not measured in this repo. The survey was compiled in November 2026.

## Why not a long profile in the prompt

- **PrefEval** (arXiv:2502.09597) measured how well models follow preferences stated earlier in a conversation. Without reminders, adherence to implied preferences was 27–37%; with reminders, 84–91%. A profile at the top of a long chat fades.

## Why facts stay out of the weights

- **The Mirage of Model Editing** ([arXiv:2502.11177](https://arxiv.org/abs/2502.11177)): accuracy of facts edited into weights dropped from a reported 96.8% to 38.5% under realistic evaluation, and collapsed after about 1,000 sequential edits. Imprint keeps facts in a ledger instead.
- **Parametric RAG** ([arXiv:2501.15915](https://arxiv.org/abs/2501.15915)) and **DyPRAG** ([arXiv:2503.23895](https://arxiv.org/abs/2503.23895)): knowledge in weights plus text in the prompt beat either alone and reduced hallucination. Imprint pairs a soul with retrieved facts.
- **TTT-E2E** ([arXiv:2512.23675](https://arxiv.org/abs/2512.23675)) ran 2.7 times faster at 128K context but failed needle-in-a-haystack recall, because test-time weights compress lossily. **Titans** and **ATLAS** ([arXiv:2501.00663](https://arxiv.org/abs/2501.00663), [arXiv:2505.23735](https://arxiv.org/abs/2505.23735)) and **Sparse Memory Fine-Tuning** ([arXiv:2510.15103](https://arxiv.org/abs/2510.15103)) need custom pretraining. None of these fit exact, deletable facts on an existing model.

## The soul: adapters generated from a small vector

- **PorTAL** ([Ramp Labs](https://labs.ramp.com/research/portal-portable-task-adaptation/)) generates LoRA weights from a small frozen vector through a shared network plus a thin per-model alignment layer. After refitting only the alignment layer, it recovered about 98% of the LoRA gain on an unseen Qwen3-8B and 94% on Gemma-3-4B. Imprint uses this design for trained souls, with a 256-number vector.
- **Profile-to-PEFT** ([arXiv:2510.16282](https://arxiv.org/abs/2510.16282), ACL 2026) maps a written summary of a user directly to LoRA weights in 0.57 s, about 33 times faster than per-user fine-tuning. Most of the gain came from the summary, not from raw history. Imprint's onboarding wizard follows this idea.
- **On-device LoRA hypernetwork** ([arXiv:2609.24979](https://arxiv.org/abs/2609.24979)) builds an adapter from 8 user examples with a frozen Gemma3-1B encoder and beat in-context examples on LongLaMP-3 (ROUGE-1 34.08 vs 32.57). With mismatched context, it scored below the unpersonalized model.
- **Generative Adapter** ([arXiv:2411.05877](https://arxiv.org/abs/2411.05877)), **Text-to-LoRA** ([arXiv:2506.06105](https://arxiv.org/abs/2506.06105)), **Doc-to-LoRA** ([arXiv:2602.15902](https://arxiv.org/abs/2602.15902)) and **SHINE** ([arXiv:2602.06358](https://arxiv.org/abs/2602.06358)) turn context or documents into adapters in one pass. Doc-to-LoRA reached about 82.5% of in-context accuracy on SQuAD, which is good for style and topics and not enough for exact recall.

## Sleep consolidation: learning from corrections safely

- **SDFT** ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)): a copy of the model that sees a demonstration in its prompt teaches the same model without it. It learned behaviors in sequence with low drift. Imprint's consolidation uses this, with your correction or style note as the demonstration.
- **RL's Razor** ([arXiv:2509.04259](https://arxiv.org/abs/2509.04259)): forgetting grows with the KL divergence from the base model. Imprint penalizes KL during training and rejects updates that drift too far.
- **SEAL** ([arXiv:2506.10943](https://arxiv.org/abs/2506.10943)) has the model write its own training edits (47.0% vs 33.5% for raw fine-tuning), but forgot earlier edits and took 30–45 s per step.
- **Sleep-Time Compute** ([arXiv:2504.13171](https://arxiv.org/abs/2504.13171)) and **Cartridges** ([arXiv:2506.06266](https://arxiv.org/abs/2506.06266)) move work offline, cutting query-time compute by 5 times and KV memory by 38.6 times. Imprint's consolidation also runs between sessions, not while answering.

## Where the adapter goes in an MoE model

- Recent open MoE models such as Qwen3.6-35B-A3B and Gemma-4-26B-A4B pair 128–256 routed experts with a shared expert that runs for every word. Imprint adapts only the shared expert in the last 8 layers, which leaves the routed experts untouched and restores the original model exactly when the adapter is off.
- **Per-user router bias** ([arXiv:2610.22127](https://arxiv.org/abs/2610.22127), [arXiv:2508.19594](https://arxiv.org/abs/2508.19594)): tuning MoE routing improved personalization on Qwen3-30B-A3B-2507 (MFBench METEOR 0.31 to 0.35). Imprint includes an optional 4 KiB router bias; in its own benchmark it changed the style score by less than 0.01.
- Earlier MoE adapter work: MoLE ([arXiv:2404.13628](https://arxiv.org/abs/2404.13628)), HydraLoRA ([arXiv:2404.19245](https://arxiv.org/abs/2404.19245)), LoRAMoE ([arXiv:2312.09979](https://arxiv.org/abs/2312.09979)), PER-PCS ([arXiv:2406.10471](https://arxiv.org/abs/2406.10471)), FLEx ([arXiv:2506.00965](https://arxiv.org/abs/2506.00965)) and BAR ([arXiv:2604.18473](https://arxiv.org/abs/2604.18473)).

## Privacy and deletion

- Adapters trained on behavior leaked 1–2% of their training text, against 39–44% for adapters trained on documents ([arXiv:2611.09454](https://arxiv.org/abs/2611.09454)). Imprint trains the soul on style, the behavior-only case in that study. Leakage was not measured in this repo.
- Deleting a fact from the ledger removes it. Nothing has to be unlearned.

## Models considered

The two benchmarked models were chosen from open-weights MoE models available in November 2026 that run in 4-bit on a 48 GB Mac.

| Model | Total / active parameters | 4-bit MLX size | Shared expert | Used for |
| :--- | :---: | :---: | :--- | :--- |
| Qwen3.6-35B-A3B | 35B / 3B | 20.4 GB | Yes, 256 routed + 1 shared | Default model |
| Gemma-4-26B-A4B | 26B / 4B | 15.6 GB | Yes, 128 routed + a shared MLP | Second family for switches |
| Qwen3-30B-A3B-Instruct-2507 | 30.5B / 3.3B | 17.2 GB | No, 128 routed | Router-bias comparison |
| Inkling-2-Mini | 26.4B / 3.4B | 17.3 GB | Looped 24 to 48 layers | Not used: MLX support was pending |
| gpt-oss-20b | 21B / 3.6B | about 12 GB | MXFP4 experts | Not used |
