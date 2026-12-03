# How it works

**A reply in Imprint goes through two lookups.** First the fact ledger finds up to 3 relevant facts and puts them in the prompt. Then the model answers with your soul loaded as a small weight adapter, so the voice comes from the weights rather than from a long profile.

```mermaid
flowchart LR
    Q[Your message] --> L[Fact ledger<br/>SQLite search]
    L -->|top 3 facts| P[Prompt:<br/>5-word system line<br/>+ facts + message]
    S[Soul<br/>1 KB, 256 numbers] --> H[PorTAL generator<br/>shared core + thin<br/>per-model layer]
    H -->|small adapter| M[Open-weights model<br/>Qwen, Gemma, Llama]
    P --> M
    M --> R[Reply in your voice]
    R -.->|you edit it| C[Corrections queue]
    C -.->|sleep consolidation| S
```

## The parts

### Soul

The soul is a list of 256 numbers (1 KB). On its own it means nothing; it is a position in a "style space", the way a GPS coordinate means nothing without a map.

A small network called the **PorTAL generator** turns the soul into weight changes for the model. It has two pieces:

- A **shared core** that is the same for every model. It decides *what* the soul means.
- A **thin alignment layer** per model. It translates the core's output into that model's internal shapes.

The output is a **LoRA adapter**: a pair of small matrices added on top of a few of the model's existing weight matrices. It changes behavior without touching the original weights, and removing it restores the original model exactly.

On Mixture-of-Experts (MoE) models, Imprint only adapts the **shared expert** in the last 8 layers. An MoE model has 128 to 256 "routed experts" that hold most of its knowledge, and only a few of them run for each word. The shared expert runs for every word. Changing only the shared expert affects style everywhere while leaving the knowledge experts untouched. The adapter is 0.94 MiB on `Qwen3.6-35B-A3B` and 1.80 MiB on `Gemma-4-26B-A4B`.

An optional **router bias** (4 KiB) also nudges which experts get picked. In the benchmark it changed the style score by less than 0.01, so it is off by default.

### Fact ledger

The fact ledger is a SQLite table of short facts, each with a category (`project`, `person`, `date`, `constraint`...), a title and content. When you send a message, Imprint scores every fact with BM25 (a classic keyword-relevance formula) and puts the top 3 in the prompt. The app shows which facts were used.

Deleting a fact deletes the row. Nothing about it was trained into the soul, so there is nothing to un-learn.

The research pipeline adds a **multimodal ledger**: facts can be images (for example a screenshot of a note), and text and images are matched through a shared embedding space built with the `SigLIP2` vision-language encoder. Search combines that with keyword matching across languages. Deleting a fact also deletes its stored embeddings; the benchmark found 0 leftover entries after deletion.

### Sleep consolidation

When you edit a reply, the pair (question, your preferred reply) goes into a corrections queue. Consolidation then trains the soul on the queue with **self-distillation** (SDFT):

1. The *teacher* is the model with your correction shown in its prompt. It knows what you want.
2. The *student* is the same model without that prompt. Only the soul and adapter can change.
3. The student learns to answer like the teacher, so the habit moves from the prompt into the weights.

A guard limits how far the model may drift from its original behavior (a **KL penalty**, which measures how much the model's word probabilities changed). After training, an **eval gate** checks two things: the model must find your preferred replies at least as likely as before, and the drift must stay under a ceiling. If either check fails, the previous soul is restored.

### Platonic hub

PorTAL alone still needs a short training run to fit the thin alignment layer on each new model. The Platonic hub removes that step.

1. **Calibrate once per model family.** Run 88 synthetic personas through each model and record its internal activations. Rotate each model's activations into one shared 256-number frame (4 slots of 64, taken at different depths) so the same persona lands in the same place for every model.
2. **Extract a soul on any calibrated model.** Read a person's example replies and record where they land in the shared frame.
3. **Steer any other calibrated model.** Convert the soul back into that model's internal directions and add them during generation.

Two safety steps protect the model's knowledge:

- **Null-space projection:** the steering directions are stripped of anything that overlaps with how the model answers neutral factual questions.
- **A learned gate** turns steering down when the input looks like a factual question.

Measured result: general QA on Gemma-4 stayed at 12/12 with souls applied, and the shift in its answer probabilities was 0.0029 (KL; 0 means no change).

The learned gate exists for Gemma-4 and Llama-3.2. Qwen3.6 has none, and steering it lowered persona likelihood in local tests, so souls are read on Qwen3.6 but only steer Gemma-4 and Llama-3.2.

### Cold start from 4 messages

A new person has no training data. The **User-JEPA** predictor reads 1 to 4 messages they wrote and predicts their soul directly, in about 36 ms on CPU with no training. It looks at style features: sentence length, punctuation, bullet use, language, common word pieces, and one pass through the `SigLIP2` text encoder.

## Two kinds of imprint in the app

The app keeps both kinds of soul and uses whichever your last action produced:

| | Trained adapter | Hub soul |
| :--- | :--- | :--- |
| Made by | Sleep consolidation on your replies | Reading your example replies through the hub, or a cold start from 4 messages |
| Size | 1 KB soul plus a per-user generator core (about 3.2 MB) | 1 KB |
| Works on | The model it was trained on; moves to others by retraining the alignment layer | Gemma-4 and Llama-3.2 with no training; can be read on Qwen3.6 too |
| Measured strength | Style score 0.94 on Qwen3.6 | Persona identified 78% of the time after a 0-step switch (chance 25%), weaker in generated text |

A kept consolidation makes the trained adapter active and also refreshes the hub soul from the same replies. A 0-step switch or a cold start makes the hub soul active.

The image-capable fact ledger still runs only in the research pipeline (`scripts/eval_platonic.py`). See [Limits and status](status.md).

## Glossary

Activation
: The numbers a model computes inside itself while reading text. Steering adds a direction to them.

KL divergence
: How much a model's word probabilities changed. 0 means identical. Imprint uses it to measure drift.

LoRA
: A small add-on to a weight matrix, made of two thin matrices. Cheap to store, and removing it restores the original weights.

MoE (Mixture of Experts)
: A model where each word goes through only a few of its expert sub-networks. `Qwen3.6-35B-A3B` has 35B parameters in total but runs about 3B per word.

NLL (negative log-likelihood)
: How surprised a model is by a text. Lower means the model finds that text more natural. Imprint uses it to check whether a soul makes your real replies more likely.
