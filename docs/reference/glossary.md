# Glossary

**The words used in the app and these docs, in plain terms.** The first group is what you need to use Imprint; the second explains the research behind it.

## Using Imprint

Soul
: 256 numbers (1 KB) that hold a voice. A *trained soul* comes from sleep consolidation and drives an adapter on one model. A *hub soul* is read through the hub and steers any calibrated model with no training.

Fact ledger
: A local SQLite table of short facts. On each message, the 3 most relevant ones are added to the prompt. Delete a fact and it is gone; nothing was trained.

Sleep consolidation
: A short training run that folds your example replies and corrections into the soul, and rolls back if the result is worse.

Correction
: A question paired with the reply you wanted. Corrections wait in a queue until the next consolidation.

Hub
: The shared style space that lets one soul steer several model families. Each family is calibrated once; your data is never trained on.

Cold start
: A soul predicted from 1 to 4 messages, with no training.

Active imprint
: Whichever soul the right-hand chat card uses: the trained adapter or the hub soul. The last successful action decides.

System line
: The short system prompt sent with every message. It defaults to `You are a personal assistant.`

Preview mode
: Running with `IMPRINT_ENGINE=mock`: every screen works, but replies are canned and numbers are placeholders.

Data folder
: The folder that holds one voice: database and soul files. Set with `IMPRINT_DATA_DIR`.

## Under the hood

Activation
: The numbers a model computes inside itself while reading text. Hub steering adds a direction to them.

BM25
: A keyword-relevance formula that rewards rare words shared by the question and a fact. The ledger uses it to rank facts.

Eval gate
: The check after each consolidation: your examples must be at least as likely as before, and drift must stay under a ceiling. Otherwise the previous soul is restored.

KL divergence
: How much a model's word probabilities changed. 0 means identical. Imprint uses it to measure drift from the base model.

LoRA
: A small add-on to a weight matrix, made of two thin matrices. Removing it restores the original weights exactly.

MoE (Mixture of Experts)
: A model where each word goes through only a few of its expert sub-networks. `Qwen3.6-35B-A3B` has 35B parameters in total and runs about 3B per word.

Nats per token
: The unit for likelihood changes in the results. +1 nat per token means the model finds a text about 2.7 times more likely at each word.

NLL (negative log-likelihood)
: How surprised a model is by a text. Lower means more natural to the model.

Null-space projection
: Removing from a steering direction anything that overlaps with how the model answers neutral factual questions, so steering changes style rather than facts.

Platonic hub
: The research name for the hub, after the idea that different models learn similar internal representations.

PorTAL
: The adapter generator from Ramp Labs that Imprint uses for trained souls: a shared core plus a thin per-model alignment layer.

SDFT (self-distillation fine-tuning)
: The training method behind sleep consolidation. A teacher copy of the model sees your correction or style note in its prompt; the student learns to answer the same way without it.

Shared expert
: The part of an MoE layer that runs for every word. Imprint's trained adapter changes only this part.

User-JEPA
: The research name for the cold-start predictor.

z_user
: The name of a trained soul in the code and in API responses.
