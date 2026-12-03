# Vision

**An AI's personality should be a small file its owner controls, not a prompt glued to one model.** Imprint is a working prototype of that idea: the voice lives in 1 KB, the facts live in a database you can edit, and both survive a change of model.

## Three ideas behind it

### 1. Separate *how* from *what*

People keep two kinds of knowledge about someone close to them. One is *how they are*: they answer in one line, they swear in French when tired, they hate small talk. The other is *what is true about them*: their sister's birthday, their flight on Tuesday, their allergy.

Today's assistants mix both into one long text profile. Imprint separates them:

- **How you are** goes into the **soul**, because style is fuzzy, stable and repeated in every reply. Weights are good at that, and it costs no prompt tokens.
- **What is true** goes into the **fact ledger**, because facts must be exact, quotable and deletable. Research on editing facts into weights shows accuracy collapsing after about 1,000 edits (see [Research background](research-synthesis.md)), so Imprint does not try.

### 2. Make the personality portable

Open models improve every few months. If your assistant's personality is tuned to one model, every upgrade resets it.

PorTAL, a method from Ramp Labs, generates a model's adapter from a small "latent" vector through a shared network plus a thin model-specific layer. Imprint uses that design and adds a calibration step called the **Platonic hub**. Each supported model family is calibrated once on 88 synthetic personas, and after that any soul can steer any calibrated model with no training on your data.

An analogy: a passport works at any border because every country agreed on the format once. The soul is the passport, and the hub calibration is the agreement.

### 3. Teach by correcting, not by writing rules

Nobody can write down their own style accurately. It is easier to fix a reply ("too long, drop the greeting, end with what I should do next"). Imprint queues those corrections and runs **sleep-time consolidation**: a short local training pass that folds them into the soul. Every pass is checked against the previous soul, and it is rolled back automatically if it gets worse or drifts too far from the base model.

## What changes when personality is a file

| Today | With a portable soul |
| :--- | :--- |
| A model upgrade means re-tuning prompts from scratch | The 1 KB soul moves to the new model; only a calibration step is model-specific |
| The profile is resent on every message | The soul is loaded once as weights; the prompt stays 5 words |
| Long chats drift away from the persona | The style lives in weights, not in early prompt tokens, so it should not fade the same way (not yet measured, see [Limits](status.md)) |
| Deleting a fact means hoping the model forgets | Facts sit in SQLite; delete the row and its search entries go with it (0 leaks measured) |
| One assistant persona per product | At 1 KB each, a million souls fit in 1 GB; switching is a swap of 256 numbers |
| Personalization lives on a vendor's server | Everything runs locally on a Mac; the soul is a file you can copy, back up or delete |

## Where this could go

These are directions, not features. None of them is built.

- **Several selves, one model.** A work soul, a family soul, a soul for each project, picked per conversation.
- **Souls for things that aren't people.** Characters, brands, tutors, game NPCs. See [What it unlocks](use-cases/index.md).
- **A shared calibration standard.** If model makers published a hub calibration for each release, souls would work on new models the day they ship, the way color profiles work on new screens.
- **Small model that knows you, big model that knows the world.** A small local model carrying your soul handles everyday turns and rewrites a larger model's answers into your voice. This is being explored in a separate lab and is not part of Imprint yet.

## What Imprint is not

- **Not a way to store knowledge in weights.** Facts stay in the ledger on purpose.
- **Not a cloud service.** It runs on your machine with open-weights models.
- **Not a licence to imitate people.** A soul can copy a person's writing style from a few messages. Only build souls from text written by you, or by people who agreed to it.
