# What it unlocks

**Anything that needs a consistent voice plus exact, changeable facts can use the same two building blocks: a 1 KB soul for the voice and a ledger for the facts.** A personal assistant is the first case Imprint was built for. Characters, tutors, brands and report formats follow the same pattern.

Each use below carries a status label:

- <span class="status status--measured">Measured</span> a benchmark in this repo tests this directly.
- <span class="status status--built">Built</span> the pieces exist, but nobody has tested this use.
- <span class="status status--idea">Idea</span> needs work that is not built yet.

## At a glance

| Field | What the soul holds | What the ledger holds | Status |
| :--- | :--- | :--- | :--- |
| [Personal assistant](#personal-assistant) | Your tone, length, formatting, decision style | Your people, dates, projects, constraints | <span class="status status--measured">Measured</span> |
| [Roleplay and fiction](roleplay.md) | A character's voice and manner | Lore, backstory, what the character knows | <span class="status status--built">Built</span> |
| [Multilingual voice](#multilingual-voice) | Which language you use when, and how you write in each | Names and terms you use | <span class="status status--measured">Measured</span> |
| [Tutoring and coaching](#tutoring-and-coaching) | A teaching style (Socratic, step-by-step, ELI5) | Course material, the learner's progress | <span class="status status--built">Built</span> |
| [Brand and support voice](#brand-and-support-voice) | A company's house style | Prices, policies, product facts | <span class="status status--built">Built</span> |
| [Structured reports](#structured-reports) | Fixed formats: SITREP, standup, memo, checklist | The incident or project data | <span class="status status--measured">Measured</span> |
| [Products that ship a persona](#products-that-ship-a-persona) | The product's assistant persona | Product knowledge | <span class="status status--measured">Measured</span> |
| [Private, regulated work](#private-regulated-work) | A professional's writing style | Case notes that must be deletable | <span class="status status--idea">Idea</span> |
| [Writing support](#writing-support) | The person's own voice, learned from a few samples | Their contacts and context | <span class="status status--idea">Idea</span> |
| [Research on model internals](#research-on-model-internals) | Comparable style coordinates across model families | n/a | <span class="status status--measured">Measured</span> |

## Personal assistant

<span class="status status--measured">Measured</span>

The case Imprint was built for. You import replies you wrote, correct a few of its answers, and it answers in your style with a 5-word system prompt. Facts about your life stay in the ledger and can be deleted one at a time.

- **What the benchmark shows:** style score 0.50 → 0.94 on 8 unseen questions, general QA 6/6, 74% fewer prompt tokens than a written profile. See [MoE benchmarks](../moe-benchmarks.md).
- **What it unlocks:** an assistant that sounds like you on day one of a new model release, with no profile to maintain.

## Multilingual voice

<span class="status status--measured">Measured</span> for identifying the persona, not for generated text quality.

People who use two languages often write differently in each, for example concise English at work and warmer French with family. A soul captures style features per language (the cold-start reader counts stop words in English, French, Spanish, German and Italian, plus accents and punctuation habits).

- **What the benchmark shows:** blind test personas included a German checklist writer and a Spanish essayist; the dev set includes French structured replies. Across 4 unseen personas, the right one was identified 78% of the time after a zero-training model switch.
- **Missing:** a test of switching languages mid-conversation while keeping the voice.

## Tutoring and coaching

<span class="status status--built">Built</span>

A tutor's style (asking questions instead of giving answers, explaining with analogies, checking understanding) is a voice. Course content and the learner's progress are facts.

- **What exists:** a "Socratic coach" persona was one of the 4 blind test personas. The ledger can hold course notes and be searched per question.
- **What it could unlock:** one soul per teaching style, swapped based on the learner ("more examples, fewer questions"), with course facts updated without retraining.
- **Missing:** any test of learning outcomes, and per-learner progress tracking.

## Brand and support voice

<span class="status status--built">Built</span>

Companies write long style guides that support agents and chatbots only half follow. A brand soul holds the house style; the ledger holds prices and policies, which change weekly and must be exact.

- **What it could unlock:** changing a refund policy by editing one ledger row, not retraining; moving the brand voice to a cheaper or newer model without re-tuning.
- **Missing:** a benchmark on real support conversations; access control on who can edit which facts.

## Structured reports

<span class="status status--measured">Measured</span> as personas in the calibration and blind test sets.

Fixed formats are voices too: a military-style SITREP, a `Done / Next / Blocker` standup, a formal memo, a checklist. The 80 synthetic calibration personas are mostly of this kind, and a "tactical SITREP" persona was one of the 4 blind test personas.

- **What it unlocks:** a format applied by weights instead of by a template in every prompt, across whichever model a team runs.

## Products that ship a persona

<span class="status status--measured">Measured</span> on 3 model families.

Any product with a named assistant or companion faces the same problem when it upgrades its base model: the persona changes. A soul calibrated through the hub moves to the new model with 0 training steps once that model family is calibrated.

- **What the benchmark shows:** 0-step moves to `Gemma-4-26B-A4B` and `Llama-3.2-3B` identified the right persona 78% of the time on unseen personas, with general QA at 48/48.
- **Missing:** calibration for more families, and a check on how far generated text (not only likelihood) matches the persona after a 0-step move. See [Limits](../status.md).

## Private, regulated work

<span class="status status--idea">Idea</span>

Lawyers, doctors and therapists write a lot, in a consistent style, about information that must stay private and sometimes must be deleted on request. Imprint runs fully on a local machine and keeps case facts out of the weights, so deleting a record deletes it.

- **Missing:** everything regulated work needs beyond that: audit logs, encryption at rest, access control and a review of the base models for the domain. Imprint does not provide medical or legal advice.

## Writing support

<span class="status status--idea">Idea</span>

People who find writing slow or tiring (because of dyslexia, a second language or fatigue) often get drafts from AI that don't sound like them. The cold-start reader builds a starting soul from 4 messages, so drafts could start in the person's own voice.

- **Missing:** the cold start is in the research pipeline only, and no test with real users has been run.

## Research on model internals

<span class="status status--measured">Measured</span>

The Platonic hub puts three different model families into one shared 256-number frame for style. That gives a way to compare how different models represent the same persona, and to test the idea that large models converge on similar internal representations (the "Platonic representation" idea that gives the hub its name).

- **What the benchmark shows:** souls carried between families keep their identity well above chance; a linear round trip between families is exact (`chain_consistency_cos = 1.0`, static check only).
