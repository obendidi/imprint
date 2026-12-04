# Roleplay benchmark

**On 8 famous characters, souls trained on 32 real lines from each character's book made replies match the character's style better than prompts did, but 30% of soul replies looped. When a reply from the soul plus the character's name didn't loop, two frontier models rating blind pairs preferred it to the name prompt alone in 14 and 15 of 18 pairs; when it looped, they preferred it in 1 and 0 of 6.** For characters this famous, the model already knows the voice from the name, and a soul with no name lost every comparison against it. The local judge model agreed on the direction but was more cautious. Fixing the loops is the next step.

Measured on 2026-12-04 on an Apple M4 Pro (48 GB) with `Qwen3.6-35B-A3B` (4-bit MLX), greedy decoding, replies capped at 160 tokens. Raw data: [replies](https://github.com/obendidi/imprint/blob/main/docs/roleplay/generations_qwen36.json), [judge scores](https://github.com/obendidi/imprint/blob/main/docs/roleplay/judge_qwen36.json) and [frontier ratings](https://github.com/obendidi/imprint/blob/main/docs/roleplay/raters_qwen36.json) (rated 2026-12-05). How to rerun it: [Run the benchmarks](guides/benchmarks.md#roleplay-benchmark).

## Setup

Characters and lines come from public-domain books on Project Gutenberg:

| Character | Book | Kind |
| :--- | :--- | :--- |
| Sherlock Holmes | *The Adventures of Sherlock Holmes*, Arthur Conan Doyle | Fictional |
| Hamlet | *Hamlet*, William Shakespeare | Fictional |
| Long John Silver | *Treasure Island*, Robert Louis Stevenson | Fictional |
| Ebenezer Scrooge | *A Christmas Carol*, Charles Dickens | Fictional |
| Lord Henry Wotton | *The Picture of Dorian Gray*, Oscar Wilde | Fictional |
| Elizabeth Bennet | *Pride and Prejudice*, Jane Austen | Fictional |
| Marcus Aurelius | *Meditations*, Meric Casaubon translation | Real |
| Socrates | Plato's *Phaedrus*, Benjamin Jowett translation | Real |

- **Lines:** each character has 32 training lines and 16 held-out reference lines, 12 to 90 words each. Lines were picked at random from the speech the book attributes to the character. A local model wrote the message each training line answers.
- **Test messages:** 12 modern messages, the same for every character, such as "What do you make of people who stare at their phones all day?" None of them appear in any book, so a reply's topic says nothing about who is speaking.
- **Setups:**

| Setup | System prompt | Soul |
| :--- | :--- | :---: |
| Assistant | "You are a helpful assistant." | Off |
| Name | "You are Sherlock Holmes, from The Adventures of Sherlock Holmes. Stay in character." | Off |
| Name + 8 lines | The name prompt plus 8 of the training lines | Off |
| Soul | "Reply to the user." | On |
| Soul + name | The name prompt | On |

Each soul trained for 96 steps (3 passes over 32 lines) in 75 to 106 seconds. Every soul passed the consolidation gate. Training made the training lines more likely (NLL down by 0.8 to 1.2) and moved the model's outputs by a KL drift of 0.55 to 1.09. General questions stayed at 5/6 for 6 souls, 6/6 for Hamlet and 4/6 for Socrates, against 5/6 for the base model.

## Results

| Setup | Replies flagged as loops | Style match (chance 12.5%, real lines 53%) |
| :--- | :---: | :---: |
| Assistant | 0 of 96 | 12.5% |
| Name | 0 of 96 | 24.0% |
| Name + 8 lines | 0 of 96 | 32.3% |
| Soul | 29 of 96 | 30.2% |
| Soul + name | 29 of 96 | **46.9%** |

**Style match:** StyleDistance, an open style encoder trained to ignore topic, picks which of the 8 characters' held-out lines each reply is closest to. On the characters' own real training lines it picks right 53% of the time; that is the ceiling here, since some voices (Elizabeth Bennet, Lord Henry, Scrooge) sit close together. Leaving out the replies that looped, soul + name still matched 44.8%.

**Pairwise judge:** Gemma-4-26B-A4B saw two replies to the same message and answered which one sounds more like the character, in both A/B orders. A side wins only when both orders agree; otherwise the comparison counts as a tie. Win rate counts a tie as half.

| Comparison (96 each) | Win | Tie | Loss | Win rate |
| :--- | :---: | :---: | :---: | :---: |
| Soul vs assistant | 65 | 26 | 5 | 81% |
| Soul vs name | 0 | 3 | 93 | 2% |
| Soul + name vs name | 31 | 20 | 45 | 43% |
| Soul + name vs name + 8 lines | 33 | 21 | 42 | 45% |
| Name + 8 lines vs name | 34 | 29 | 33 | 51% |

The loops decide most of the soul's losses:

| Soul + name reply | vs name | vs name + 8 lines |
| :--- | :---: | :---: |
| Didn't loop (67) | 55% (29 win, 16 tie, 22 loss) | 60% (32 win, 16 tie, 19 loss) |
| Looped (29) | 14% (2 win, 4 tie, 23 loss) | 12% (1 win, 5 tie, 23 loss) |

By character, soul + name beat the name prompt clearly for Socrates (10 wins, 1 loss), Marcus Aurelius (7 wins, 2 losses) and Elizabeth Bennet (5 wins, 1 loss). It lost for Long John Silver and Scrooge (1 win, 10 losses each) and Hamlet (2 wins, 8 losses). Silver's soul looped in 10 of 12 replies and Hamlet's in 7.

## What this shows

- **The soul carries style.** With no name in the prompt, the soul alone beat a generic assistant 81% of the time with the judge and matched the right character 30% of the time with the style encoder, against 12.5% for the assistant. The frontier raters often found both replies generic, but never preferred the assistant.
- **For famous characters, the name is a strong baseline.** The model already knows how Sherlock Holmes talks. A soul with no name never beat the name prompt, and putting 8 real lines in the prompt helped little: 51% against the name alone with the judge on all pairs, 58% and 67% with the frontier models on 24.
- **Loops are the main failure.** 30% of soul replies repeated a sentence or a line until the token limit; no prompt-only reply did. Without the loops, soul + name beat both prompt baselines with every rater, and by a wide margin with the frontier models. A likely cause is the training recipe: it trains on fixed target text and checks for drift only on the training lines. See [roadmap](roadmap.md).

## Checking the judge

Two frontier models rated a blind sample of 120 of the judged pairs, 3 per character for each comparison: Claude Fable 5.2 (Anthropic) and Gemini 4 Neon (Google). They got the judge's question plus one real line by the character, and answered A, B or equal. They didn't see which setup wrote which reply, and each rated every pair once, in one random order. What they saw: [`pairs_v2_blind.md`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/pairs_v2_blind.md). Their answers, with a short reason for each, are in `benchmarks/roleplay/ratings_v2_*.json`.

| Raters | Same verdict | Cohen's kappa |
| :--- | :---: | :---: |
| Fable and Neon | 85% | 0.75 |
| Gemma-4 judge and Fable | 59% | 0.35 |
| Gemma-4 judge and Neon | 60% | 0.37 |

Kappa corrects agreement for chance: 0 is chance, 1 is full agreement. The two frontier models agree with each other far more than either agrees with the judge. Neon comes from the same company as Gemma-4 but sides with Fable. In 26 of the 120 pairs the judge gave different answers in the two A/B orders, which counts as a tie; in 15 of those, both frontier models picked the same side.

Win rate of the tested setup on these 120 pairs (24 per comparison):

| Comparison | Gemma-4 judge | Fable | Neon |
| :--- | :---: | :---: | :---: |
| Soul vs assistant | 79% | 71% | 65% |
| Soul vs name | 0% | 0% | 0% |
| Soul + name vs name | 40% | 62% | 62% |
| Soul + name vs name + 8 lines | 42% | 62% | 42% |
| Name + 8 lines vs name | 65% | 58% | 67% |

Split by whether the soul + name reply looped (wins, ties and losses for soul + name):

| Soul + name reply | Against | Gemma-4 judge | Fable | Neon |
| :--- | :--- | :---: | :---: | :---: |
| Didn't loop | Name (18 pairs) | 5 / 6 / 7 | 14 / 0 / 4 | 15 / 0 / 3 |
| Didn't loop | Name + 8 lines (15 pairs) | 6 / 5 / 4 | 13 / 0 / 2 | 10 / 0 / 5 |
| Looped | Name (6 pairs) | 1 / 1 / 4 | 1 / 0 / 5 | 0 / 0 / 6 |
| Looped | Name + 8 lines (9 pairs) | 0 / 3 / 6 | 2 / 0 / 7 | 0 / 0 / 9 |

- **The direction holds.** All three never preferred a soul with no name over the name prompt (0 of 24), and all three marked down replies that looped.
- **The judge undercounts clean soul replies.** Where soul + name didn't loop, the frontier models preferred it to the name prompt in 14 and 15 of 18 pairs; the judge in 5, with 6 ties. With 18 pairs, 14 of 18 (78%) has a 95% interval of about 55% to 91%.
- **The soul alone is often still generic.** Against the assistant, the frontier models never preferred the assistant, but called 14 and 17 of 24 pairs equal, with reasons such as "both are generic assistant essays".
- **By character,** both frontier models mostly preferred soul + name for Holmes, Elizabeth Bennet, Marcus Aurelius and Socrates, and mostly preferred the prompts for Hamlet, Lord Henry and Long John Silver, whose soul replies looped in 4 of 6 sampled pairs each.

The Gemma-4 judge stays as the local judge, since it runs offline on every reply. Its win rates above are best read as conservative for replies that don't loop.

## Limits

- One model (Qwen3.6), one run, greedy decoding, 12 messages per character.
- No person rated the replies. Two frontier models stand in on a 120-pair sample, each rating each pair once in one order; they saw one real line per character, which the judge didn't.
- Training messages were written by a local model, not taken from the books.
- Famous characters favor the name prompt. Original characters, whose voice the model can't know from a name, are the case a soul is built for and are not measured here.
