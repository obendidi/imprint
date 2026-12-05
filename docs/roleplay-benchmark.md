# Roleplay benchmark

**On 8 famous characters, souls trained on 32 real lines from each character's book carry the character's style, and with the current training settings 6% of their replies loop, down from 30% in the first run. A soul used with the character's name beat the name prompt alone in 57% of blind comparisons by a judge model from another family, up from 43%. With no name, the soul lost 95 of 96 comparisons to a prompt holding 8 of the character's real lines.** The same gap shows on 8 original characters the model can't recognize. Training the soul with context distillation, which teaches it to answer the way the model does with lines in its prompt, beat the standard soul in 89 of 96 head-to-head comparisons and never looped, but still lost to the 8-line prompt in 92 of 96.

Measured on an Apple M4 Pro (48 GB) with `Qwen3.6-35B-A3B` (4-bit MLX), greedy decoding, replies capped at 160 tokens. Current run (2026-12-05, KL weight 0.3): [replies](https://github.com/obendidi/imprint/blob/main/docs/roleplay/generations_qwen36_kl03.json) and [judge scores](https://github.com/obendidi/imprint/blob/main/docs/roleplay/judge_qwen36_kl03.json). First run (2026-12-04, KL weight 0.03): [replies](https://github.com/obendidi/imprint/blob/main/docs/roleplay/generations_qwen36.json), [judge scores](https://github.com/obendidi/imprint/blob/main/docs/roleplay/judge_qwen36.json) and [frontier ratings](https://github.com/obendidi/imprint/blob/main/docs/roleplay/raters_qwen36.json). How to rerun it: [Run the benchmarks](guides/benchmarks.md#roleplay-benchmark).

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
| 8 lines, no name | "Reply to the user." plus "Reply in the same voice as these lines you have said:" and 8 of the training lines | Off |
| Soul | "Reply to the user." | On |
| Soul + name | The name prompt | On |

The 8 lines with no name are the prompt-only way to give a model a voice it can't know from a name, so they are the baseline that matters for original characters.

Each soul trained for 96 steps (3 passes over 32 lines) in 75 to 106 seconds, with a KL weight of 0.3: each step's loss includes how far the soul moves the model's predictions from the base model's on that line. Every soul passed the consolidation gate. Training made the training lines more likely (NLL down by 0.8 to 1.2) and moved the model's outputs by a KL drift of 0.35 to 0.66. Every soul answered 5 of 6 general questions, like the base model.

## Results

| Setup | Replies flagged as loops | Replies that recite the lines | Style match (chance 12.5%, real lines 53%) |
| :--- | :---: | :---: | :---: |
| Assistant | 0 of 96 | 0 of 96 | 12.5% |
| Name | 0 of 96 | 0 of 96 | 24.0% |
| Name + 8 lines | 0 of 96 | 3 of 96 | 32.3% |
| 8 lines, no name | 0 of 96 | 51 of 96 | 53.1% |
| Soul | 11 of 96 | 0 of 96 | 30.2% |
| Soul + name | 1 of 96 | 0 of 96 | 53.1% |

**Loops:** a reply is flagged when a line repeats 3 or more times, 3 or more empty bullets come in a row, or more than 25% of its word triples repeat.

**Reciting:** a reply recites when more than 25% of its 6-word sequences appear word for word in the character's training lines. The souls copy none; the prompt with 8 lines and no name often answers by stitching those lines together.

**Style match:** StyleDistance, an open style encoder trained to ignore topic, picks which of the 8 characters' held-out lines each reply is closest to. On the characters' own real training lines it picks right 53% of the time; that is the ceiling here, since some voices (Elizabeth Bennet, Lord Henry, Scrooge) sit close together. Copied lines count as a match too, so the 8-lines score is partly recitation.

**Pairwise judge:** Gemma-4-26B-A4B saw two replies to the same message and answered which one sounds more like the character, in both A/B orders. A side wins only when both orders agree; otherwise the comparison counts as a tie. Win rate counts a tie as half.

| Comparison (96 each) | Win | Tie | Loss | Win rate |
| :--- | :---: | :---: | :---: | :---: |
| Soul vs assistant | 45 | 45 | 6 | 70% |
| Soul vs 8 lines, no name | 0 | 1 | 95 | 1% |
| Soul vs name | 0 | 0 | 96 | 0% |
| Soul + name vs name | 37 | 35 | 24 | 57% |
| Soul + name vs name + 8 lines | 41 | 26 | 29 | 56% |
| Name + 8 lines vs name | 34 | 29 | 33 | 51% |

By character, soul + name beat the name prompt for Holmes (6 wins, 1 loss), Long John Silver (7 wins, 3 losses), Socrates (6 wins, 2 losses) and Elizabeth Bennet (6 wins, 3 losses), and was even or behind for Hamlet, Lord Henry, Scrooge and Marcus Aurelius.

## Fixing the loops

In the first run, with a KL weight of 0.03, 58 of 192 soul replies looped (30%), and a looped soul + name reply won only 14% of its comparisons. The loops came from training the soul too hard on short lines: the lines average 42 words, and once a reply ran past that length, the soul repeated itself until the token limit.

Several fixes were tried on 4 development characters (Silver, Hamlet, Lord Henry, Socrates; 96 soul replies per change), then the chosen one was rerun on all 8. Training on the GPU isn't deterministic: three runs of the old settings gave 37 to 41 looped replies, and judge win rates varied by about 10 points.

| Change (development characters) | Looped (of 96) | Soul vs assistant | Soul + name vs name |
| :--- | :---: | :---: | :---: |
| First-run settings (3 runs) | 37 to 41 | 70% to 81% | 40% to 41% |
| KL weight ×3 (0.09) | 25 | 77% | 53% |
| **KL weight ×10 (0.3), chosen** | **5** | 73% | 60% |
| KL weight ×30 (0.9) | 0 | 60% | 64% |
| Half the steps | 10 | 63% | 53% |
| End-of-reply token weighted ×8 | 15 | 91% | 39% |
| Also train on the soul's own sampled replies (on-policy), scored by the model with 8 lines in its prompt | 19 | 77% | 59% |
| Train only on the soul's own replies | 60 | not judged | not judged |
| Context distillation (see below) | 0 | 95% | 56% |

Training only on its own replies made 2 of the 4 souls collapse. A KL weight of 0.3 removed most loops without changing how well the soul fits the real lines (NLL on the training lines within 0.13 of the first run), and the result held on the 4 characters not used to choose it:

| | First run (KL 0.03) | Current (KL 0.3) |
| :--- | :---: | :---: |
| Looped soul replies, all 8 characters | 58 of 192 | 12 of 192 |
| Looped soul replies, 4 held-out characters | 21 of 96 | 5 of 96 |
| Soul + name vs name | 43% | 57% |
| Soul + name vs name, held-out characters | 46% | 56% |
| Soul + name vs name + 8 lines | 45% | 56% |
| Soul + name style match | 46.9% | 53.1% |
| Soul vs assistant | 81% | 70% |
| KL drift | 0.55 to 1.09 | 0.35 to 0.66 |

The fix costs some voice when there is no name: soul vs assistant fell from 81% to 70%, mostly to ties. Without a name, many replies fall back to the assistant voice, such as "I am an artificial intelligence, so I do not have feelings".

**The app's training settings looped too.** The app trains for 32 steps at a learning rate of 4e-4. With its old KL weight of 0.04, souls for the development characters looped in 12 of 96 replies; with 0.3, in 1 of 96, with soul vs assistant at 63% against 72% (within the run-to-run spread). The app now defaults to 0.3. Its training adds a self-distillation term when the profile has a style summary, which these runs didn't use.

### Context distillation

The 8-lines prompt shows what the soul should do. Context distillation trains the soul to answer the way the model does with lines in its prompt, so the prompt can be dropped: the base model, given 8 random real lines and an instruction not to quote them, answers 48 everyday messages (none of them test messages) twice. The soul, with only "Reply to the user.", learns to match the base model's next-token probabilities on those replies.

On the 4 development characters (one run each):

| Context distillation | 96 steps (1 pass) | 288 steps (3 passes) |
| :--- | :---: | :---: |
| Looped replies (of 96) | 0 | 2 |
| Soul vs assistant | 95% | 100% |
| Soul vs 8 lines, no name | 8% | 12% |
| Soul + name vs name | 56% | 65% |
| General QA (4 souls) | 20/24 | 18/24 |
| Training time per character | 7.5 minutes | 13 minutes |

Neither copied the training lines. Longer training helped, so the original characters below use 288 steps. The development runs are reproducible with `scripts/lab_soul_loops.py`; numbers for every variant are in [`lab_dev_qwen36.json`](https://github.com/obendidi/imprint/blob/main/docs/roleplay/lab_dev_qwen36.json).

## Original characters

Famous characters let the model lean on what it already knows. To measure the case a soul is built for, 8 original characters were written for this benchmark: a lighthouse keeper, an antiquarian bookseller, a teenage chess player who collects insects, a stage illusionist, a village herbalist, a street vendor with his own slang, a retired astronomer and a school headmistress. Claude Fable 5.2 wrote their lines from character concepts set for it. Each has 32 training lines, with the message each answers, and 16 held-out reference lines: [`originals.json`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/originals.json). The name prompt gives their name and setting ("You are Wenna Trask, from the Saltmarsh Light on the island of Keld. Stay in character."), which says nothing about how they talk. The judge can't know them either, so its question also shows 4 of each character's reference lines.

Two ways of training the soul, on the same 12 test messages (2026-12-05):

- **Standard:** 96 steps on the 32 lines with a KL weight of 0.3, 84 to 109 seconds per character.
- **Context distillation:** 288 steps on the base model's replies to 48 everyday messages given 8 random lines, 12 to 14 minutes per character.

| Original characters | Standard soul | Distilled soul |
| :--- | :---: | :---: |
| Looped replies, soul and soul + name | 4 of 192 | 0 of 192 |
| Soul vs assistant | 80% | 98% |
| Soul vs name prompt | 2% | 23% |
| Soul vs 8 lines, no name | 0% | 2% |
| Soul + name vs name | 76% | 80% |
| Soul + name vs name + 8 lines | 30% | 40% |
| General QA (8 souls) | 40 of 48 | 40 of 48 |

Head to head, the judge preferred the distilled soul to the standard one in 89 of 96 comparisons with no name (5 losses, 2 ties), and in 48 to 29 with the name (19 ties). The same question, from the lighthouse keeper's two souls with no name:

> **What do you make of people who stare at their phones all day?**
>
> *Standard:* "I don't judge them. I see a complex mix of habit, necessity, and human nature. Some people stare at their phones because they're working on it…"
>
> *Distilled:* "They’re just keeping the light on. If you’ve got the wick trimmed, you can burn as long as you like. But if the oil runs out, well, that’s on you. I don’t judge the lamp; I just watch the flame."

The prompts with 8 lines never looped, and recited less than for famous characters: 16 of 96 replies with no name, 22 of 96 with the name. No soul reply recited. The style encoder didn't separate the setups well here: 8 lines with no name matched 38% (real lines 63%), the souls 17% to 25%.

Raw data: [standard](https://github.com/obendidi/imprint/blob/main/docs/roleplay/judge_qwen36_originals.json) and [distilled](https://github.com/obendidi/imprint/blob/main/docs/roleplay/judge_qwen36_originals_distill.json) judge scores, their replies (`generations_qwen36_originals*.json`) and the [head-to-head](https://github.com/obendidi/imprint/blob/main/docs/roleplay/headtohead_qwen36_originals.json).

## What this shows

- **The soul carries style.** Soul + name matched the right character as often as the characters' own real lines do (53%) and beat both prompt baselines with the judge.
- **For famous characters, the name is a strong baseline.** The model already knows how Sherlock Holmes talks. A soul with no name never beat the name prompt.
- **Loops came from training too hard.** Loops fell as the KL weight rose or the steps were halved, and a KL weight of 0.3 cut them from 30% to 6% of soul replies.
- **Context distillation is the better way to train a soul.** On original characters it carried the voice with no name, where the standard soul often answered like the assistant, won 89 of 96 head-to-head comparisons, and never looped.
- **The soul doesn't yet replace example lines in the prompt.** With no name, 8 real lines in the prompt beat the soul in 95 of 96 comparisons for famous characters and 92 to 96 of 96 for original ones. For famous characters the prompt also recites the lines and lets the model recognize who it is (Hamlet's reply mentions Polonius and the arras); for original characters neither explains it. The distillation loss still averaged 0.5 to 0.8 nats per token at the end, so the soul hadn't matched its teacher.

## Checking the judge

This check ran on the first run's replies (KL weight 0.03), before the fix. Two frontier models rated a blind sample of 120 of the judged pairs, 3 per character for each comparison: Claude Fable 5.2 (Anthropic) and Gemini 4 Neon (Google). They got the judge's question plus one real line by the character, and answered A, B or equal. They didn't see which setup wrote which reply, and each rated every pair once, in one random order. What they saw: [`pairs_v2_blind.md`](https://github.com/obendidi/imprint/blob/main/benchmarks/roleplay/pairs_v2_blind.md). Their answers, with a short reason for each, are in `benchmarks/roleplay/ratings_v2_*.json`.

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

- One model (Qwen3.6), greedy decoding, 12 messages per character. One run per setting; training on the GPU isn't deterministic, and judge win rates varied by about 10 points between runs of the same settings.
- The fixes were compared on 4 development characters and confirmed on all 8. Context distillation ran on the development characters and the 8 original characters, not on all 8 famous ones.
- The original characters' lines were written by a language model from set concepts, and the judge saw 4 of their reference lines, which it didn't for famous characters.
- No person rated the replies. Two frontier models stand in on a 120-pair sample of the first run, each rating each pair once in one order; they saw one real line per character, which the judge didn't. The current run has only the local judge.
- Training messages were written by a local model, not taken from the books.
- Famous characters favor the name prompt; original characters remove that, but there are only 8 of them.
