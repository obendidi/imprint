# Your first soul

**This tutorial takes you from a fresh install to a soul trained on messages in the voice you want, then shows you how to check what it changed.** Do it once in preview mode to learn the screens, with no model download. Then do it again with a real model.

Before you start:

- Install Imprint: see [Install](../getting-started.md).
- Collect 4 to 10 messages written in the voice you want. For your own voice, use your chat replies, emails or notes; for a character or a brand, use their lines or answers. Short ones are fine. The soul learns from these, so pick ones that sound the way you want the model to sound.

## 1. Start the app in its own data folder

=== "Preview mode"

    ```bash
    IMPRINT_DATA_DIR=./data/me IMPRINT_ENGINE=mock uv run imprint
    ```

    Replies are canned and training numbers are placeholders. Use it to learn the screens, not to judge results.

=== "Real model"

    ```bash
    IMPRINT_DATA_DIR=./data/me uv run imprint
    ```

    The first request downloads `Qwen3.6-35B-A3B` (20.4 GB) and loads it. Plan for 48 GB of memory.

Open <http://127.0.0.1:8765>. `IMPRINT_DATA_DIR` keeps this soul, its facts and its corrections in `./data/me`, apart from the demo data in `./data`.

## 2. Describe the voice and paste example messages

Open *Onboarding wizard*.

![Step 1 of the onboarding wizard](../assets/wizard.png)

1. Give the imprint a name.
2. Fill in *Decision style*, *Formatting habits* and *Pet peeves to avoid*. Short phrases separated by `;` work best, for example `Answer first; one question at a time`.
3. Paste **at least 4** messages in that voice into the samples box, with a line containing only `---` between them.
4. Leave *Add the 36-example Founder Voice preset* unchecked, unless you want that voice mixed into yours.
5. Click *Synthesize profile pack*.

What the wizard does with each input:

| Input | What it becomes |
| :--- | :--- |
| Your three answers | A one-line style note. During training, a "teacher" copy of the model sees this note in its prompt, and the soul learns to answer that way without it. |
| Each pasted message of 15 characters or more | A training example: a generic request, such as "Give a short update on how things are going.", paired with the message as the reply. |
| The Founder Voice preset checkbox | 36 extra examples in the Founder Voice: conclusion first, short bullets, a `Next step:` line. Off by default. |

!!! note "Paste at least 4 messages"
    With fewer than 4 pasted messages, the wizard asks for more and won't train. A soul from 2 or 3 messages rarely captures the voice.

## 3. Review and train

Step 2 shows how many training examples were made, how many you pasted, and previews the first 4. The total is the number of messages you pasted, plus 36 if you checked the Founder Voice preset.

Click *Train soul*. This saves the pairs and runs a first [sleep consolidation](../guides/teach-your-voice.md#run-sleep-consolidation) on them. Step 3 then shows:

- **Training NLL:** how surprised the model is by the example messages, before and after. Lower after means it learned something.
- **KL drift vs base:** how far the model moved from its original behavior.
- **Eval gate promoted** or **Rolled back:** whether the new soul was kept. A soul is kept only if it made the example messages more likely and stayed within the drift limit.

On the real model, baking 36 example replies for 32 steps took 104 s on an M4 Pro (48 GB), of which 89 s was training and the rest loading the model and refreshing the hub soul. NLL went from 2.92 to 2.15, and the soul was kept. The wizard defaults to 36 steps.

## 4. Compare in chat

Click *Test in A/B Chat*. Ask something the voice would normally answer, such as a question from a colleague or a customer.

![The same question answered by the base model and by the soul](../assets/chat-compare.png)

The left card is the untouched model; the right card is the same model with the soul. Both get the same 5-word system line. The header of each card reads prompt tokens / reply tokens · speed · time.

Uncheck *Use facts from the ledger* when you want to see the soul alone. In one local check, a retrieved fact in the prompt turned the soul's reply into a checklist. With the ledger off, the reply was in the trained voice.

## 5. Correct a reply

When the right card says something the voice wouldn't, click *Edit & teach weights* on it, rewrite the reply the way the voice would, and click *Queue for sleep consolidation*.

![Editing a reply to queue a correction](../assets/edit-reply.png)

Rewrite whole replies, not instructions about them. Do this for 3 to 5 replies before the next step.

## 6. Run sleep consolidation

Open *Sleep consolidation*. Set *Update scope* to *Update (soul only)*, which changes only the 256 numbers of the soul, and click *Consolidate into weights*.

The run trains on everything in the queue and reports the same before and after numbers as the wizard. If the result is worse, the previous soul stays active and nothing is lost. On the real model, a 32-step update took 87 s on an M4 Pro.

A rollback is normal when the queue holds nothing new. In a local check, rerunning the update on the same 36 examples the wizard had used made them slightly less likely (NLL 2.150 to 2.164), and the gate kept the earlier soul. Add your corrections first, then consolidate, then ask your questions again in chat to see the difference.

## 7. Add a fact and delete it

Open *Fact ledger*, add a fact such as `person` / `Sara (sister)` / `Birthday 14 March. Lives in Lyon.`, and click *Add fact*.

![The fact ledger with four stored facts](../assets/fact-ledger.png)

In chat, ask "When is my sister's birthday?". The fact appears as a chip under the reply because it was added to the prompt. Delete the fact and ask again: it is gone from the prompt. Nothing about it was trained into the soul. See [Facts and memory](../guides/facts.md).

## 8. Keep your soul

Everything from this tutorial is in `./data/me`. Copy that folder to back it up, and start the app with `IMPRINT_DATA_DIR` pointing at it to use the soul again. *Download soul + data (JSON)* in *Soul & portability* exports your profile, facts, corrections and the 1 KB hub soul. It does not include the trained adapter's weights. See [Data folder](../reference/data-folder.md).

## Next

- Move the soul to another model family: [Switch models](../guides/switch-models.md).
- Make a starting soul from 4 messages, with no training: [Cold start](../guides/cold-start.md).
- Give a fictional character its own voice and lore: [Build a character](character.md).
