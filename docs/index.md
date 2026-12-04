# Imprint

**Your AI's voice in a 1 KB file you own.** Imprint makes an open-weights model reply in the voice you want, keeps facts in a database you can edit, and keeps that voice when you switch models.

![The same question answered by the base model (left) and by the same model with a soul loaded (right)](assets/demo.gif)

<small>Recorded in the app on Qwen3.6-35B-A3B (4-bit) on an M4 Pro, fact ledger off. Real output, not preview mode.</small>

**No AGENTS.md, no writing skill.** The whole system prompt is `You are a personal assistant.` The soul is learned from example replies in that voice instead of written rules, to capture the subtleties you want your model to have that are hard to put in a skill or agent config.

<div class="grid cards" markdown>

-   **Try it**

    ---

    [Install](getting-started.md) and run preview mode with no download, then build [your first soul](tutorials/first-soul.md) or [a character](tutorials/character.md).

-   **Understand it**

    ---

    [Vision](vision.md) covers what changes when your AI's personality is a file you own. [How it works](how-it-works.md) explains the parts.

-   **Check the evidence**

    ---

    [Results](results.md) has every measured number and how to reproduce it. [Limits and status](status.md) has what doesn't work yet.

</div>

## The problem it solves

Most personal assistants learn who you are from a long text profile pasted at the top of every conversation ("be concise, I hate filler, my kids are called..."). That approach has three costs:

1. **It is paid on every message.** The profile is re-read each turn. In Imprint's benchmark, a written style profile cost 155 prompt tokens per message against 40 for a 5-word prompt.
2. **It fades.** Models follow a pasted profile less and less as a chat gets longer. One 2025 study (PrefEval) measured only 27–37% adherence to implied preferences without reminders.
3. **It is tied to one model.** Tuning for one model rarely carries over when you upgrade to the next.

## The idea in one picture

Imprint splits "knowing you" into three parts and keeps each in the place it works best:

| Part | What it holds | Where it lives | Why there |
| :--- | :--- | :--- | :--- |
| **Soul** | How the model should write and decide: tone, length, formatting, habits | A 1 KB vector (256 numbers) that generates a small weight adapter | Style is fuzzy and stable; weights hold it without costing prompt tokens |
| **Fact ledger** | Things that must be exact or deletable: names, dates, numbers, notes, screenshots | A local SQLite database, searched when you ask something | Facts change and must be citable; weights blur them and can't forget cleanly |
| **Sleep consolidation** | Your corrections to the model's replies | A local training pass that updates the soul | You teach by editing replies, and an automatic check rolls back any update that makes things worse |

Think of the soul like a color profile for a monitor. Every screen shows colors a little differently, so each one is calibrated once against a shared standard, and any image then looks right on all of them. Imprint calibrates each model once against a shared space, so your 1 KB soul can steer different models toward the same voice.

## What works today

All numbers below were measured on an Apple M4 Pro (48 GB) with 4-bit MLX models and $0 of cloud compute. The "style score" is a 4-point checklist for one target voice: no filler, conclusion in the first line, short bullets, and an explicit `Next step:` line.

- **The voice you want without a long prompt.** On `Qwen3.6-35B-A3B`, a soul trained on 36 example replies raised the style score on 8 unseen questions from 0.50 to 0.94, using a 5-word system prompt. A hand-written 155-token profile scored 1.00. General knowledge checks stayed at 6/6.
- **Survives a model change.** The same soul, kept frozen, raised the style score of `Gemma-4-26B-A4B` (a different model family) from 0.56 to 0.91. Only a thin per-model layer was retrained for this.
- **Early research: no training at all on the new model.** The Platonic hub moves souls between model families with 0 training steps on your data. On 4 personas it had never seen, the steered model rated the right persona's real replies as the most likely 78% of the time (chance is 25%). In generated text the effect is weaker: a per-persona format checklist scored 0.175 out of 1 on Gemma-4 (8 replies).
- **A starting soul from 4 messages.** Cold start estimates a new person's soul from 4 sample messages in about 35 ms on CPU.
- **Off means off.** With the soul turned off, the model's outputs match the original model exactly (measured drift 0.0).

These results have real limits, covered in [Limits and status](status.md). Two to know up front: the zero-training switch steers Gemma-4 and Llama-3.2 but not Qwen3.6, and the style score is a simple checklist, not human judgment.

What it could unlock beyond a personal assistant, from tutoring to game characters, is on [What it unlocks](use-cases/index.md), with a deep dive on [roleplay and characters](use-cases/roleplay.md).
