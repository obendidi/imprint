# Imprint

**Imprint gives an open-weights AI model a personality you own.** It stores your voice, habits and judgment in a 1 KB file that runs on your own Mac and moves with you when you switch to a different model.

## The problem it solves

Most personal assistants learn who you are from a long text profile pasted at the top of every conversation ("be concise, I hate filler, my kids are called..."). That approach has three costs:

1. **It is paid on every message.** The profile is re-read each turn. In Imprint's benchmark, a written style profile cost 155 prompt tokens per message against 40 for a 5-word prompt.
2. **It fades.** Models follow a pasted profile less and less as a chat gets longer. One 2025 study (PrefEval) measured only 27–37% adherence to implied preferences without reminders.
3. **It is tied to one model.** Tuning for one model rarely carries over when you upgrade to the next.

## The idea in one picture

Imprint splits "knowing you" into three parts and keeps each in the place it works best:

| Part | What it holds | Where it lives | Why there |
| :--- | :--- | :--- | :--- |
| **Soul** | How you write and decide: tone, length, formatting, habits | A 1 KB vector (256 numbers) that generates a small weight adapter | Style is fuzzy and stable; weights hold it without costing prompt tokens |
| **Fact ledger** | Things that must be exact or deletable: names, dates, numbers, notes, screenshots | A local SQLite database, searched when you ask something | Facts change and must be citable; weights blur them and can't forget cleanly |
| **Sleep consolidation** | Your corrections to the model's replies | A local training pass that updates the soul | You teach by editing replies, and an automatic check rolls back any update that makes things worse |

Think of the soul like a color profile for a monitor. Every screen shows colors a little differently, so each one is calibrated once against a shared standard, and any image then looks right on all of them. Imprint calibrates each model once against a shared space, so your 1 KB soul can steer different models toward the same voice.

## What works today

All numbers below were measured on an Apple M4 Pro (48 GB) with 4-bit MLX models and $0 of cloud compute. The "style score" is a 4-point checklist for one target voice: no filler, conclusion in the first line, short bullets, and an explicit `Next step:` line.

- **Your voice without a long prompt.** On `Qwen3.6-35B-A3B`, a soul trained on 36 example replies raised the style score on 8 unseen questions from 0.50 to 0.94, using a 5-word system prompt. A hand-written 155-token profile scored 1.00. General knowledge checks stayed at 6/6.
- **Survives a model change.** The same soul, kept frozen, raised the style score of `Gemma-4-26B-A4B` (a different model family) from 0.56 to 0.91. Only a thin per-model layer was retrained for this.
- **No training at all on the new model (research pipeline).** The Platonic Soul Protocol moves souls between 3 model families with 0 training steps on your data. On 4 personas it had never seen, the steered model picked the right persona's real replies 78% of the time (chance is 25%).
- **A starting soul from 4 messages.** The same pipeline estimates a new person's soul from 4 sample messages in 36 ms on CPU.
- **Off means off.** With the soul turned off, the model's outputs match the original model exactly (measured drift 0.0).

These results have real limits, covered in [Limits and status](status.md). Two to know up front: the zero-training model switch and the 4-message start run in the research scripts, not yet in the app, and the style score is a simple checklist, not human judgment.

## Where to go next

<div class="grid cards" markdown>

- **Understand the idea:** [Vision](vision.md) covers what changes when your AI's personality is a file you own.
- **See what it unlocks:** [Use cases](use-cases/index.md) across fields, with a deep dive on [roleplay and characters](use-cases/roleplay.md).
- **Run it:** [Getting started](getting-started.md) takes about 3 minutes in preview mode, or longer if you download the full models.
- **Check the evidence:** [Results](moe-benchmarks.md), [Platonic Soul results](platonic-soul-results.md) and the [research background](research-synthesis.md).

</div>
