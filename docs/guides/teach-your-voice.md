# Teach it your voice

**You give Imprint examples of replies you like, and sleep consolidation trains them into the soul.** There are three ways to supply examples, and you can mix them.

## 1. The onboarding wizard

Best for a first soul.

1. Open *Onboarding wizard*.
2. Describe how you decide, how you format replies and what annoys you in AI answers ("Certainly!", emoji piles, vague adjectives). Paste a few messages you wrote. Or click *Load Founder Voice preset (36 pairs)* to try a ready-made voice.
3. Click *Synthesize profile pack*. Imprint turns your answers into training pairs (a question and the reply you would want). Review them.
4. Click *Bake into 1 KB z_user*. This runs a first consolidation and shows the loss curve.
5. Click *Test in A/B Chat* to compare the base model with your soul.

## 2. Import writing you already have

Best when you have a lot of your own text.

```bash
uv run python scripts/import_messages.py ~/notes/my-replies.md ~/exports/pairs.jsonl
```

Two formats are accepted:

=== "JSONL (question and reply)"

    One pair per line. `response` or `preferred_response` holds your reply; `prompt` is optional.

    ```json
    {"prompt": "Can we ship Friday?", "response": "No. Two blockers left:\n- auth migration\n- load test\nNext step: decide Monday."}
    ```

=== "Markdown or text"

    Samples separated by a line containing only `---`. Each sample must be at least 20 characters. They are stored as replies to a generic "reply in my voice" prompt.

    ```text
    Short answer: no. The migration isn't done and nobody has load-tested it.
    ---
    Merci pour le retour. On garde la version actuelle jusqu'à lundi.
    ```

Duplicates are skipped. Imported samples go into the corrections queue; run a consolidation to train them in.

## 3. Correct replies as you chat

Best for ongoing tuning.

On any reply in *Chat & A/B compare*, click *Edit & teach weights* and write what you would have said. You can also add a pair by hand in *Sleep consolidation* with *Save pair*.

## Run sleep consolidation

Open *Sleep consolidation* and click *Consolidate into weights*, or call the API:

```bash
curl -X POST http://127.0.0.1:8765/api/consolidate \
  -H 'Content-Type: application/json' \
  -d '{"mode": "z_only", "steps": 32}'
```

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `mode` | `source` | What can change. `source` trains the soul, the generator core and the alignment layer (use it for the first soul). `z_only` changes only the 1 KB soul (use it for later updates). `port` changes only the alignment layer (used for model switches). |
| `steps` | 32 | Training steps, between 2 and 120. |
| `lr` | 0.0004 | Learning rate. |
| `kl_weight` | 0.04 | How strongly drift from the base model is penalized. |

Each run reports four numbers:

- `nll_before` and `nll_after`: how surprised the model is by your preferred replies. Lower after is better.
- `kl_drift`: how far the model moved from its base behavior.
- `promoted`: whether the new soul was kept.

The new soul is kept only if `nll_after` is no worse than `nll_before` and `kl_drift` stays under the ceiling. Otherwise the previous soul is restored automatically. Corrections used in a kept run are marked as consumed.

A kept run also refreshes your 1 KB hub soul from the same example replies, if the calibration data is installed. The response's `soul` field shows it, and `soul_error` says why it was skipped. That hub soul is what a [0-step model switch](switch-models.md) carries.

## Tips

- **Write the replies, not rules about them.** The soul learns only from example replies; descriptions in the wizard are turned into example pairs first.
- **Keep examples consistent.** Mixed styles average into a blurry soul. Use separate data folders (`IMPRINT_DATA_DIR`) for separate voices.
- **Keep facts out of examples.** Put names, dates and numbers in the [fact ledger](facts.md) instead, so they stay exact and deletable.
- **Use `z_only` after the first soul.** It changes only the 256 numbers of the soul, the smallest update available.
