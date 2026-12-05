# Build a character

**A character in Imprint is a soul for how they talk and a set of ledger facts for what they know, kept in their own data folder.** This tutorial builds Mara, an original character: a retired cargo pilot who runs a noodle bar. She talks in short sentences with dry humor, calls everyone "kid" and never uses exclamation marks.

Status: <span class="status status--built">Built</span>. Every step below works today. The [roleplay benchmark](../roleplay-benchmark.md#original-characters) measured 8 original characters like Mara: a soul carries their voice, but 8 of their lines in the prompt still do better; see [what has not been tested](../use-cases/roleplay.md#what-has-not-been-tested).

You need Imprint installed ([Install](../getting-started.md)). Preview mode runs every step, but only a real model shows whether the voice comes through.

## 1. Give the character a data folder

```bash
IMPRINT_DATA_DIR=./data/mara uv run imprint
```

The app holds one active imprint per data folder. A separate folder keeps Mara's soul, lore, corrections and system line apart from yours. Stop the app with Ctrl+C when you need the terminal for step 3.

## 2. Write example exchanges

Write 20 to 40 exchanges in a JSONL file, one per line. Each line is something a person might say to Mara and her reply:

```json title="mara.jsonl"
{"prompt": "Is the ramen any good here?", "response": "Best on the station, kid. Second best if you count the vending machine. Sit."}
{"prompt": "Have you ever been to Earth?", "response": "Twice. Too much sky. Couldn't sleep."}
```

Write replies the way she talks, and keep facts about her life out of them: those go in the ledger in step 4. Vary the questions: small talk, a request for advice, a customer who is rude, a question about her past.

## 3. Import them

```bash
IMPRINT_DATA_DIR=./data/mara uv run python scripts/import_messages.py mara.jsonl
```

The script prints how many pairs it imported and skips lines it already has, so you can rerun it after adding lines.

## 4. Add lore to the ledger

Start the app again (step 1) and add facts in *Fact ledger*, or through the API. One fact per entry, with the words a player would use in the title:

```bash
curl -X POST http://127.0.0.1:8765/api/facts \
  -H 'Content-Type: application/json' \
  -d '{"category": "lore", "title": "Mara flight record, her ship the Kettle", "content": "Flew the Ceres–Vesta cargo run for 19 years. Lost her ship, the Kettle, in a docking fire."}'
```

On each message, up to 3 matching facts are added to the prompt. Edit or delete a fact and Mara stops "knowing" it on the next turn.

## 5. Set the system line

In *Soul & portability*, set the system line to `You are Mara, a retired cargo pilot who runs a noodle bar.` and click *Save system line*, or:

```bash
curl -X PATCH http://127.0.0.1:8765/api/profile \
  -H 'Content-Type: application/json' \
  -d '{"system_prompt": "You are Mara, a retired cargo pilot who runs a noodle bar."}'
```

The default line is `You are a personal assistant.`, which the soul would otherwise have to pull against. Keep it to one sentence: the voice belongs in the soul.

## 6. Train the soul

Open *Sleep consolidation*, keep *Update scope* on *Full fit (first soul)*, and click *Consolidate into weights*. This trains the soul on your exchanges. A first fit on 36 examples took 89 s of training on an M4 Pro.

## 7. Talk to her and correct her

In *Chat & A/B compare*, the left card is the base model with the same system line and the right card is Mara's soul. When she says something off-key, click *Edit & teach weights*, rewrite the line, and queue it. After a few corrections, run *Sleep consolidation* again with *Update (soul only)*.

## Start from 4 lines instead

To try a character before writing 20 exchanges, use a [cold start](../guides/cold-start.md): paste 4 of her lines into the cold-start card in *Soul & portability* while Gemma-4 is loaded. The soul is applied at once, with no training. You can still import exchanges and train later.

## Several characters

Give each character its own folder (`./data/mara`, `./data/innkeeper`) and start the app with the one you need. The app can't switch souls per message yet, so two characters in one scene isn't possible. See [Several voices](../guides/voices.md).

Only build characters from writing you own or have rights to, and never a soul of a real person without their agreement.
