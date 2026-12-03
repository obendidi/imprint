# Roleplay and characters

**For roleplay, Imprint splits a character into two small, separate things: a 1 KB soul for how they talk, and a ledger for what they know.** That addresses three standing problems with AI characters: they drift out of voice in long sessions, their descriptions eat the context window, and they change personality when you switch models.

Status: <span class="status status--built">Built</span>. The pieces exist and were measured on writing personas. No benchmark has tested fictional characters yet. This page separates what was measured from what is an idea.

## How AI roleplay works today

A character is usually a text "card": a description, personality traits, a few lines of example dialogue and a scenario. World details go into a "lorebook", a list of entries pasted into the prompt when a keyword shows up.

That works, with known costs:

| Problem | Why it happens |
| :--- | :--- |
| **The voice fades** | The card sits at the top of a growing prompt. As the story gets longer, the model drifts back to its default assistant voice. |
| **Context fills up** | A detailed card plus lorebook entries can take thousands of tokens every turn, leaving less room for the story itself. |
| **New model, new character** | A card tuned on one model often behaves differently on another, so a model upgrade means rewriting cards. |
| **Voices blend in group scenes** | Several cards in one prompt compete, and characters start to sound alike. |
| **Retcons are messy** | Changing a fact means editing the card and hoping old turns don't contradict it. |

## The Imprint version

| Roleplay piece | Imprint piece | Status |
| :--- | :--- | :--- |
| Personality and way of speaking | **Soul**: 1 KB, loaded as weights, not prompt text | <span class="status status--built">Built</span> |
| Lorebook, backstory, memories | **Fact ledger**: searched each turn, top 3 entries go in the prompt | <span class="status status--built">Built</span> |
| Example dialogue | Training replies for consolidation, or 4 lines for a cold start | <span class="status status--built">Built</span> |
| "She wouldn't say that" | Edit the reply; sleep consolidation folds it into the soul | <span class="status status--built">Built</span> |
| Switching model or backend | Move the soul to the new model | <span class="status status--measured">Measured</span> on writing personas |
| Out-of-character questions | Null-space projection and the gate keep factual answers intact | <span class="status status--measured">Measured</span> on general QA |

## What it unlocks

### Characters that keep their voice across model upgrades

<span class="status status--measured">Measured</span> on writing personas, not on fictional characters.

The character is the soul, not a prompt tuned for one model. With the hub, the same 1 KB file steers `Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B` and `Llama-3.2-3B`. On 4 unseen personas, the moved soul picked out the right persona's real replies 78% of the time with 0 training steps (chance is 25%).

This means a character could outlive the model it was written for and move to a better model the week it ships.

### A character from four lines of dialogue

<span class="status status--measured">Measured</span>, and in the app on Gemma-4 and Llama-3.2.

The cold-start reader turns 1 to 4 sample messages into a starting soul in about 35 ms on a CPU, with no training. On unseen personas it identified the right one 75% of the time, and in the app it made held-out replies more likely on Gemma-4 for all 4 test personas. For a character, those 4 messages could be 4 lines they said in a book draft, a script or a previous session.

### A whole cast for a few kilobytes

<span class="status status--idea">Idea</span>: one active soul at a time in the app today.

At 1 KB per character, a cast of 50 is 50 KB. Because each character's voice lives in its own soul instead of sharing one prompt, a narrator could swap souls per line: the innkeeper's soul for the innkeeper, the villain's for the villain. Swapping 256 numbers is far cheaper than rebuilding a prompt.

This needs per-turn soul switching, which the app does not have yet: it holds one active imprint per data folder.

### Characters that learn from the author or player

<span class="status status--built">Built</span>

When a character says something off-key, you rewrite the line. The correction goes into the queue, and the next sleep consolidation trains it into the soul. Each consolidation is checked automatically: if the character's voice gets worse or the model drifts too far from its base behavior, the soul rolls back.

### Lore you can retcon

<span class="status status--built">Built</span>

Facts about the world and the character's past live in the ledger, not in the weights. Delete or edit an entry and the character no longer "knows" it on the next turn. Nothing was trained into the soul, so nothing needs un-learning. In the research pipeline, entries can also be images, such as a map or a portrait sketch, retrieved by text queries.

One limit: the ledger controls what is *added* to the prompt. The base model still knows general world facts, so a medieval character can still "know" about smartphones unless the prompt or the soul discourages it.

### More room for the story

<span class="status status--built">Built</span>; the saving for characters is an estimate.

In the personal-assistant benchmark, replacing a 155-token style profile with a soul cut the prompt to 40 tokens (74% fewer). Character cards are usually longer than that profile, so the saving should be larger, but this was not measured on cards.

### Character arcs and variations

<span class="status status--idea">Idea</span>

A soul is a file, so you can copy it at each chapter and go back to "before the betrayal" by loading an older copy. That works today by hand.

Because a soul is a list of numbers, two souls could be blended (a character halfway between their younger and older self), or a soul's strength turned up or down. Nobody has tested this. The hub clamps souls to the range it was calibrated on, which limits how extreme a blend can get.

### Game masters and NPCs on small hardware

<span class="status status--idea">Idea</span>

`Llama-3.2-3B` is one of the calibrated families and runs on modest hardware. A game could ship one small model, a narrator soul and a soul per NPC, with quest state in the ledger. Each NPC would add 1 KB to the game files.

## Try it today with the app

The app is built as a personal assistant, so a character takes a few extra steps. This example uses an original character, Mara, a retired cargo pilot who runs a noodle bar: short sentences, dry humor, calls everyone "kid", no exclamation marks.

1. **Start the app with a data folder for this character** (see [Getting started](../getting-started.md) for setup):

    ```bash
    IMPRINT_DATA_DIR=./data/mara uv run imprint
    ```

2. **Write 20 to 40 example exchanges** in a JSONL file, one per line:

    ```json
    {"prompt": "Is the ramen any good here?", "response": "Best on the station, kid. Second best if you count the vending machine. Sit."}
    {"prompt": "Have you ever been to Earth?", "response": "Twice. Too much sky. Couldn't sleep."}
    ```

3. **Import them** into the same data folder:

    ```bash
    IMPRINT_DATA_DIR=./data/mara uv run python scripts/import_messages.py mara.jsonl
    ```

4. **Add lore** to the ledger, one fact per entry:

    ```bash
    curl -X POST http://127.0.0.1:8765/api/facts \
      -H 'Content-Type: application/json' \
      -d '{"category": "lore", "title": "Mara flight record", "content": "Flew the Ceres–Vesta cargo run for 19 years. Lost her ship, the Kettle, in a docking fire."}'
    ```

5. **Run sleep consolidation** from the *Sleep consolidation* tab of the workbench (or `POST /api/consolidate`). This trains the soul on your examples.
6. **Chat with A/B compare on.** The left card is the base model, the right one is Mara's soul. Edit any reply that sounds wrong and consolidate again.

Two more things help a character:

- **Set the system line** in *Soul & portability* (or `PATCH /api/profile`), for example `You are Mara, a retired cargo pilot who runs a noodle bar.` The default line is `You are a personal assistant.`, which the soul would otherwise have to pull against.
- **To start without training**, paste 4 of Mara's lines into the cold-start card while Gemma-4 is loaded. The soul applies at once; you can still consolidate later.

The app holds one imprint at a time, so give each character its own data folder: its soul, facts, corrections and system line stay apart.

## What has not been tested

Be careful with claims beyond the measured results. These are open:

- **Fictional characters.** The calibration and test personas are writing styles and formats (a formal memo, a Socratic coach, a tactical SITREP, a Spanish essayist), not characters with a backstory, a dialect or an archaic way of speaking. A hub calibrated on character voices may work better for roleplay.
- **Long sessions.** No test has run 100+ turns to measure voice drift with a soul versus a card.
- **Group scenes.** Several characters in one conversation have not been tried.
- **Generated text after a 0-step move.** The 78% identification is measured on how likely the model finds each persona's real replies. On Gemma's generated text after a 0-step move, a per-persona format checklist scored 0.175 out of 1 (8 replies), so the voice shows up only partly in what the model writes.
- **Greedy decoding loops.** With a hub soul on Gemma-4 at temperature 0 (the chat default), some souls make the model repeat a token or a list. This happened for 2 of 8 training personas in the research runs and for 1 of 8 souls in the app check. Whether sampling avoids it is untested.
- **Safety behavior.** The safety checks measure factual QA. Whether a strong character soul changes the base model's refusals has not been measured.

## Consent

A soul can copy someone's writing style from a few messages. Build character souls from text you wrote or have rights to, and do not build souls of real people without their agreement.
