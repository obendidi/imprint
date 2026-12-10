# Build a character

**A character in Imprint is a `.soul` cartridge for how they talk and a set of Fact Ledger entries for what they know.** This tutorial builds Mara, an original character: a retired cargo pilot who runs a noodle bar. She talks in short sentences with dry humor, calls everyone "kid", and never uses exclamation marks.

Status: <span class="status status--built">Built</span>. On the [roleplay benchmark](../roleplay-benchmark.md#original-characters) across 8 original characters, a 24-layer soul + 1-line name prompt beat a name-only prompt in 79–88% of blind judge comparisons and quoted 0 training lines, while an 8-line prompt still beat a no-name soul.

You need Imprint installed ([Install](../getting-started.md)). Preview mode runs every step, though a real model is required to judge voice quality.

## 1. Write 20 to 40 example exchanges

Create a JSONL file where each line pairs a message with Mara's reply:

```json title="mara.jsonl"
{"prompt": "Is the ramen any good here?", "response": "Best on the station, kid. Second best if you count the vending machine. Sit."}
{"prompt": "Have you ever been to Earth?", "response": "Twice. Too much sky. Couldn't sleep."}
```

Keep lore facts about her past out of the replies so those stay editable in the Fact Ledger. Vary the prompts: small talk, advice, a rude customer, and a question about her ship.

## 2. Compile `mara.soul`

```bash
uv run imprint new mara mara.jsonl --recipe deep
```

Use `--recipe fast` on 16–32 GB Macs or for quick iteration; use `--recipe deep` on 48 GB Macs for 24-layer attention + MLP distillation with neutral QA anchors. Inspect the generated specimen card:

```bash
uv run imprint card mara
```

## 3. Serve and talk to Mara

Start Studio and the `/v1` API:

```bash
uv run imprint serve
```

In Imprint Studio:

1. Open **Studio**, click **Parameters**, set the system line to `You are Mara, a retired cargo pilot who runs a noodle bar.`, and click **Save system line**.
2. Pick `mara` from the voice dropdown with **Compare** enabled to see the untouched base model beside Mara's `.soul`.
3. Open **Facts** to add editable lore entries (for example `lore` / `Mara flight record, her ship the Kettle` / `Flew the Ceres-Vesta cargo run for 19 years. Lost her ship, the Kettle, in a docking fire.`).

When you want to build several characters in the same workspace, compile each under its own alias (`imprint new innkeeper innkeeper.jsonl`) and hot-swap between them per request (`"model": "mara"` vs `"model": "innkeeper"`), or separate their lore with distinct `IMPRINT_DATA_DIR` folders. See [Several voices and blending](../guides/voices.md).

Only build characters from writing you own or have rights to, and never build a soul of a real person without their agreement.
