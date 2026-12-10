# Your first soul

**This tutorial takes you from a fresh install to a compiled `.soul` cartridge you can test in Imprint Studio, chat with in the terminal, and serve over `/v1`.** You can run every step in preview mode (`IMPRINT_ENGINE=mock`) with zero download first, then repeat with a real model.

Before you start:

- Install Imprint and run `uv run imprint init`: see [Install](../getting-started.md).
- Gather 4 to 36 example replies written in the voice you want (your own messages, emails, or notes—not rules describing the voice).

## Option A: Voice-first CLI (fastest)

### 1. Save example replies in a text file

Separate replies with a line containing only `---` (or use `.jsonl` with `{"prompt": "...", "response": "..."}`):

```text title="my-voice.txt"
Ship the smallest patch today and schedule the refactor for Monday.
- Keeps the blast radius under 40 lines.
- Unblocks QA before 17:00.
Next step: open the PR and tag Sam.
---
No. Two blockers left: auth migration and load test.
Next step: freeze scope until Monday.
```

### 2. Dry-run and compile the `.soul`

```bash
uv run imprint new my-voice my-voice.txt --dry-run
uv run imprint new my-voice my-voice.txt --recipe fast
```

`--dry-run` checks how many examples were parsed and confirms secrets were scrubbed. Removing `--dry-run` compiles the `.soul` cartridge, generates its 8-question `card.md` specimen sheet, and installs it under the alias `my-voice`.

### 3. Inspect the specimen card and chat

```bash
uv run imprint card my-voice
uv run imprint chat my-voice
```

Inside `imprint chat`, type `/base` to compare against the untouched base model, `/soul my-voice` to switch back, or `/fix <preferred reply>` to queue a rewrite for `imprint sleep`.

### 4. Serve over OpenAI `/v1` and Studio

```bash
uv run imprint serve
```

Open <http://127.0.0.1:8765> for Imprint Studio, or send OpenAI SDK requests to `http://127.0.0.1:8765/v1/chat/completions` with `"model": "my-voice"`.

---

## Option B: Imprint Studio UI

### 1. Start Studio

=== "Preview mode (zero download)"

    ```bash
    IMPRINT_ENGINE=mock uv run imprint ui
    ```

=== "Real model"

    ```bash
    uv run imprint ui
    ```

Open <http://127.0.0.1:8765>.

### 2. Compile a `.soul` cartridge or run Voice setup

- **For an immutable `.soul` cartridge:** open **Souls**, click **New soul**, give it a lowercase alias (for example `founder`), click **Founder preset** or paste `---`-separated replies, choose `Fast` or `Deep`, and click **Compile soul**. The compile job runs asynchronously; once complete, click the row to inspect its architecture and 8-question specimen card, then click **Test in Studio**.
- **For the guided workbench setup:** open **Train**, switch to the **Voice setup** tab, describe the voice and paste at least 4 messages (or click **Load Founder Voice preset**), click **Review training pairs**, then **Train adapter**.

### 3. Compare base vs soul live in Studio

Open **Studio**, pick your soul from the voice dropdown (or leave it on `Active adapter (workbench)`), keep **Compare** selected, and send a message.

![The same question answered by the base model and by the soul](../assets/chat-compare.png)

Left shows the untouched base model; right shows the same model with your soul active. Click **Blend** in the toolbar to mix 2 to 4 compatible `.soul` cartridges with live weight sliders.

### 4. Edit a reply and run Sleep consolidation

Whenever a reply sounds off, click **Edit reply** on the card, rewrite it in the target voice, and click **Queue correction**. After 3 to 5 edits, open **Train → Sleep consolidation** and click **Consolidate**. The eval gate rolls back automatically if the update hurts likelihood or exceeds the KL ceiling.

### 5. Add and delete a fact

Open **Facts**, add an entry (for example `person` / `Sara (sister)` / `Birthday 14 March. Lives in Lyon.`), and ask about it in **Studio** with **Facts** checked. Delete the row and ask again: it is gone immediately because facts are never trained into weights.

## Next

- Serve and blend multiple voices: [Several voices and blending](../guides/voices.md).
- Export a `.soul` to run on Linux, Windows, or NVIDIA GPUs: [Run a soul in llama.cpp](../guides/llama-cpp.md).
- Build a fictional character: [Build a character](character.md).
