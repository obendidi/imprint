# Several voices and backups

**Each data folder holds one voice: its soul, facts, corrections, chat history and system line.** To keep several voices, give each its own folder. To back one up or move it to another Mac, copy the folder.

## One folder per voice

```bash
IMPRINT_DATA_DIR=./data/work uv run imprint       # your work voice
IMPRINT_DATA_DIR=./data/mara uv run imprint       # a character
```

The app holds one active imprint at a time, so switching voices means restarting with another folder. Switching per message is on the [roadmap](../roadmap.md).

Keep folders separate rather than mixing voices in one: training on mixed styles averages them into a blurry soul.

## Back up and restore

Stop the app, then copy the folder:

```bash
cp -R ./data/work ~/Backups/imprint-work-2026-12-04
```

To restore, copy it back and start the app with `IMPRINT_DATA_DIR` pointing at it. The same works to move a voice to another Mac, as long as the same models and calibration bundle are installed there.

The folder holds everything: see [Data folder](../reference/data-folder.md) for what each file is.

## Export as JSON

*Download soul + data (JSON)* in *Soul & portability*, or `GET /api/export/soul`, returns one JSON file with:

- your profile and system line
- all facts
- all corrections and example replies
- the 1 KB hub soul (`soul`), if one exists

It does not include the trained adapter's weights (`data/imprints/*.npz`). There is no import yet, so use the folder copy to restore a voice, and the JSON to read or share what is in it.

## Share a soul

The hub soul is one file, `data/imprints/soul.json`, 1.6 KB of JSON holding 1 KB of numbers. Its format is documented in [Soul file format](../reference/soul-format.md). It only works with the same calibration bundle it was made with.

A soul copies a writing style. Share only souls of your own voice, or of people and characters you have the rights and agreement for.
