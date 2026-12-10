# Several voices and blending

**One Imprint data folder holds an entire registry of `.soul` cartridges.** You can switch between installed voices per request in microseconds, blend up to four voices in weight space, and share or back up individual voices as self-contained `.soul` files.

## Manage multiple souls in one workspace

Install or compile as many `.soul` cartridges as you need into one data folder:

```bash
uv run imprint new founder founder-replies.txt --recipe fast
uv run imprint new wenna wenna-replies.txt --recipe deep
uv run imprint souls add ./french.soul --name french
uv run imprint souls ls
```

In Imprint Studio, open **Souls** to browse installed cartridges, inspect their 8-question specimen cards, import `.soul` files from disk, download any installed `.soul`, or compile a new voice asynchronously.

## Switch voices per request (5 µs hot-swap)

Start one server and serve every installed soul matching the active base model without reloading weights:

```bash
uv run imprint serve
```

Pick the voice per request with the OpenAI `model` field or the `X-Imprint-Soul` header:

```bash
# Request 1: Founder voice
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "founder", "messages": [{"role": "user", "content": "Status update on staging?"}]}'

# Request 2: Wenna voice (5.0 µs pointer swap on cached L24-attn slots)
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "wenna", "messages": [{"role": "user", "content": "What do you make of phones?"}]}'

# Request 3: Untouched base model (0.0 drift)
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "base", "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

In terminal chat (`uv run imprint chat wenna`), switch live with `/soul founder` or `/base`. In Studio, use the voice dropdown at the top of **Studio**.

## Blend voices in weight space

Combine up to 4 compatible `.soul` cartridges in a single request (`sum(rank) <= 128`, weights in `[-2.0, 2.0]`):

- `wenna@0.6` — dial a single soul down to 60% strength (or negative to push away from it).
- `founder@0.4+french:1.2` — exact rank-concatenated blend of two cartridges (`6.5 ms` on cached L24-attn slots).

In Imprint Studio, click **Blend** in the Studio toolbar to mix compatible souls with live weight sliders and a rank budget meter.

!!! warning "Blend weights do not auto-normalize update magnitude"
    Two souls trained with different step counts or KL shifts can have very different weight norms. In an M4 Pro check combining `founder.soul` (`KL 1.41 -> 0.39`) and `french.soul` (`KL 0.27 -> 0.02`), symmetric weights (`0.7 / 0.7` and `1.0 / 1.0`) let the larger-delta English voice override French (`0/8` French). Use asymmetric weights when blending a heavy voice with a lighter one.

## Share and back up souls

- **Share one voice:** hand over the `.soul` file (download from **Souls** in Studio or copy from `data/cartridges/objects/<sha256>.soul`). A `.soul` file contains **zero raw training text or facts** — only PorTAL weights, manifest metadata, and an optional `card.md` specimen sheet.
- **Back up an entire workspace:** stop `imprint serve` / `imprint ui` and copy `IMPRINT_DATA_DIR` (see [Data folder](../reference/data-folder.md)).
- **Separate fact ledgers:** if two characters or assistants need separate SQLite fact ledgers, keep them in separate `IMPRINT_DATA_DIR` folders.

Only build or share souls from writing you own or have permission to use.
