"""Import your own local writing samples (JSONL, Markdown, or text) into gitignored SQLite.

Nothing imported here is ever committed to git (`data/` is gitignored).
Supports:
  1. JSONL with `{"prompt": "...", "response": "..."}` (or `preferred_response`)
  2. Plain text / Markdown files separated by `---` (treated as voice samples)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from imprint.config import Settings
from imprint.storage import ImprintStore


def import_file(path: Path, store: ImprintStore) -> int:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return 0
    existing = {c.preferred_response for c in store.list_corrections()}
    added = 0
    if path.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            pref = (item.get("preferred_response") or item.get("response") or "").strip()
            prompt = (item.get("prompt") or "Reply in my voice.").strip()
            note = (item.get("note") or "").strip()
            if pref and pref not in existing:
                store.add_correction(
                    prompt=prompt, base_response="", preferred_response=pref, note=note
                )
                existing.add(pref)
                added += 1
    else:
        chunks = [c.strip() for c in raw.split("\n---\n") if len(c.strip()) >= 20]
        for i, chunk in enumerate(chunks, 1):
            if chunk not in existing:
                store.add_correction(
                    prompt=f"Write a concise reply matching my personal voice (sample #{i}).",
                    base_response="",
                    preferred_response=chunk,
                    note="Imported local writing sample",
                )
                existing.add(chunk)
                added += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Import personal writing samples into Imprint SQLite.")
    parser.add_argument("files", nargs="+", type=Path, help="Local .jsonl, .md, or .txt files")
    args = parser.parse_args()

    cfg = Settings.from_env()
    store = ImprintStore(cfg.data_dir / "imprint.db")
    total = 0
    for f in args.files:
        n = import_file(f, store)
        print(f"Imported {n} pairs from {f}")
        total += n
    print(f"Total imported: {total}. Open Imprint -> Sleep consolidation to bake into 1 KB z_user.")


if __name__ == "__main__":
    main()
