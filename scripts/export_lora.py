"""Export the active trained soul as a PEFT LoRA adapter for vLLM, PEFT or llama.cpp.

    uv run python scripts/export_lora.py --out exports/my-voice

Reads `<data dir>/imprints/active_imprint.npz` and its `.json`, so it uses the trained adapter of
the model the soul was last trained or switched on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from imprint.config import Settings
from imprint.lora_export import export_peft_lora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=None, help="Defaults to IMPRINT_DATA_DIR or ./data")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the adapter files")
    parser.add_argument(
        "--allow-drop-router-bias",
        action="store_true",
        help="Allow exporting LoRA weights without router_bias when the bundle has non-zero router bias",
    )
    args = parser.parse_args()

    data_dir = args.data_dir or Settings.from_env().data_dir
    bundle = data_dir / "imprints" / "active_imprint.npz"
    meta_path = bundle.with_suffix(".json")
    if not bundle.is_file() or not meta_path.is_file():
        raise SystemExit(f"No trained soul in {data_dir}: run a sleep consolidation first.")
    meta = json.loads(meta_path.read_text())

    summary = export_peft_lora(
        bundle,
        args.out,
        model_id=meta["model_id"],
        allow_drop_router_bias=args.allow_drop_router_bias,
    )
    print(json.dumps({"out": str(args.out), "source_model": meta["model_id"], **summary}, indent=2))


if __name__ == "__main__":
    main()
