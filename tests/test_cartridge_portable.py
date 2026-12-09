"""Verify portable pure-Python modules import and run with MLX completely blocked."""

from __future__ import annotations

import subprocess
import sys


def test_portable_modules_import_without_mlx() -> None:
    script = """
import sys

class _BlockMLX:
    def find_spec(self, fullname, path, target=None):
        if fullname == "mlx" or fullname.startswith("mlx.") or fullname == "mlx_lm" or fullname.startswith("mlx_lm."):
            raise ModuleNotFoundError(f"Blocked MLX import in portable test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockMLX())

import tempfile
from pathlib import Path
import numpy as np

from imprint import config, contracts, cartridge, corpus, lora_export, scrub

assert contracts.parse_selector("wenna@0.8+french:0.5") == (
    contracts.SelectorTerm("wenna", 0.8),
    contracts.SelectorTerm("french", 0.5),
)
assert "REDACTED" in scrub.scrub_secrets("token=sk-1234567890abcdefghij1234567890")[0]
assert "mlx-community/Llama-3.2-3B-Instruct-4bit" in lora_export.HF_TARGETS

with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "tiny.soul"
    hdr = contracts.CartridgeHeader(
        payload_kind=contracts.PAYLOAD_PORTAL_LINEAR_256,
        base_model="mlx-community/Llama-3.2-3B-Instruct-4bit",
        revision="0" * 40,
        decoder_sha256="1" * 64,
    )
    art = cartridge.write_cartridge(p, hdr, {"z_user.f32": np.zeros((256,), dtype="<f4").tobytes()})
    assert cartridge.inspect_cartridge(p).digest == art.digest
print("PORTABLE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "PORTABLE_OK" in proc.stdout
