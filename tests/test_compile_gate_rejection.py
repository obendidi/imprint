"""A compile whose eval gate rolls training back must fail, not install an untrained soul."""

from __future__ import annotations

import threading
from pathlib import Path

import mlx.core as mx
import pytest
from test_cartridge_compile import _ToyDenseLM, _ToyVocabTokenizer

import imprint.compiler as compiler_mod
from imprint.contracts import BaseRef, CompileSpec, ImprintError
from imprint.portal_mlx import attach_portal_to_mlx_model


def test_compile_raises_when_eval_gate_rolls_back_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx.random.seed(13)
    model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=3, model_type="llama")
    active = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
    )

    # Real training and the real gate: only the KL ceiling is tightened, so this tiny model
    # reliably takes the rollback path. The metrics are recorded to prove that it did.
    real_train = compiler_mod.run_sdft_consolidation
    seen = []

    def _tight_gate(*args, **kwargs):
        metrics = real_train(*args, **{**kwargs, "max_kl_gate": -1.0})
        seen.append(metrics)
        return metrics

    monkeypatch.setattr(compiler_mod, "run_sdft_consolidation", _tight_gate)
    req = CompileSpec(
        name="wenna",
        base=BaseRef("mlx-community/Llama-3.2-3B-Instruct-4bit", "a" * 40),
        examples=(("hi", "hello there"), ("why", "because")),
        steps=4,
        lr=1e-3,
        include_card=False,
    )
    dest = tmp_path / "wenna.soul"
    raised = None
    try:
        compiler_mod.compile_portal_cartridge(
            model, _ToyVocabTokenizer(), active, req, dest, threading.Event()
        )
    except ImprintError as exc:
        raised = exc

    assert seen and not seen[0].promoted, "setup: the gate must have rejected training"
    assert raised is not None, "gate rolled training back, but compile returned a cartridge anyway"
    assert not dest.exists()
