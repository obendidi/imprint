"""The NumPy LoRA export reproduces the MLX adapter exactly and writes a valid PEFT layout."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import load_file

from imprint import lora_export
from imprint.lora_export import HFTarget, export_peft_lora, materialize_lora
from imprint.portal_mlx import PROJ_NAMES, PorTALAdapter, TargetSpec

D, INTER, LAYERS, RANK, ALPHA = 12, 6, 2, 2, 8.0


def _trained_bundle(tmp_path: Path) -> tuple[PorTALAdapter, Path]:
    mx.random.seed(7)
    specs = [
        TargetSpec(
            slot=rel * 3 + j,
            layer_idx=rel,
            rel_layer=rel,
            proj_name=name,
            in_features=INTER if name == "down_proj" else D,
            out_features=D if name == "down_proj" else INTER,
        )
        for rel in range(LAYERS)
        for j, name in enumerate(PROJ_NAMES)
    ]
    adapter = PorTALAdapter(specs, latent_dim=8, hidden_dim=16, canonical_dim=4, rank=RANK, num_layers=LAYERS)
    # A trained adapter has a non-zero soul and alignment; the zero init would make every delta 0.
    adapter.z_user = mx.random.normal((8,))
    for short in ("gate", "up", "down"):
        name = f"p_out_{short}"
        setattr(adapter.alignment, name, mx.random.normal(getattr(adapter.alignment, name).shape) * 0.1)
    adapter.save_bundle(tmp_path / "bundle", model_id="test/model")
    return adapter, tmp_path / "bundle.npz"


def test_numpy_materialize_matches_mlx(tmp_path: Path) -> None:
    adapter, bundle = _trained_bundle(tmp_path)
    with np.load(bundle) as npz:
        slots = materialize_lora({k: npz[k] for k in npz.files})
    for (rel, name, a_np, b_np), sp, (a_mx, b_mx) in zip(slots, adapter.specs, adapter.materialize_slots()):
        assert (rel, name) == (sp.rel_layer, sp.proj_name)
        np.testing.assert_allclose(a_np, np.array(a_mx), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(b_np, np.array(b_mx), rtol=1e-4, atol=1e-6)
        assert np.abs(a_np @ b_np).max() > 0


def test_peft_export_layout_and_delta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, bundle = _trained_bundle(tmp_path)
    monkeypatch.setitem(
        lora_export.HF_TARGETS,
        "test/model",
        HFTarget("org/base", num_hidden_layers=5, module_template="model.layers.{layer}.mlp.shared_expert.{proj}"),
    )
    summary = export_peft_lora(bundle, tmp_path / "out", model_id="test/model", alpha=ALPHA)
    assert summary["layers"] == [3, 4] and summary["modules"] == LAYERS * 3 and summary["rank"] == RANK

    config = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "org/base"
    assert config["r"] == RANK and config["lora_alpha"] == ALPHA
    assert config["layers_to_transform"] == [3, 4]

    tensors = load_file(str(tmp_path / "out" / "adapter_model.safetensors"))
    assert len(tensors) == LAYERS * 3 * 2
    prefix = "base_model.model.model.layers.4.mlp.shared_expert.down_proj"
    lora_a, lora_b = tensors[f"{prefix}.lora_A.weight"], tensors[f"{prefix}.lora_B.weight"]
    assert lora_a.shape == (RANK, INTER) and lora_b.shape == (D, RANK)

    # PEFT applies x @ lora_A.T @ lora_B.T * (alpha / r); Imprint applies (x @ A) @ B * (alpha / rank).
    a_mx, b_mx = adapter.materialize_slots()[1 * 3 + 2]
    x = np.random.default_rng(0).normal(size=(3, INTER)).astype(np.float32)
    peft_delta = x @ lora_a.T @ lora_b.T * (ALPHA / RANK)
    imprint_delta = (x @ np.array(a_mx)) @ np.array(b_mx) * (ALPHA / RANK)
    np.testing.assert_allclose(peft_delta, imprint_delta, rtol=1e-4, atol=1e-6)


def test_export_rejects_unknown_model(tmp_path: Path) -> None:
    _, bundle = _trained_bundle(tmp_path)
    with pytest.raises(ValueError, match="No Hugging Face checkpoint"):
        export_peft_lora(bundle, tmp_path / "out", model_id="someone/unknown-model")
