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


def test_peft_export_with_attention_and_linear_attn_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx.random.seed(11)
    specs = [
        TargetSpec(0, 2, 0, "gate_proj", D, INTER, module_kind="mlp"),
        TargetSpec(1, 2, 0, "up_proj", D, INTER, module_kind="mlp"),
        TargetSpec(2, 2, 0, "down_proj", INTER, D, module_kind="mlp"),
        TargetSpec(3, 2, 0, "in_proj_qkv", D, D * 2, module_kind="linear_attn"),
        TargetSpec(4, 2, 0, "out_proj", D, D, module_kind="linear_attn"),
        TargetSpec(5, 3, 1, "gate_proj", D, INTER, module_kind="mlp"),
        TargetSpec(6, 3, 1, "up_proj", D, INTER, module_kind="mlp"),
        TargetSpec(7, 3, 1, "down_proj", INTER, D, module_kind="mlp"),
        TargetSpec(8, 3, 1, "q_proj", D, D * 2, module_kind="self_attn"),
        TargetSpec(9, 3, 1, "o_proj", D * 2, D, module_kind="self_attn"),
    ]
    adapter = PorTALAdapter(specs, latent_dim=8, hidden_dim=16, canonical_dim=4, rank=RANK, num_layers=2)
    adapter.z_user = mx.random.normal((8,))
    for key in adapter.alignment.align_shapes:
        attr = f"p_out_{key}"
        setattr(adapter.alignment, attr, mx.random.normal(getattr(adapter.alignment, attr).shape) * 0.1)
    bundle = tmp_path / "attn_bundle"
    adapter.save_bundle(bundle, model_id="test/hybrid")

    monkeypatch.setitem(
        lora_export.HF_TARGETS,
        "test/hybrid",
        HFTarget("org/hybrid", num_hidden_layers=4, module_template="model.layers.{layer}.mlp.shared_expert.{proj}"),
    )
    summary = export_peft_lora(bundle.with_suffix(".npz"), tmp_path / "out_attn", model_id="test/hybrid", alpha=ALPHA)
    assert summary["modules"] == len(specs)
    tensors = load_file(str(tmp_path / "out_attn" / "adapter_model.safetensors"))
    assert len(tensors) == len(specs) * 2
    assert "base_model.model.model.layers.2.linear_attn.out_proj.lora_A.weight" in tensors
    assert "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight" in tensors
    # Verify exact delta match on an attention slot
    a_mx, b_mx = adapter.materialize_slots()[8]
    la = tensors["base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"]
    lb = tensors["base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"]
    np.testing.assert_allclose(la.T, np.array(a_mx), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(lb.T, np.array(b_mx), rtol=1e-4, atol=1e-6)


def test_peft_export_reads_alpha_from_meta_and_guards_router_bias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx.random.seed(19)
    specs = [
        TargetSpec(0, 3, 0, "q_proj", D, D, module_kind="self_attn"),
        TargetSpec(1, 3, 0, "v_proj", D, D, module_kind="self_attn"),
    ]
    adapter = PorTALAdapter(
        specs,
        latent_dim=8,
        hidden_dim=16,
        canonical_dim=4,
        rank=RANK,
        num_layers=1,
        num_experts=4,
        alpha=16.0,
        use_router_bias=True,
    )
    adapter.z_user = mx.random.normal((8,))
    for key in adapter.alignment.align_shapes:
        attr = f"p_out_{key}"
        setattr(adapter.alignment, attr, mx.random.normal(getattr(adapter.alignment, attr).shape) * 0.1)
    adapter.alignment.router_bias = mx.ones((1, 4)) * 0.25
    bundle = tmp_path / "rb_bundle"
    adapter.save_bundle(bundle, model_id="test/rb")

    monkeypatch.setitem(
        lora_export.HF_TARGETS,
        "test/rb",
        HFTarget("org/rb", num_hidden_layers=4, module_template="model.layers.{layer}.mlp.shared_expert.{proj}"),
    )
    # Non-zero router bias is refused unless explicitly opted in
    with pytest.raises(ValueError, match="router_bias"):
        export_peft_lora(bundle.with_suffix(".npz"), tmp_path / "out_refused", model_id="test/rb")

    # Explicit opt-in exports with alpha read from bundle meta (16.0, not default 8.0) and without p_in_gate
    summary = export_peft_lora(
        bundle.with_suffix(".npz"),
        tmp_path / "out_ok",
        model_id="test/rb",
        allow_drop_router_bias=True,
    )
    assert summary["lora_alpha"] == 16.0
    assert summary["dropped_router_bias"] is True
    config = json.loads((tmp_path / "out_ok" / "adapter_config.json").read_text())
    assert config["lora_alpha"] == 16.0

    # Calling materialize_lora without metadata JSON on a >3-proj bundle raises ValueError (not IndexError)
    with np.load(bundle.with_suffix(".npz")) as npz:
        raw_params = {k: npz[k] for k in npz.files}
    with pytest.raises(ValueError, match="metadata JSON"):
        materialize_lora(raw_params)


def test_peft_export_from_cartridge_and_unambiguous_moe_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from imprint.cartridge import convert_legacy_bundle
    from imprint.contracts import BaseRef
    from imprint.lora_export import HF_TARGETS, export_cartridge_to_peft

    # Check dense and small-tier presets are registered
    assert "mlx-community/Llama-3.2-3B-Instruct-4bit" in HF_TARGETS
    assert "mlx-community/Qwen3-1.7B-4bit" in HF_TARGETS

    adapter, bundle = _trained_bundle(tmp_path)
    monkeypatch.setitem(
        lora_export.HF_TARGETS,
        "test/moe",
        HFTarget("org/moe", num_hidden_layers=5, module_template="model.layers.{layer}.mlp.shared_expert.{proj}"),
    )
    soul = tmp_path / "moe.soul"
    convert_legacy_bundle(
        bundle,
        dest=soul,
        base=BaseRef(model_id="test/moe", revision="c" * 40),
        alpha=16.0,
    )
    summary = export_cartridge_to_peft(soul, tmp_path / "peft_out")
    assert summary["lora_alpha"] == 16.0
    assert summary["layers"] == [3, 4]
    cfg = json.loads((tmp_path / "peft_out" / "adapter_config.json").read_text())
    # MoE target_modules must be scoped to shared_expert.* so PEFT does not match routed experts
    assert cfg["target_modules"] == [
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
    ]
    tensors = load_file(str(tmp_path / "peft_out" / "adapter_model.safetensors"))
    a_mx, b_mx = adapter.materialize_slots()[0]
    la = tensors["base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_A.weight"]
    lb = tensors["base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_B.weight"]
    np.testing.assert_allclose(la.T, np.array(a_mx), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(lb.T, np.array(b_mx), rtol=1e-4, atol=1e-6)
