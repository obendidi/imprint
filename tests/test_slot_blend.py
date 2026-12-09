"""Tests for PorTALHandle.use_slots, multi-soul exact rank-concat blending, and serving layout checks."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from imprint.contracts import ImprintError, PortalMeta, PortalSlot
from imprint.portal_mlx import (
    attach_portal_to_mlx_model,
    blend_materialized_terms,
    export_adapter_to_portal_payload,
    materialize_cartridge_for_handle,
)


class _ToyMLP(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _ToyMoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, n_experts: int) -> None:
        super().__init__()
        self.shared_expert = _ToyMLP(d, inter)
        self.gate = nn.Linear(d, n_experts, bias=False)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        return self.shared_expert(x), self.gate(x)


class _ToyLayer(nn.Module):
    def __init__(self, d: int, inter: int, n_experts: int) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(d)
        self.mlp = _ToyMoEMLP(d, inter, n_experts)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = x + self.self_attn(x)
        m, r_logits = self.mlp(h)
        return h + m, r_logits


class _ToyMoEModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 12, inter: int = 6, n_experts: int = 4) -> None:
        super().__init__()
        self.layers = [_ToyLayer(d, inter, n_experts) for _ in range(n_layers)]
        self.last_router_logits: list[mx.array] = []

    def __call__(self, x: mx.array) -> mx.array:
        self.last_router_logits = []
        h = x
        for layer in self.layers:
            h, rl = layer(h)
            self.last_router_logits.append(rl)
        return h


def _make_nonzero_cartridge(
    model: _ToyMoEModel,
    *,
    last_n: int,
    rank: int,
    alpha: float,
    include_attn: bool,
    use_router_bias: bool,
    seed: int,
) -> tuple[PortalMeta, dict[str, np.ndarray]]:
    mx.random.seed(seed)
    tmp_handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=last_n,
        rank=rank,
        latent_dim=8,
        hidden_dim=16,
        canonical_dim=4,
        alpha=alpha,
        use_router_bias=use_router_bias,
        include_attn=include_attn,
    )
    ad = tmp_handle.adapter
    ad.z_user = mx.random.normal(ad.z_user.shape)
    for k in ad.alignment.align_shapes:
        p_out = getattr(ad.alignment, f"p_out_{k}")
        setattr(ad.alignment, f"p_out_{k}", mx.random.normal(p_out.shape) * 0.2)
    if use_router_bias:
        ad.alignment.router_bias = mx.random.normal(ad.alignment.router_bias.shape) * 0.5
    return export_adapter_to_portal_payload(ad)


def test_use_slots_none_is_bit_exact_and_suppresses_router_bias() -> None:
    mx.random.seed(1)
    model = _ToyMoEModel(n_layers=4, d=12, inter=6, n_experts=4)
    x = mx.random.normal((2, 3, 12))

    # Capture pure base output + router logits
    y_base = model(x)
    r_base = [mx.array(r) for r in model.last_router_logits]
    mx.eval(y_base, *r_base)

    # Attach an active trained handle with large nonzero weights AND nonzero router_bias
    handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=2,
        rank=4,
        latent_dim=8,
        hidden_dim=16,
        canonical_dim=4,
        alpha=16.0,
        use_router_bias=True,
        include_attn=False,
    )
    handle.adapter.z_user = mx.ones((8,))
    for k in handle.adapter.alignment.align_shapes:
        p_out = getattr(handle.adapter.alignment, f"p_out_{k}")
        setattr(handle.adapter.alignment, f"p_out_{k}", mx.ones(p_out.shape) * 0.3)
    handle.adapter.alignment.router_bias = mx.ones(handle.adapter.alignment.router_bias.shape) * 0.7
    handle.refresh_cache()

    y_active = model(x)
    mx.eval(y_active)
    assert float(mx.max(mx.abs(y_active - y_base)).item()) > 1e-3

    # use_slots(None) must be bit-exact base (both hidden state and router logits)
    with handle.use_slots(None):
        y_off = model(x)
        r_off = list(model.last_router_logits)
        mx.eval(y_off, *r_off)
    assert float(mx.max(mx.abs(y_off - y_base)).item()) == 0.0
    for rb, ro in zip(r_base, r_off):
        assert float(mx.max(mx.abs(rb - ro)).item()) == 0.0

    # Exception inside use_slots must still restore handle.enabled and active adapter
    with pytest.raises(RuntimeError, match="boom"):
        with handle.use_slots(None):
            raise RuntimeError("boom")
    assert handle.enabled is True
    y_restored = model(x)
    mx.eval(y_restored)
    assert float(mx.max(mx.abs(y_restored - y_active)).item()) == 0.0


def test_exact_rank_concat_blend_and_router_bias_scaling() -> None:
    mx.random.seed(2)
    model = _ToyMoEModel(n_layers=4, d=12, inter=6, n_experts=4)
    # Build two cartridges with DIFFERENT ranks, alphas, depths, and attention subsets
    p1, w1 = _make_nonzero_cartridge(
        model, last_n=2, rank=2, alpha=8.0, include_attn=False, use_router_bias=True, seed=10
    )
    p2, w2 = _make_nonzero_cartridge(
        model, last_n=3, rank=4, alpha=16.0, include_attn=True, use_router_bias=True, seed=20
    )

    # Re-attach default L2 MLP resident handle, then serve both (triggering lazy serving wrap for L3+attn!)
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4, use_router_bias=False
    )
    mat1 = materialize_cartridge_for_handle(handle, p1, w1, dtype=mx.float32)
    mat2 = materialize_cartridge_for_handle(handle, p2, w2, dtype=mx.float32)
    # Re-materialize mat1 after mat2 widened serving slots so slot counts match
    mat1 = materialize_cartridge_for_handle(handle, p1, w1, dtype=mx.float32)

    n_slots = len(handle.all_specs)
    w_a, w_b = 0.7, -0.4
    slots_blend, rb_blend = blend_materialized_terms(
        [(mat1, w_a), (mat2, w_b)], num_slots=n_slots, dtype=mx.float32
    )
    assert slots_blend is not None
    assert rb_blend is not None

    # Check single-projection exact linearity: delta_blend(x) == w_a * delta_1(x) + w_b * delta_2(x)
    x_in = mx.random.normal((2, 5, 12))
    # Pick a slot present in BOTH mat1 and mat2 (layer 3 mlp gate_proj)
    shared_idx = next(
        sp.slot for sp in handle.all_specs if sp.layer_idx == 3 and sp.module_kind == "mlp" and sp.proj_name == "gate_proj"
    )
    a1, b1 = mat1.slots[shared_idx]  # type: ignore[misc]
    a2, b2 = mat2.slots[shared_idx]  # type: ignore[misc]
    ab, bb, prescaled = slots_blend[shared_idx]  # type: ignore[misc]
    assert prescaled is True
    assert ab.shape == (12, 2 + 4) and bb.shape == (2 + 4, 6)
    expected = w_a * ((x_in @ a1) @ b1) + w_b * ((x_in @ a2) @ b2)
    actual = (x_in @ ab) @ bb
    mx.eval(expected, actual)
    np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5, atol=1e-6)

    # Router bias must be exact linear sum w_a * rb1 + w_b * rb2 with NO alpha/rank scaling
    expected_rb3 = w_a * w1["alignment.router_bias"][1] + w_b * w2["alignment.router_bias"][2]
    np.testing.assert_allclose(np.array(rb_blend[3]), expected_rb3, rtol=1e-5, atol=1e-6)

    # Verify router bias actually hits model router logits cleanly inside use_slots (isolated from attn LoRA)
    with handle.use_slots(None):
        _ = model(x_in)
        r_base = [np.array(r) for r in model.last_router_logits]
    with handle.use_slots([None] * n_slots, router_bias=rb_blend):
        _ = model(x_in)
        r_blended = [np.array(r) for r in model.last_router_logits]
    # Layer 0 has no router bias in either cartridge -> exact 0 diff at layer 0
    np.testing.assert_allclose(r_blended[0], r_base[0], atol=0.0)
    # Layer 1 has router bias only from p2 (scaled by w_b)
    np.testing.assert_allclose(
        r_blended[1] - r_base[1],
        np.broadcast_to(w_b * w2["alignment.router_bias"][0], r_base[1].shape),
        rtol=1e-5,
        atol=1e-6,
    )
    # Layer 3 has blended router bias w_a * rb1 + w_b * rb2
    np.testing.assert_allclose(
        r_blended[3] - r_base[3],
        np.broadcast_to(expected_rb3, r_base[3].shape),
        rtol=1e-5,
        atol=1e-6,
    )

    # Zero-weight blend -> returns (None, None)
    assert blend_materialized_terms([(mat1, 0.0), (mat2, 0.0)], num_slots=n_slots) == (None, None)

    # Exceeding MAX_BLEND_RANK raises ImprintError("limit_exceeded")
    with pytest.raises(ImprintError) as exc_info:
        blend_materialized_terms([(mat2, 1.0), (mat2, 1.0)], num_slots=n_slots, max_rank=6)
    assert exc_info.value.code == "limit_exceeded"


def test_incompatible_layout_rejected_without_mutating_handle() -> None:
    model = _ToyMoEModel(n_layers=3, d=12, inter=6, n_experts=4)
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
    )
    bad_portal = PortalMeta(
        first_layer=2,
        num_layers=1,
        num_experts=0,
        latent_dim=8,
        hidden_dim=16,
        canonical_dim=4,
        rank=2,
        alpha=8.0,
        router_enabled=False,
        proj_names=("gate_proj",),
        slots=(PortalSlot(2, "mlp", "gate_proj", "gate", 999, 6),),
    )
    with pytest.raises(ImprintError) as exc_info:
        materialize_cartridge_for_handle(handle, bad_portal, {}, dtype=mx.float32)
    assert exc_info.value.code == "incompatible_layout"


def test_exported_cartridge_reloaded_matches_adapter_refresh_cache(tmp_path) -> None:
    from imprint.cartridge import read_portal, write_portal_cartridge
    from imprint.contracts import BaseRef

    mx.random.seed(31)
    model = _ToyMoEModel(n_layers=3, d=12, inter=6, n_experts=4)
    handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=2,
        rank=4,
        latent_dim=8,
        hidden_dim=16,
        canonical_dim=4,
        alpha=16.0,
        use_router_bias=True,
        include_attn=True,
    )
    ad = handle.adapter
    ad.z_user = mx.random.normal(ad.z_user.shape)
    for k in ad.alignment.align_shapes:
        p_out = getattr(ad.alignment, f"p_out_{k}")
        setattr(ad.alignment, f"p_out_{k}", mx.random.normal(p_out.shape) * 0.2)
    ad.alignment.router_bias = mx.random.normal(ad.alignment.router_bias.shape) * 0.3
    handle.refresh_cache(inference_dtype=mx.float32)

    x = mx.random.normal((2, 4, 12))
    y_direct = model(x)
    r_direct = [mx.array(r) for r in model.last_router_logits]
    mx.eval(y_direct, *r_direct)

    # Export to .soul, reload via read_portal -> materialize_cartridge_for_handle -> use_slots
    portal, weights = export_adapter_to_portal_payload(ad)
    soul_path = tmp_path / "roundtrip.soul"
    write_portal_cartridge(
        soul_path,
        base=BaseRef("org/toy", "a" * 40),
        portal=portal,
        weights=weights,
    )
    portal2, weights2 = read_portal(soul_path)
    mat = materialize_cartridge_for_handle(handle, portal2, weights2, dtype=mx.float32)
    slots_rt, rb_rt = blend_materialized_terms([(mat, 1.0)], num_slots=len(handle.all_specs), dtype=mx.float32)
    with handle.use_slots(slots_rt, router_bias=rb_rt):
        y_reloaded = model(x)
        r_reloaded = [mx.array(r) for r in model.last_router_logits]
        mx.eval(y_reloaded, *r_reloaded)

    np.testing.assert_allclose(np.array(y_reloaded), np.array(y_direct), rtol=1e-5, atol=1e-6)
    for rd, rr in zip(r_direct, r_reloaded):
        np.testing.assert_allclose(np.array(rr), np.array(rd), rtol=1e-5, atol=1e-6)
