"""Parity and safety tests for Apple Silicon MLX acceleration primitives (`imprint.fast_mlx`)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from imprint.corpus import TrainingExample
from imprint.fast_mlx import (
    fast_gated_delta_context,
    fast_gated_delta_update,
    fast_topk_kl_divergence,
    forward_qwen35_prefix_batched,
    forward_qwen35_tail_logits_batched,
)
from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import run_sdft_consolidation


class _WordTokenizer:
    def __init__(self, vocab: int = 64) -> None:
        self.vocab = vocab
        self.eos_token_ids = [2]

    def encode(self, text: str) -> list[int]:
        ids = [1]
        for tok in text.lower().split():
            ids.append(3 + (sum(ord(c) for c in tok) % (self.vocab - 4)))
        ids.append(2)
        return ids


class _TinySelfAttn(nn.Module):
    def __init__(self, d: int, q_out: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, q_out, bias=False)
        self.k_proj = nn.Linear(d, d // 2, bias=False)
        self.v_proj = nn.Linear(d, d // 2, bias=False)
        self.o_proj = nn.Linear(q_out, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        _ = self.k_proj(x)
        _ = self.v_proj(x)
        return self.o_proj(self.q_proj(x))


class _TinyLinearAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d, d * 2, bias=False)
        self.in_proj_z = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        _ = self.in_proj_qkv(x)
        return self.out_proj(self.in_proj_z(x))


class _TinySharedMLP(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyMoEBlock(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.shared_expert = _TinySharedMLP(d, inter)
        self.gate = nn.Linear(d, num_experts, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.shared_expert(x)


class _TinyHybridLayer(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, *, linear: bool, q_out: int | None = None) -> None:
        super().__init__()
        self.is_linear = linear
        if linear:
            self.linear_attn = _TinyLinearAttn(d)
        else:
            self.self_attn = _TinySelfAttn(d, q_out or d)
        self.mlp = _TinyMoEBlock(d, inter, num_experts)

    def __call__(self, x: mx.array) -> mx.array:
        r = self.linear_attn(x) if self.is_linear else self.self_attn(x)
        h = x + r
        return h + self.mlp(h)


class _TinyHybridLM(nn.Module):
    def __init__(self, vocab: int, d: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = [
            _TinyHybridLayer(d, inter, num_experts, linear=True),
            _TinyHybridLayer(d, inter, num_experts, linear=False, q_out=d),
            _TinyHybridLayer(d, inter, num_experts, linear=True),
            _TinyHybridLayer(d, inter, num_experts, linear=False, q_out=d * 2),
        ]
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


def _ref_topk_kl(
    logits: mx.array, t_idx: mx.array, t_pk: mx.array, t_lpk: mx.array
) -> mx.array:
    s_lp = nn.log_softmax(logits.astype(mx.float32), axis=-1)
    s_lp_k = mx.take_along_axis(s_lp, t_idx, axis=-1)
    kl_head = mx.sum(t_pk * (t_lpk - s_lp_k), axis=-1)
    t_rem = mx.maximum(1.0 - mx.sum(t_pk, axis=-1), 0.0)
    s_rem = mx.clip(1.0 - mx.sum(mx.exp(s_lp_k), axis=-1), 1e-7, 1.0)
    kl_tail = mx.where(t_rem > 1e-7, t_rem * (mx.log(mx.maximum(t_rem, 1e-7)) - mx.log(s_rem)), 0.0)
    return mx.mean(mx.maximum(kl_head + kl_tail, 0.0))


def test_fast_gated_delta_metal_forward_and_backward_parity_unmasked_and_masked() -> None:
    from mlx_lm.models.gated_delta import gated_delta_update

    mx.random.seed(7)
    B, T, Hk, Hv, Dk, Dv = 2, 48, 4, 8, 128, 128
    q = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32) * 0.1
    k = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32)
    k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = mx.random.normal((B, T, Hv, Dv)).astype(mx.float32) * 0.5
    a = mx.random.normal((B, T, Hv)).astype(mx.float32)
    b = mx.random.normal((B, T, Hv)).astype(mx.float32)
    A_log = mx.random.normal((Hv,)).astype(mx.float32) * 0.5
    dt_bias = mx.ones((Hv,), dtype=mx.float32)
    dy = mx.random.normal((B, T, Hv, Dv)).astype(mx.float32)
    mask = mx.array([[True] * 36 + [False] * 12, [True] * 48])

    # Unmasked exact forward & backward gradient parity
    def f_ref(q_, k_, v_, a_, b_):
        y, _ = gated_delta_update(q_, k_, v_, a_, b_, A_log, dt_bias, use_kernel=False)
        return mx.sum(y * dy)

    def f_fast(q_, k_, v_, a_, b_):
        y, _ = fast_gated_delta_update(q_, k_, v_, a_, b_, A_log, dt_bias, use_kernel=False)
        return mx.sum(y * dy)

    y_ref, st_ref = gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
    y_fast, st_fast = fast_gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
    g_ref = mx.grad(f_ref, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    g_fast = mx.grad(f_fast, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    mx.eval(y_ref, y_fast, st_ref, st_fast, g_ref, g_fast)
    assert float(mx.max(mx.abs(y_ref - y_fast)).item()) < 1e-5
    assert float(mx.max(mx.abs(st_ref - st_fast)).item()) < 1e-5
    for gr, gf in zip(g_ref, g_fast):
        assert float(mx.max(mx.abs(gr - gf)).item()) < 1e-4

    # Non-zero initial state + Hk == Hv + T == 1 parity
    s0 = mx.random.normal((1, 4, 128, 128)).astype(mx.float32) * 0.2
    q1 = q[:1, :1, :4, :]
    k1 = k[:1, :1, :4, :]
    v1 = v[:1, :1, :4, :]
    a1 = a[:1, :1, :4]
    b1 = b[:1, :1, :4]
    dy1 = dy[:1, :1, :4, :]
    y1_ref, s1_ref = gated_delta_update(q1, k1, v1, a1, b1, A_log[:4], dt_bias[:4], s0, use_kernel=False)
    y1_fast, s1_fast = fast_gated_delta_update(q1, k1, v1, a1, b1, A_log[:4], dt_bias[:4], s0, use_kernel=False)
    g1_ref = mx.grad(
        lambda q_, k_, v_, a_, b_: mx.sum(
            gated_delta_update(q_, k_, v_, a_, b_, A_log[:4], dt_bias[:4], s0, use_kernel=False)[0] * dy1
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q1, k1, v1, a1, b1)
    g1_fast = mx.grad(
        lambda q_, k_, v_, a_, b_: mx.sum(
            fast_gated_delta_update(q_, k_, v_, a_, b_, A_log[:4], dt_bias[:4], s0, use_kernel=False)[0] * dy1
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q1, k1, v1, a1, b1)
    mx.eval(y1_ref, y1_fast, s1_ref, s1_fast, g1_ref, g1_fast)
    assert float(mx.max(mx.abs(y1_ref - y1_fast)).item()) < 1e-5
    assert float(mx.max(mx.abs(s1_ref - s1_fast)).item()) < 1e-5
    for gr, gf in zip(g1_ref, g1_fast):
        assert float(mx.max(mx.abs(gr - gf)).item()) < 1e-4

    # Masked forward & backward parity on valid positions (masked positions output 0, state preserved)
    dy_masked = mx.where(mask[..., None, None], dy, 0.0)

    def f_ref_m(q_, k_, v_, a_, b_):
        y, _ = gated_delta_update(q_, k_, v_, a_, b_, A_log, dt_bias, None, mask, use_kernel=False)
        return mx.sum(mx.where(mask[..., None, None], y, 0.0) * dy_masked)

    def f_fast_m(q_, k_, v_, a_, b_):
        y, _ = fast_gated_delta_update(q_, k_, v_, a_, b_, A_log, dt_bias, None, mask, use_kernel=False)
        return mx.sum(y * dy_masked)

    ym_ref, sm_ref = gated_delta_update(q, k, v, a, b, A_log, dt_bias, None, mask, use_kernel=False)
    ym_fast, sm_fast = fast_gated_delta_update(q, k, v, a, b, A_log, dt_bias, None, mask, use_kernel=False)
    gm_ref = mx.grad(f_ref_m, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    gm_fast = mx.grad(f_fast_m, argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    mx.eval(ym_ref, ym_fast, sm_ref, sm_fast, gm_ref, gm_fast)
    assert float(
        mx.max(
            mx.abs(
                mx.where(mask[..., None, None], ym_ref, 0.0)
                - mx.where(mask[..., None, None], ym_fast, 0.0)
            )
        ).item()
    ) < 1e-5
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        assert float(mx.max(mx.abs(mx.where(mask[..., None, None], 0.0, ym_fast))).item()) == 0.0
    assert float(mx.max(mx.abs(sm_ref - sm_fast)).item()) < 1e-5
    for gr, gf in zip(gm_ref, gm_fast):
        assert float(mx.max(mx.abs(gr - gf)).item()) < 1e-4


def test_fast_gated_delta_context_restores_on_exception() -> None:
    import mlx_lm.models.qwen3_5 as q35_mod

    orig = q35_mod.gated_delta_update
    with pytest.raises(RuntimeError, match="boom"):
        with fast_gated_delta_context():
            if mx.default_device() == mx.gpu and mx.metal.is_available():
                assert q35_mod.gated_delta_update is not orig
            raise RuntimeError("boom")
    assert q35_mod.gated_delta_update is orig


def test_fast_topk_kl_divergence_matches_reference_value_and_grad() -> None:
    mx.random.seed(3)
    B, L, V, K = 2, 24, 512, 32
    # Distinct top-K indices per position (matching argpartition contract)
    t_logits = mx.random.normal((B, L, V))
    t_idx = mx.argpartition(-t_logits, kth=K - 1, axis=-1)[..., :K]
    t_pk = (mx.softmax(mx.random.normal((B, L, K)), axis=-1) * 0.92).astype(mx.float32)
    t_lpk = mx.log(t_pk)

    for dtype, g_tol in ((mx.float32, 1e-5), (mx.bfloat16, 1e-3)):
        logits = mx.random.normal((B, L, V)).astype(dtype)
        v_ref, g_ref = mx.value_and_grad(lambda z: _ref_topk_kl(z, t_idx, t_pk, t_lpk))(logits)
        v_fast, g_fast = mx.value_and_grad(lambda z: fast_topk_kl_divergence(z, t_idx, t_pk, t_lpk))(logits)
        mx.eval(v_ref, g_ref, v_fast, g_fast)
        assert abs(float(v_ref.item()) - float(v_fast.item())) < 1e-5
        assert float(mx.max(mx.abs(g_ref.astype(mx.float32) - g_fast.astype(mx.float32))).item()) < g_tol

    # Also verify clipped s_rem <= 1e-7 branch (peaked logits inside top-K)
    peaked = mx.full((B, L, V), -40.0, dtype=mx.float32)
    peaked = mx.put_along_axis(peaked, t_idx, mx.zeros((B, L, K), dtype=mx.float32), axis=-1)
    v_ref, g_ref = mx.value_and_grad(lambda z: _ref_topk_kl(z, t_idx, t_pk, t_lpk))(peaked)
    v_fast, g_fast = mx.value_and_grad(lambda z: fast_topk_kl_divergence(z, t_idx, t_pk, t_lpk))(peaked)
    mx.eval(v_ref, g_ref, v_fast, g_fast)
    assert abs(float(v_ref.item()) - float(v_fast.item())) < 1e-5
    assert float(mx.max(mx.abs(g_ref - g_fast)).item()) < 1e-5


def test_grouped_portal_materialize_slots_matches_per_slot_map() -> None:
    mx.random.seed(0)
    model = _TinyHybridLM(vocab=64, d=16, inter=8, num_experts=4)
    handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=3,
        rank=4,
        latent_dim=32,
        hidden_dim=32,
        canonical_dim=16,
        alpha=8.0,
        include_attn=True,
    )
    # Give p_out non-zero weights so both A and B are non-trivial
    for k in handle.adapter.alignment.align_shapes:
        p = getattr(handle.adapter.alignment, f"p_out_{k}")
        setattr(handle.adapter.alignment, f"p_out_{k}", mx.random.normal(p.shape) * 0.1)

    grouped = handle.adapter.materialize_slots()
    a_hats, b_hats = handle.adapter.core.generate_canonical(handle.adapter.z_user)
    mx.eval(grouped, a_hats, b_hats)
    for sp in handle.specs:
        a_ref, b_ref = handle.adapter.alignment.map_slot(
            sp.proj_name, a_hats[sp.slot], b_hats[sp.slot], sp.align_key
        )
        mx.eval(a_ref, b_ref)
        assert float(mx.max(mx.abs(grouped[sp.slot][0] - a_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(grouped[sp.slot][1] - b_ref)).item()) < 1e-5

    grouped_bf = handle.adapter.materialize_slots(dtype=mx.bfloat16)
    assert all(a.dtype == mx.bfloat16 and b.dtype == mx.bfloat16 for a, b in grouped_bf)


def test_sdft_fast_qwen35_path_promotes_and_rolls_back() -> None:
    class _FakeSharedMLP(nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _FakeMoE(nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.shared_expert = _FakeSharedMLP(d, inter)
            self.gate = nn.Linear(d, 4, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.shared_expert(x)

    class _FakeQwenLayer(nn.Module):
        def __init__(self, d: int, inter: int, *, linear: bool) -> None:
            super().__init__()
            self.is_linear = linear
            self.mlp = _FakeMoE(d, inter)

        def __call__(self, x: mx.array, mask: object = None, cache: object = None) -> mx.array:
            return x + self.mlp(x)

    class _FakeInner(nn.Module):
        def __init__(self, vocab: int, d: int, inter: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = [_FakeQwenLayer(d, inter, linear=(i % 2 == 0)) for i in range(4)]
            self.norm = nn.RMSNorm(d)

    class _FakeLM(nn.Module):
        def __init__(self, vocab: int, d: int, inter: int) -> None:
            super().__init__()
            self.model = _FakeInner(vocab, d, inter)
            self.lm_head = nn.Linear(d, vocab, bias=False)

    class _FakeQwen35(nn.Module):
        model_type = "qwen3_5_moe"

        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLM(64, 32, 16)

        def __call__(self, ids: mx.array) -> mx.array:
            h = self.language_model.model.embed_tokens(ids)
            for layer in self.language_model.model.layers:
                h = layer(h)
            return self.language_model.lm_head(self.language_model.model.norm(h))

    mx.random.seed(0)
    model = _FakeQwen35()
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    examples = [
        TrainingExample(prompt="ship now", preferred_response="ship today next step verify", style_hint="direct"),
        TrainingExample(prompt="cut scope", preferred_response="cut scope now next step test", style_hint="direct"),
    ]
    res = run_sdft_consolidation(
        handle, _WordTokenizer(), examples, steps=8, lr=5e-3, kl_weight=0.02, max_kl_gate=5.0
    )
    assert res.promoted is True
    assert res.nll_after < res.nll_before
    assert np.isfinite(res.kl_drift)

    # Gate rejection (tight max_kl_gate=0.0) restores exact pre-step weights
    z_snap = np.array(handle.adapter.z_user, copy=True)
    res_rej = run_sdft_consolidation(
        handle, _WordTokenizer(), examples, steps=6, lr=1e-2, kl_weight=0.0, max_kl_gate=0.0
    )
    assert res_rej.promoted is False
    np.testing.assert_array_equal(z_snap, np.array(handle.adapter.z_user))

    # Batched prefix + tail helpers match sequential full forward across uneven lengths
    seqs = [[1, 5, 9, 12, 2], [1, 7, 11, 14, 19, 23, 27, 2], [1, 4, 8, 2]]
    starts = [2, 3, 2]
    handle.gate(False)
    h_batched = forward_qwen35_prefix_batched(model, seqs, start_idx=2, batch_size=2)
    l_batched = forward_qwen35_tail_logits_batched(
        model, h_batched, starts, start_idx=2, batch_size=2, out_dtype=mx.float32
    )
    for seq, st, l_b in zip(seqs, starts, l_batched):
        l_ref = model(mx.array([seq], dtype=mx.int32))[:, st - 1 : -1, :]
        mx.eval(l_ref, l_b)
        assert float(mx.max(mx.abs(l_ref - l_b)).item()) < 1e-5
