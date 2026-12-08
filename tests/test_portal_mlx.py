"""MLX unit tests proving zero-init, bit-exact gating, SDFT training, and cross-family porting."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import TrainingExample, run_context_distillation, run_sdft_consolidation


class _TinySharedMLP(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinySparseMoeBlock(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, num_experts, bias=False)
        self.shared_expert = _TinySharedMLP(d, inter)
        self.routed_weight = mx.random.normal((num_experts, d, d)) * 0.02

    def __call__(self, x: mx.array) -> mx.array:
        router_probs = mx.softmax(self.gate(x), axis=-1)  # [B, T, E]
        # Simple frozen routed blend + shared expert residual
        routed = mx.einsum("bte,edf,btf->btd", router_probs, self.routed_weight, x)
        return routed + self.shared_expert(x)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, *, gemma_style: bool = False) -> None:
        super().__init__()
        self.gemma_style = gemma_style
        if gemma_style:
            self.mlp = _TinySharedMLP(d, inter)
            self.router = nn.Module()
            self.router.proj = nn.Linear(d, num_experts, bias=False)
        else:
            self.mlp = _TinySparseMoeBlock(d, inter, num_experts)

    def __call__(self, x: mx.array) -> mx.array:
        if self.gemma_style:
            _ = self.router.proj(x)
            return x + self.mlp(x)
        return x + self.mlp(x)


class _TinyMoELM(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        inter: int,
        num_layers: int,
        num_experts: int,
        *,
        gemma_style: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = [
            _TinyDecoderLayer(d, inter, num_experts, gemma_style=gemma_style)
            for _ in range(num_layers)
        ]
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def __call__(self, ids: mx.array, cache: object | None = None) -> mx.array:
        # `cache` is accepted so mlx_lm.generate_step can drive the model; it is not used.
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class _WordTokenizer:
    def encode(self, text: str) -> list[int]:
        return [1 + (zlib.crc32(tok.encode("utf-8")) % 60) for tok in text.split()] or [1]


def test_portal_zero_init_toggle_sdft_and_cross_family_port(tmp_path: Path) -> None:
    mx.random.seed(0)
    src_model = _TinyMoELM(vocab=64, d=32, inter=16, num_layers=4, num_experts=8, gemma_style=False)
    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    base_logits = src_model(ids)
    mx.eval(base_logits)
    routed_before = np.array(src_model.layers[-1].mlp.routed_weight, copy=True)

    handle = attach_portal_to_mlx_model(
        src_model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )

    # 1. Exact zero-init at step 0 (adapter ON == base bit-exact)
    handle.gate(True)
    handle.refresh_cache()
    zero_logits = src_model(ids)
    mx.eval(zero_logits)
    assert float(mx.max(mx.abs(zero_logits - base_logits)).item()) == 0.0

    # 2. Source SDFT training reduces NLL while leaving routed experts frozen
    tok = _WordTokenizer()
    examples = [
        TrainingExample(
            prompt="ship beta now",
            preferred_response="ship today next step send link",
            style_hint="direct",
        )
    ]
    res = run_sdft_consolidation(
        handle, tok, examples, mode="source", steps=12, lr=5e-3, kl_weight=0.02, max_kl_gate=5.0
    )
    assert res.promoted is True
    assert res.nll_after < res.nll_before
    np.testing.assert_array_equal(routed_before, np.array(src_model.layers[-1].mlp.routed_weight))

    # 3. Adapter OFF still reproduces base logits bit-identically AFTER training
    handle.gate(False)
    off_logits = src_model(ids)
    mx.eval(off_logits)
    assert float(mx.max(mx.abs(off_logits - base_logits)).item()) == 0.0

    # 4. Nightly z_only mode updates ONLY z_user on a new correction (core + alignment frozen)
    new_examples = [
        TrainingExample(
            prompt="cut scope to three",
            preferred_response="cut scope now next step test users",
            style_hint="direct",
        )
    ]
    core_before = np.array(handle.adapter.core.trunk_fc1.weight, copy=True)
    align_before = np.array(handle.adapter.alignment.p_out_gate, copy=True)
    z_before = np.array(handle.adapter.z_user, copy=True)
    z_res = run_sdft_consolidation(
        handle, tok, new_examples, mode="z_only", steps=8, lr=1e-2, kl_weight=0.01, max_kl_gate=5.0
    )
    assert z_res.promoted is True
    np.testing.assert_array_equal(core_before, np.array(handle.adapter.core.trunk_fc1.weight))
    np.testing.assert_array_equal(align_before, np.array(handle.adapter.alignment.p_out_gate))
    assert not np.array_equal(z_before, np.array(handle.adapter.z_user))

    # 4b. Router-bias-only mode updates ONLY router_bias (leaving z_user, core, p_out frozen)
    handle.use_router_bias = True
    z_before_rb = np.array(handle.adapter.z_user, copy=True)
    rb_before = np.array(handle.adapter.alignment.router_bias, copy=True)
    rb_res = run_sdft_consolidation(
        handle,
        tok,
        new_examples,
        mode="router_only",
        steps=8,
        lr=5e-2,
        kl_weight=0.01,
        max_kl_gate=5.0,
    )
    assert rb_res.promoted is True
    np.testing.assert_array_equal(z_before_rb, np.array(handle.adapter.z_user))
    assert not np.array_equal(rb_before, np.array(handle.adapter.alignment.router_bias))
    handle.use_router_bias = False

    # 5. Cross-family port to Gemma-style MoE with DIFFERENT dims (d=48, inter=24, 3 layers, 6 experts)
    soul_path = tmp_path / "portable_soul"
    handle.adapter.export_soul_only(soul_path, source_model_id="tiny-qwen-moe")

    tgt_model = _TinyMoELM(vocab=64, d=48, inter=24, num_layers=3, num_experts=6, gemma_style=True)
    tgt_handle = attach_portal_to_mlx_model(
        tgt_model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    tgt_handle.adapter.load_bundle(soul_path, load_alignment=False)
    z_ported_before = np.array(tgt_handle.adapter.z_user, copy=True)
    core_ported_before = np.array(tgt_handle.adapter.core.trunk_fc1.weight, copy=True)

    port_res = run_sdft_consolidation(
        tgt_handle, tok, examples, mode="port", steps=10, lr=5e-3, kl_weight=0.02, max_kl_gate=5.0
    )
    assert port_res.promoted is True
    assert port_res.nll_after < port_res.nll_before
    # Both z_user and PorTALCore stay bitwise identical during cross-family port
    np.testing.assert_array_equal(z_ported_before, np.array(tgt_handle.adapter.z_user))
    np.testing.assert_array_equal(
        core_ported_before, np.array(tgt_handle.adapter.core.trunk_fc1.weight)
    )


class _ContextTinyLM(_TinyMoELM):
    """The tiny model plus a running mean over earlier tokens, so the prompt changes the reply."""

    def __call__(self, ids: mx.array, cache: object | None = None) -> mx.array:
        h = self.embed(ids)
        h = h + mx.cumsum(h, axis=1) / mx.arange(1, ids.shape[1] + 1)[None, :, None]
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class _ChatWordTokenizer(_WordTokenizer):
    eos_token_ids = {63}

    def apply_chat_template(self, messages: list[dict], **_: object) -> str:
        return " ".join(m["content"] for m in messages) + " reply:"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return super().encode(text)


def test_context_distillation_moves_the_soul_toward_the_prompted_teacher() -> None:
    mx.random.seed(0)
    model = _ContextTinyLM(vocab=64, d=32, inter=16, num_layers=4, num_experts=8)
    ids = mx.array([[3, 9, 27, 14, 5]])
    base_logits = model(ids)
    mx.eval(base_logits)
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    teacher = [
        ("speak like this: aye the lamp wants oil", "how is the weather"),
        ("speak like this: tide turns at dusk aye", "any advice for travel"),
    ]
    res = run_context_distillation(
        handle,
        _ChatWordTokenizer(),
        teacher,
        student_system_prompt="reply",
        steps=24,
        lr=5e-3,
        max_tokens=6,
    )
    assert res.teacher_replies == 2
    assert res.kl_last < res.kl_first
    handle.gate(False)
    off_logits = model(ids)
    mx.eval(off_logits)
    assert float(mx.max(mx.abs(off_logits - base_logits)).item()) == 0.0


def test_context_distillation_topk_path_reduces_kl() -> None:
    mx.random.seed(0)
    model = _ContextTinyLM(vocab=64, d=32, inter=16, num_layers=4, num_experts=8)
    # Give the tiny model sharper logits so teacher/student distributions differ clearly on CPU & GPU.
    model.lm_head.weight = model.lm_head.weight * 6.0
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    teacher = [
        ("speak like this: aye the lamp wants oil", "how is the weather"),
        ("speak like this: tide turns at dusk aye", "any advice for travel"),
    ]
    res = run_context_distillation(
        handle,
        _ChatWordTokenizer(),
        teacher,
        student_system_prompt="reply",
        steps=36,
        lr=1e-2,
        max_tokens=6,
        teacher_topk=16,
        anchor_prompts=["what is two plus two"],
    )
    assert res.teacher_replies == 2
    assert len(res.loss_curve) == 36
    assert res.kl_first > 1e-3
    assert res.kl_last < res.kl_first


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


class _TinyHybridLayer(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, *, linear: bool, q_out: int | None = None) -> None:
        super().__init__()
        self.is_linear = linear
        if linear:
            self.linear_attn = _TinyLinearAttn(d)
        else:
            self.self_attn = _TinySelfAttn(d, q_out or d)
        self.mlp = _TinySparseMoeBlock(d, inter, num_experts)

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

    def __call__(self, ids: mx.array, cache: object | None = None) -> mx.array:
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


def test_portal_include_attn_hybrid_zero_init_and_training(tmp_path: Path) -> None:
    mx.random.seed(0)
    model = _TinyHybridLM(vocab=64, d=16, inter=8, num_experts=4)
    ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    base_logits = model(ids)
    mx.eval(base_logits)

    # Adapts 3 layers: linear (3+3=6 slots) + full q_out=16 (3+4=7 slots) + full q_out=32 (3+4=7 slots)
    handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=3,
        rank=4,
        latent_dim=32,
        hidden_dim=32,
        canonical_dim=16,
        alpha=4.0,
        use_router_bias=True,
        include_attn=True,
    )
    assert len(handle.specs) == 7 + 6 + 7
    assert handle.adapter.soul_bytes() == 128

    # Exact zero-init at step 0
    handle.gate(True)
    handle.refresh_cache()
    zero_logits = model(ids)
    mx.eval(zero_logits)
    assert float(mx.max(mx.abs(zero_logits - base_logits)).item()) == 0.0

    # Training updates both MLP and attention/linear_attn alignment weights
    tok = _WordTokenizer()
    examples = [
        TrainingExample(prompt="ship now", preferred_response="ship today next step verify")
    ]
    res = run_sdft_consolidation(
        handle, tok, examples, mode="source", steps=8, lr=5e-3, kl_weight=0.01, max_kl_gate=5.0
    )
    assert res.promoted is True
    assert res.nll_after < res.nll_before

    # Gating OFF remains bit-exact after training
    handle.gate(False)
    off_logits = model(ids)
    mx.eval(off_logits)
    assert float(mx.max(mx.abs(off_logits - base_logits)).item()) == 0.0

    # Save & reload bundle cleanly
    bundle = tmp_path / "hybrid_bundle"
    handle.adapter.save_bundle(bundle, model_id="tiny/hybrid")
    meta = json.loads(bundle.with_suffix(".json").read_text())
    assert len(meta["slots"]) == len(handle.specs)


def test_stop_grad_layer_wrapper_detaches_gemma_tuple_outputs() -> None:
    from imprint.portal_mlx import StopGradLayerWrapper

    class _TupleLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def __call__(self, x: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array], int]:
            h = self.proj(x)
            return h, (h * 0.5, h * 0.25), 5

    upstream = nn.Linear(8, 8, bias=False)
    wrapped = StopGradLayerWrapper(_TupleLayer(8))
    x = mx.ones((1, 3, 8))

    def loss_fn(mod: nn.Module) -> mx.array:
        h, (k, v), offset = wrapped(mod(x))
        assert offset == 5
        return mx.sum(h) + mx.sum(k) + mx.sum(v)

    _, grads = nn.value_and_grad(upstream, loss_fn)(upstream)
    mx.eval(grads)
    assert float(mx.max(mx.abs(grads["weight"])).item()) == 0.0


def test_load_bundle_rejects_mismatched_shapes_and_missing_keys(tmp_path: Path) -> None:
    import pytest

    mx.random.seed(0)
    src = _TinyMoELM(vocab=64, d=32, inter=16, num_layers=4, num_experts=8, gemma_style=False)
    src_h = attach_portal_to_mlx_model(
        src, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    bundle = tmp_path / "qwen_bundle"
    src_h.adapter.save_bundle(bundle, model_id="tiny/qwen")

    tgt = _TinyMoELM(vocab=64, d=48, inter=24, num_layers=3, num_experts=6, gemma_style=True)
    tgt_h = attach_portal_to_mlx_model(
        tgt, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    with pytest.raises(ValueError, match="does not match adapter shape"):
        tgt_h.adapter.load_bundle(bundle, load_alignment=True)

    # Missing core weights also raise loudly
    bad_bundle = tmp_path / "incomplete"
    np.savez(bad_bundle.with_suffix(".npz"), z_user=np.zeros((32,), dtype=np.float32))
    with pytest.raises(ValueError, match="missing adapter tensors"):
        tgt_h.adapter.load_bundle(bad_bundle, load_alignment=False)


def test_sdft_rolls_back_weights_on_exception(monkeypatch: object) -> None:
    import pytest

    mx.random.seed(0)
    model = _TinyMoELM(vocab=64, d=32, inter=16, num_layers=4, num_experts=8)
    handle = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=4, latent_dim=32, hidden_dim=32, canonical_dim=16
    )
    z_before = np.array(handle.adapter.z_user, copy=True)
    p_out_before = np.array(handle.adapter.alignment.p_out_gate, copy=True)

    import imprint.sdft as sdft_mod

    calls = {"n": 0}
    real_eval = sdft_mod.evaluate_examples_nll_and_kl

    def _boom(*args: object, **kwargs: object) -> tuple[float, float]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("post-eval failure")
        return real_eval(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sdft_mod, "evaluate_examples_nll_and_kl", _boom)  # type: ignore[attr-defined]
    examples = [TrainingExample(prompt="ship now", preferred_response="ship today next step verify")]
    with pytest.raises(RuntimeError, match="post-eval failure"):
        run_sdft_consolidation(handle, _WordTokenizer(), examples, steps=4, lr=5e-3)

    np.testing.assert_array_equal(z_before, np.array(handle.adapter.z_user))
    np.testing.assert_array_equal(p_out_before, np.array(handle.adapter.alignment.p_out_gate))


def test_batched_teacher_replies_preserve_eos_and_match_sequential() -> None:
    from imprint.sdft import _generate_teacher_replies

    class _ScriptedStopLM(nn.Module):
        """Deterministic LM emitting token `prev + 1` until EOS (63), with immediate EOS when prev == 62."""

        def __init__(self, vocab: int = 64) -> None:
            super().__init__()
            self.layers = [nn.Linear(1, 1, bias=False)]
            self.vocab = vocab

        def __call__(self, ids: mx.array, cache: object | None = None) -> mx.array:
            if cache:
                b, t = ids.shape
                zeros = mx.zeros((b, 1, t, 1), dtype=mx.float32)
                cache[0].update_and_fetch(zeros, zeros)  # type: ignore[index]
            # ids: [B, T] -> emit next_tok = min(ids + 1, 63)
            next_tok = mx.minimum(ids + 1, 63)
            logits = mx.full((*ids.shape, self.vocab), -10.0, dtype=mx.float32)
            # Place +10.0 at next_tok using eye lookup
            return logits + 20.0 * mx.eye(self.vocab, dtype=mx.float32)[next_tok]

    tok = _ChatWordTokenizer()
    model = _ScriptedStopLM()
    # Prompt 1 ends at 60 -> emits [61, 62, 63]; Prompt 2 ends at 62 -> immediate EOS [63]
    prefixes = [[10, 60], [10, 62]]
    seq_replies = _generate_teacher_replies(model, tok, prefixes, max_tokens=8, batch_size=1)
    batched_replies = _generate_teacher_replies(model, tok, prefixes, max_tokens=8, batch_size=2)

    assert seq_replies == [[61, 62, 63], [63]]
    assert batched_replies == seq_replies


def test_chat_prefix_ids_falls_back_when_enable_thinking_unsupported() -> None:
    from imprint.sdft import _chat_prefix_ids

    class _NoThinkingTok(_WordTokenizer):
        def apply_chat_template(
            self, messages: list[dict[str, str]], *, tokenize: bool = False, add_generation_prompt: bool = True
        ) -> str:
            return " | ".join(m["content"] for m in messages)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return super().encode(text)

    ids_chat = _chat_prefix_ids(_NoThinkingTok(), "sys", "hello")
    ids_plain = _chat_prefix_ids(_WordTokenizer(), "sys", "hello")
    assert len(ids_chat) >= 2 and len(ids_plain) >= 2
