"""Tests for Slice B ML fixes, compiler candidate isolation, and EngineProtocol conformance."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from imprint.cartridge import inspect_cartridge
from imprint.compiler import (
    OnlineLoopBreaker,
    compile_portal_cartridge,
    make_control_token_logits_processor,
)
from imprint.config import Settings
from imprint.contracts import (
    ChatSpec,
    CompileSpec,
    EngineProtocol,
    Term,
)
from imprint.engine import MLXImprintEngine, MockImprintEngine, has_real_imprint_data
from imprint.platonic import orthogonalize_control_tokens
from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import (
    _assistant_turn_suffix,
    _encode_pair,
    _forward_sliced_logits,
    _infer_model_dtype,
)
from imprint.storage import ImprintStore


class _ToyVocabTokenizer:
    eos_token = "<eos>"
    eos_token_ids = [1, 106]

    def __init__(self, *, gemma_style: bool = False) -> None:
        self.gemma_style = gemma_style
        self._vocab: dict[str, int] = {
            "<eos>": 1,
            "<|think|>": 98,
            "<|channel>": 100,
            "<channel|>": 101,
            "<turn|>": 106,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool = False, add_generation_prompt: bool = False, **_: Any
    ) -> str:
        eot = "<turn|>\n" if self.gemma_style else "<eos>\n"
        parts = [f"<{m['role']}>{m['content']}{eot}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for special, sid in self._vocab.items():
                if text.startswith(special, i):
                    out.append(sid)
                    i += len(special)
                    matched = True
                    break
            if not matched:
                out.append(2 + (ord(text[i]) % 30))
                i += 1
        return out or [2]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + (t % 26)) for t in ids)


class _ToyLlamaBlock(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
        self.mlp.up_proj = nn.Linear(d, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, d, bias=False)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.v_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x))
        h = x + 0.1 * a
        m = self.mlp.down_proj(nn.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return h + 0.1 * m


class _ToyInner(nn.Module):
    def __init__(self, vocab: int, d: int, inter: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = [_ToyLlamaBlock(d, inter) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d)

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _ToyDenseLM(nn.Module):
    def __init__(
        self,
        vocab: int = 128,
        d: int = 16,
        inter: int = 8,
        n_layers: int = 3,
        *,
        model_type: str = "llama",
        tied: bool = True,
        softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.model_type = model_type
        self.tie_word_embeddings = tied
        self.final_logit_softcapping = softcap
        self.model = _ToyInner(vocab, d, inter, n_layers)
        if not tied:
            self.lm_head = nn.Linear(d, vocab, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.model(ids)
        logits = self.model.embed_tokens.as_linear(h) if self.tie_word_embeddings else self.lm_head(h)
        if self.final_logit_softcapping is not None:
            logits = mx.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        return logits


def test_gemma4_end_of_turn_suffix_detected_instead_of_eos() -> None:
    tok = _ToyVocabTokenizer(gemma_style=True)
    assert _assistant_turn_suffix(tok) == "<turn|>"
    ids, resp_start = _encode_pair(tok, "sys", "hello", "world")
    id_list = ids[0].tolist()
    assert id_list[-1] == 106  # <turn|>, NOT <eos>=1!
    assert resp_start < len(id_list)


def test_forward_sliced_logits_parity_and_dtype_inference() -> None:
    mx.random.seed(5)
    ids = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)

    # Tied Llama-style model
    llama = _ToyDenseLM(model_type="llama", tied=True, softcap=None)
    full = llama(ids)[:, 3 - 1 : -1, :]
    sliced = _forward_sliced_logits(llama, ids, 3)
    mx.eval(full, sliced)
    np.testing.assert_allclose(np.array(sliced), np.array(full), rtol=1e-5, atol=1e-6)
    assert _infer_model_dtype(llama) is None  # float32 toy model

    # Gemma-4 style with softcap + bf16 norm
    gemma = _ToyDenseLM(model_type="gemma4_text", tied=True, softcap=30.0)
    full_g = gemma(ids)[:, 2 - 1 : -1, :]
    sliced_g = _forward_sliced_logits(gemma, ids, 2)
    mx.eval(full_g, sliced_g)
    np.testing.assert_allclose(np.array(sliced_g), np.array(full_g), rtol=1e-5, atol=1e-6)

    # Quantized-style bf16 scales detection
    gemma.model.norm.weight = gemma.model.norm.weight.astype(mx.bfloat16)
    assert _infer_model_dtype(gemma) == mx.bfloat16


def test_lab_distill_shared_sys_draws_no_duplicates() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "lab_distill", Path(__file__).resolve().parents[1] / "scripts" / "lab_distill.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    char = {"train": [{"reply": f"unique voice line {i}"} for i in range(32)]}
    pairs = mod.build_teacher_pairs(char, n_prompts=96, draws=2, seed=0, shared_sys_draws=8)
    assert len(pairs) == 192
    assert len(set(pairs)) == 192


def test_gemma4_control_token_orthogonalization_and_logits_mask() -> None:
    mx.random.seed(9)
    model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=2, model_type="gemma4_text")
    tok = _ToyVocabTokenizer(gemma_style=True)
    raw_v = np.random.default_rng(0).normal(size=(16,)).astype(np.float32)
    out = orthogonalize_control_tokens(model, tok, {1: raw_v}, final_layer=1)

    ctrl_emb = model.model.embed_tokens(mx.array([98, 100, 101], dtype=mx.int32))
    mx.eval(ctrl_emb)
    dots = np.array(ctrl_emb, dtype=np.float64) @ out[1].astype(np.float64)
    assert float(np.max(np.abs(dots))) < 1e-5

    proc = make_control_token_logits_processor(tok)
    assert proc is not None
    logits = mx.zeros((1, 128), dtype=mx.float32)
    masked = proc([], logits)
    mx.eval(masked)
    for tid in (98, 100, 101):
        assert float(masked[0, tid].item()) < -1e8
    assert float(masked[0, 5].item()) == 0.0


def test_online_loop_breaker() -> None:
    breaker = OnlineLoopBreaker(ngram=4, repeats=3)
    seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    assert not any(breaker.push(t) for t in seq)
    loop_seq = [10, 20, 30, 40] * 3
    tripped = [breaker.push(t) for t in loop_seq]
    assert tripped[-1] is True
    assert not any(tripped[:-1])


def test_compile_cartridge_isolation_and_cancel_restores_resident(tmp_path: Path) -> None:
    mx.random.seed(13)
    model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=3, model_type="llama")
    tok = _ToyVocabTokenizer(gemma_style=False)
    active = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
    )
    active.adapter.z_user = mx.ones((8,)) * 3.14
    active.refresh_cache()
    orig_z = np.array(active.adapter.z_user, copy=True)

    from imprint.contracts import BaseRef

    base = BaseRef("mlx-community/Llama-3.2-3B-Instruct-4bit", "a" * 40)
    req = CompileSpec(
        name="wenna",
        base=base,
        examples=(("hi", "hello there"), ("why", "because")),
        steps=2,
        lr=1e-3,
        recipe="fast",
        include_card=False,
    )
    dest = tmp_path / "wenna.soul"
    cancel = threading.Event()
    art = compile_portal_cartridge(model, tok, active, req, dest, cancel)
    assert dest.is_file()
    assert inspect_cartridge(dest).digest == art.digest
    # Resident active handle weights and wrappers must remain intact!
    np.testing.assert_array_equal(np.array(active.adapter.z_user), orig_z)
    assert active.enabled is True

    # Cancelled compile leaves no file and still restores resident handle
    cancel.set()
    dest_cancel = tmp_path / "cancelled.soul"
    with pytest.raises(InterruptedError):
        compile_portal_cartridge(model, tok, active, req, dest_cancel, cancel)
    assert not dest_cancel.exists()
    np.testing.assert_array_equal(np.array(active.adapter.z_user), orig_z)


def test_engine_protocol_mock_roundtrip_and_readonly_data_check(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path, engine_mode="mock")
    store = ImprintStore(tmp_path / "imprint.db")
    mock_eng = MockImprintEngine(cfg, store)
    mlx_eng = MLXImprintEngine(cfg, store)
    assert isinstance(mock_eng, EngineProtocol)
    assert isinstance(mlx_eng, EngineProtocol)

    # Empty data dir -> False
    assert has_real_imprint_data(tmp_path) is False

    # Installing an immutable .soul object does NOT mark data_dir as mutable real workbench data
    # so `IMPRINT_ENGINE=mock imprint serve x.soul` serves the installed soul instead of diverting.
    dest = tmp_path / "cartridges" / "objects" / "demo.soul"
    spec = CompileSpec(
        name="demo",
        base=mock_eng.base_ref(),
        examples=(("q", "a"),),
        include_card=True,
    )
    art = mock_eng.compile_cartridge(spec, dest, threading.Event())
    assert inspect_cartridge(dest).digest == art.digest
    assert has_real_imprint_data(tmp_path) is False

    # Mutable active_imprint.npz DOES mark data_dir as real workbench data
    imprints = tmp_path / "imprints"
    imprints.mkdir(parents=True, exist_ok=True)
    (imprints / "active_imprint.npz").write_bytes(b"npz")
    assert has_real_imprint_data(tmp_path) is True

    chat_req = ChatSpec(model="demo", messages=(("user", "test"),), max_tokens=20)
    deltas = list(mock_eng.stream_chat(chat_req, (Term(art, 1.0),), threading.Event()))
    assert "".join(d.text for d in deltas).startswith("Direct call")
    assert deltas[-1].finish_reason in ("stop", "length")


def test_mlx_base_ref_loads_uncached_hf_model_and_slot_cache_avoids_rereads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imprint.cartridge as cartridge_mod
    from imprint.cartridge import write_portal_cartridge
    from imprint.contracts import BaseRef
    from imprint.portal_mlx import export_adapter_to_portal_payload

    # Point HF cache to an empty temp dir -> uncached HF repo must call ensure_loaded()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_empty"))
    model_id = "org/uncached-model"
    real_rev = "1" * 40
    cfg = Settings(data_dir=tmp_path / "data", engine_mode="mlx", model_id=model_id, model_id_explicit=True)
    store = ImprintStore(cfg.data_dir / "imprint.db")
    eng = MLXImprintEngine(cfg, store)

    loaded_calls = 0

    def _fake_ensure_loaded() -> None:
        nonlocal loaded_calls
        loaded_calls += 1
        ref_file = tmp_path / "hf_empty" / "models--org--uncached-model" / "refs" / "main"
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(real_rev + "\n", encoding="utf-8")
        eng.model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=2, model_type="llama")
        eng.handle = attach_portal_to_mlx_model(
            eng.model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
        )
        eng.loaded = True

    monkeypatch.setattr(eng, "ensure_loaded", _fake_ensure_loaded)
    base = eng.base_ref()
    assert loaded_calls == 1
    assert base == BaseRef(model_id=model_id, revision=real_rev)

    # Write a valid .soul cartridge for this toy model and verify _materialize_terms_locked reads disk ONCE
    portal, weights = export_adapter_to_portal_payload(eng.handle.adapter)
    soul_path = tmp_path / "cached.soul"
    art = write_portal_cartridge(soul_path, base=base, portal=portal, weights=weights)

    read_calls = 0
    orig_read_portal = cartridge_mod.read_portal

    def _counting_read_portal(path: Path):
        nonlocal read_calls
        read_calls += 1
        return orig_read_portal(path)

    monkeypatch.setattr(cartridge_mod, "read_portal", _counting_read_portal)
    eng._materialize_terms_locked((Term(art, 1.0),))
    eng._materialize_terms_locked((Term(art, 1.0),))
    eng._materialize_terms_locked((Term(art, 0.5),))
    assert read_calls == 1


def test_deep_recipe_anchors_are_disjoint_from_eval_sets() -> None:
    import json

    from imprint.contracts import SPECIMEN_PROMPTS
    from imprint.corpus import FOUNDER_VOICE_HELDOUT, GENERIC_QA, QA_ANCHOR_PROMPTS

    def _stem(text: str) -> str:
        return text.split("?")[0].strip().lower()

    assert len(QA_ANCHOR_PROMPTS) == 16
    anchor_stems = {_stem(q) for q in QA_ANCHOR_PROMPTS}
    assert len(anchor_stems) == len(QA_ANCHOR_PROMPTS)

    eval_stems = {_stem(q) for q, _ in GENERIC_QA}
    eval_stems |= {_stem(ex.prompt) for ex in FOUNDER_VOICE_HELDOUT}
    eval_stems |= {_stem(p) for p in SPECIMEN_PROMPTS}
    bench_qa_path = Path(__file__).resolve().parents[1] / "benchmarks" / "generic_qa.json"
    if bench_qa_path.is_file():
        bench_items = json.loads(bench_qa_path.read_text(encoding="utf-8"))["items"]
        eval_stems |= {_stem(item["prompt"]) for item in bench_items}

    assert anchor_stems.isdisjoint(eval_stems), f"Anchor/eval leak: {anchor_stems & eval_stems}"


def test_deep_recipe_uses_disjoint_qa_anchors_not_generic_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imprint.compiler as compiler_mod
    from imprint.contracts import BaseRef
    from imprint.corpus import GENERIC_QA, QA_ANCHOR_PROMPTS
    from imprint.sdft import DistillationCacheItem, DistillationMetrics

    mx.random.seed(21)
    model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=3, model_type="llama")
    tok = _ToyVocabTokenizer(gemma_style=False)
    active = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
    )

    seen_calls: list[tuple[bool, list[str]]] = []

    def _fake_precompute(handle, tokenizer, pairs, *, is_anchor=False, **kwargs):
        seen_calls.append((bool(is_anchor), [msg for _, msg in pairs]))
        return [DistillationCacheItem(s_ids=[2, 3, 4], s_start=2, is_anchor=is_anchor)], 0.0, 0.0

    def _fake_train(handle, train_items, *, anchor_items=None, **kwargs):
        return DistillationMetrics(
            steps=1,
            teacher_replies=len(train_items),
            kl_first=0.5,
            kl_last=0.2,
            wall_seconds=0.01,
            loss_curve=[0.5, 0.2],
            anchor_replies=len(anchor_items or []),
        )

    monkeypatch.setattr(compiler_mod, "precompute_distillation_cache", _fake_precompute)
    monkeypatch.setattr(compiler_mod, "train_from_distillation_cache", _fake_train)

    req = CompileSpec(
        name="deep-check",
        base=BaseRef("mlx-community/Llama-3.2-3B-Instruct-4bit", "b" * 40),
        teacher_prompt="Speak concisely.",
        train_prompts=("Should we ship now?",),
        steps=2,
        lr=1e-3,
        recipe="deep",
        include_card=False,
    )
    dest = tmp_path / "deep.soul"
    compile_portal_cartridge(model, tok, active, req, dest, threading.Event())
    assert dest.is_file()

    anchor_calls = [msgs for is_anc, msgs in seen_calls if is_anc]
    assert len(anchor_calls) == 1
    assert tuple(anchor_calls[0]) == QA_ANCHOR_PROMPTS
    generic_questions = {q for q, _ in GENERIC_QA}
    assert generic_questions.isdisjoint(set(anchor_calls[0]))


def test_deep_recipe_with_examples_runs_context_distillation_and_disjoint_anchors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imprint.compiler as compiler_mod
    from imprint.contracts import BaseRef
    from imprint.corpus import QA_ANCHOR_PROMPTS
    from imprint.sdft import DistillationCacheItem, DistillationMetrics

    mx.random.seed(23)
    model = _ToyDenseLM(vocab=128, d=16, inter=8, n_layers=3, model_type="llama")
    tok = _ToyVocabTokenizer(gemma_style=False)
    active = attach_portal_to_mlx_model(
        model, last_n_layers=2, rank=2, latent_dim=8, hidden_dim=16, canonical_dim=4
    )

    def _forbid_sft(*args, **kwargs):
        raise AssertionError("deep recipe with examples must distill, not run raw SFT")

    seen: list[tuple[bool, list[tuple[str, str]]]] = []

    def _fake_precompute(handle, tokenizer, pairs, *, is_anchor=False, **kwargs):
        seen.append((bool(is_anchor), list(pairs)))
        return [DistillationCacheItem(s_ids=[2, 3, 4], s_start=2, is_anchor=is_anchor)], 0.0, 0.0

    def _fake_train(handle, train_items, *, anchor_items=None, grad_accum=1, **kwargs):
        assert anchor_items is not None
        assert grad_accum == 4
        return DistillationMetrics(
            steps=2,
            teacher_replies=len(train_items),
            kl_first=0.5,
            kl_last=0.2,
            wall_seconds=0.01,
            loss_curve=[0.5, 0.2],
            anchor_replies=len(anchor_items),
        )

    monkeypatch.setattr(compiler_mod, "run_sdft_consolidation", _forbid_sft)
    monkeypatch.setattr(compiler_mod, "precompute_distillation_cache", _fake_precompute)
    monkeypatch.setattr(compiler_mod, "train_from_distillation_cache", _fake_train)

    req = CompileSpec(
        name="wenna-deep",
        base=BaseRef("mlx-community/Llama-3.2-3B-Instruct-4bit", "c" * 40),
        examples=(
            ("Reply to the user.", "Trim the wick before dusk."),
            ("Reply to the user.", "Check the shutters when the gale turns."),
        ),
        train_prompts=("What do you make of phones?", "Is it ever right to lie?"),
        steps=4,
        lr=4e-4,
        recipe="deep",
        include_card=False,
    )
    dest = tmp_path / "wenna-deep.soul"
    compile_portal_cartridge(model, tok, active, req, dest, threading.Event())
    assert dest.is_file()

    teacher_calls = [pairs for is_anc, pairs in seen if not is_anc]
    anchor_calls = [pairs for is_anc, pairs in seen if is_anc]
    assert len(teacher_calls) == 1
    assert [msg for _, msg in teacher_calls[0]] == [
        "What do you make of phones?",
        "Is it ever right to lie?",
    ]
    assert "Trim the wick before dusk." in teacher_calls[0][0][0]
    assert "Do not quote these lines." in teacher_calls[0][0][0]
    assert len(anchor_calls) == 1
    assert tuple(msg for _, msg in anchor_calls[0]) == QA_ANCHOR_PROMPTS
