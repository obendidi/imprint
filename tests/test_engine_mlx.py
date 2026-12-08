"""Unit tests for the real MLXImprintEngine lifecycle, bundle safety, and preview isolation."""

from __future__ import annotations

import json
import sys
import types
import zlib
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi.testclient import TestClient

from imprint.api import create_app
from imprint.config import Settings
from imprint.engine import MLXImprintEngine
from imprint.soul_hub import Soul, save_soul
from imprint.storage import ImprintStore


class _TinySharedMLP(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinySparseMoe(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, num_experts, bias=False)
        self.shared_expert = _TinySharedMLP(d, inter)

    def __call__(self, x: mx.array) -> mx.array:
        return self.shared_expert(x)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, inter: int, num_experts: int, *, gemma_style: bool = False) -> None:
        super().__init__()
        if gemma_style:
            self.mlp = _TinySharedMLP(d, inter)
            self.router = nn.Module()
            self.router.proj = nn.Linear(d, num_experts, bias=False)
        else:
            self.mlp = _TinySparseMoe(d, inter, num_experts)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.mlp(x)


class _TinyLM(nn.Module):
    def __init__(self, d: int, inter: int, num_layers: int, num_experts: int, *, gemma_style: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, d)
        self.layers = [_TinyLayer(d, inter, num_experts, gemma_style=gemma_style) for _ in range(num_layers)]
        self.lm_head = nn.Linear(d, 64, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (zlib.crc32(tok.encode("utf-8")) % 60) for tok in text.split()] or [1]


def _install_fake_mlx_lm(monkeypatch: pytest.MonkeyPatch, loader: Any) -> None:
    fake_mod = types.ModuleType("mlx_lm")
    fake_mod.load = loader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mod)


def _model_factory(fail_ids: set[str] | None = None) -> Any:
    fail_ids = fail_ids or set()

    def _load(model_id: str) -> tuple[Any, Any]:
        if model_id in fail_ids:
            raise RuntimeError(f"failed to load {model_id}")
        mx.random.seed(0)
        if "gemma" in model_id:
            return _TinyLM(d=48, inter=24, num_layers=3, num_experts=6, gemma_style=True), _WordTokenizer()
        return _TinyLM(d=32, inter=16, num_layers=4, num_experts=8, gemma_style=False), _WordTokenizer()

    return _load


def test_restart_boots_active_model_and_skips_foreign_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mlx_lm(monkeypatch, _model_factory())
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        model_id="tiny/qwen",
        engine_mode="mlx",
        adapted_last_n_layers=2,
        lora_rank=4,
        latent_dim=32,
    )
    store = ImprintStore(data_dir / "imprint.db")
    store.add_correction(
        prompt="ship beta now",
        base_response="Maybe later.",
        preferred_response="Ship today. Next step: send install link.",
        note="direct",
    )

    eng = MLXImprintEngine(cfg, store)
    res = eng.consolidate(mode="source", steps=8, lr=5e-4, kl_weight=0.05)
    assert res["run"]["promoted"] is True

    port_res = eng.port_to_model("tiny/gemma", steps=6)
    assert port_res["promoted"] is True
    assert store.get_profile()["active_model_id"] == "tiny/gemma"
    meta = json.loads((data_dir / "imprints" / "active_imprint.json").read_text())
    assert meta["model_id"] == "tiny/gemma"

    # Restart without IMPRINT_MODEL override: boots persisted active_model_id (tiny/gemma) cleanly
    restarted = MLXImprintEngine(cfg, store)
    assert restarted.model_id == "tiny/gemma"
    restarted.ensure_loaded()
    assert restarted.loaded is True
    assert restarted.handle.adapter.alignment.p_in_gate.shape[0] == 48

    # Restart WITH explicit IMPRINT_MODEL=tiny/qwen: reads meta first, keeps Qwen alignment shapes
    override_cfg = Settings(
        data_dir=data_dir,
        model_id="tiny/qwen",
        model_id_explicit=True,
        engine_mode="mlx",
        adapted_last_n_layers=2,
        lora_rank=4,
        latent_dim=32,
    )
    overridden = MLXImprintEngine(override_cfg, store)
    assert overridden.model_id == "tiny/qwen"
    overridden.ensure_loaded()
    assert overridden.handle.adapter.alignment.p_in_gate.shape[0] == 32
    # Forward pass with adapter ON succeeds without shape mismatch (alignment stayed zero-init)
    overridden.handle.gate(True)
    overridden.handle.refresh_cache()
    out = overridden.model(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 4, 64)


def test_failed_port_recovers_source_model_and_never_leaves_loaded_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_ids = {"bad/model"}
    _install_fake_mlx_lm(monkeypatch, _model_factory(fail_ids=fail_ids))
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        model_id="tiny/qwen",
        engine_mode="mlx",
        adapted_last_n_layers=2,
        lora_rank=4,
        latent_dim=32,
    )
    store = ImprintStore(data_dir / "imprint.db")
    store.add_correction(
        prompt="cut scope",
        base_response="Let us discuss.",
        preferred_response="Cut scope to 3 flows. Next step: freeze.",
    )
    eng = MLXImprintEngine(cfg, store)
    eng.ensure_loaded()

    with pytest.raises(RuntimeError, match="failed to load bad/model"):
        eng.port_to_model("bad/model", steps=4)

    # Source model was restored cleanly instead of leaving model=None, loaded=True
    assert eng.loaded is True
    assert eng.model_id == "tiny/qwen"
    assert eng.model is not None and eng.handle is not None

    # Even if restoring the source model also fails, loaded becomes False (never loaded=True with None)
    fail_ids.add("tiny/qwen")
    with pytest.raises(RuntimeError, match="failed to load bad/model"):
        eng.port_to_model("bad/model", steps=4)
    assert eng.loaded is False
    assert eng.model is None
    assert eng.model_id == "tiny/qwen"
    assert eng.load_error is not None


def test_port_rejects_empty_corrections_and_rolls_back_unpromoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mlx_lm(monkeypatch, _model_factory())
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        model_id="tiny/qwen",
        engine_mode="mlx",
        adapted_last_n_layers=2,
        lora_rank=4,
        latent_dim=32,
    )
    store = ImprintStore(data_dir / "imprint.db")
    eng = MLXImprintEngine(cfg, store)
    eng.ensure_loaded()

    # Empty corrections fails before unloading the active model
    with pytest.raises(ValueError, match="Add at least one"):
        eng.port_to_model("tiny/gemma", steps=4)
    assert eng.loaded is True
    assert eng.model_id == "tiny/qwen"

    # Unpromoted port restores the source model and keeps active_model_id unchanged
    store.add_correction(
        prompt="ship now",
        base_response="Maybe.",
        preferred_response="Ship now. Next step: deploy.",
        note="concise",
    )
    import imprint.sdft as sdft_mod

    captured: dict[str, Any] = {}

    def _fake_unpromoted(handle: Any, tokenizer: Any, examples: Any, **kwargs: Any) -> Any:
        captured["style_hint"] = examples[0].style_hint
        captured["kl_weight"] = kwargs["kl_weight"]
        return sdft_mod.ConsolidationMetrics(
            steps=kwargs["steps"],
            nll_before=2.0,
            nll_after=2.5,
            kl_drift=2.0,
            eval_gate_passed=False,
            promoted=False,
            wall_seconds=0.1,
            loss_curve=[2.0],
        )

    monkeypatch.setattr(sdft_mod, "run_sdft_consolidation", _fake_unpromoted)
    out = eng.port_to_model("tiny/gemma", steps=4)
    assert out["promoted"] is False
    assert captured["style_hint"] == "concise"
    assert captured["kl_weight"] == 0.3
    assert eng.loaded is True
    assert eng.model_id == "tiny/qwen"
    assert store.get_profile()["active_model_id"] == "tiny/qwen"


def test_consolidate_prioritizes_pending_user_examples_and_marks_only_visited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_mlx_lm(monkeypatch, _model_factory())
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        model_id="tiny/qwen",
        engine_mode="mlx",
        adapted_last_n_layers=2,
        lora_rank=4,
        latent_dim=32,
    )
    store = ImprintStore(data_dir / "imprint.db")
    # Simulate onboarding: 4 user-pasted messages inserted first (IDs 1..4), then 6 preset pairs (IDs 5..10)
    user_ids = [
        store.add_correction(
            prompt=f"user prompt {i}",
            base_response="",
            preferred_response=f"user reply {i} next step ship",
        ).id
        for i in range(4)
    ]
    preset_ids = [
        store.add_correction(
            prompt=f"preset prompt {i}",
            base_response="",
            preferred_response=f"preset reply {i} next step check",
        ).id
        for i in range(6)
    ]

    eng = MLXImprintEngine(cfg, store)
    res = eng.consolidate(mode="source", steps=4, lr=5e-4, kl_weight=0.05)
    assert res["run"]["promoted"] is True

    by_id = {c.id: c.consumed for c in store.list_corrections()}
    # All 4 user messages (IDs 1..4) were visited and marked consumed
    assert all(by_id[cid] is True for cid in user_ids)
    # The 6 unvisited preset pairs remain pending
    assert all(by_id[cid] is False for cid in preset_ids)


def test_preview_mode_isolates_real_imprint_workspace(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    imprints = data_dir / "imprints"
    imprints.mkdir(parents=True)
    # Seed a real workspace with active_imprint.npz, real soul.json, and a pending correction
    np.savez(imprints / "active_imprint.npz", z_user=np.zeros((256,), dtype=np.float32))
    real_soul = Soul(
        z=np.ones((256,), dtype=np.float32) * 0.25,
        origin="examples",
        source_model_id="mlx-community/Qwen3.6-35B-A3B-4bit",
        calibration_tier="88-persona+causal",
        created_at=1234.0,
    )
    save_soul(imprints / "soul.json", real_soul)
    real_soul_raw = (imprints / "soul.json").read_text()

    real_store = ImprintStore(data_dir / "imprint.db")
    corr = real_store.add_correction(
        prompt="Real question",
        base_response="Base",
        preferred_response="Real preferred reply.",
    )

    # Start preview mode pointing at the same data_dir
    client = TestClient(create_app(Settings(data_dir=data_dir, engine_mode="mock")))
    client.post(
        "/api/corrections",
        json={"prompt": "Preview q", "preferred_response": "Preview reply."},
    )
    assert client.post("/api/consolidate", json={"mode": "source", "steps": 4}).status_code == 200
    assert client.post("/api/cold-start", json={"messages": ["Short. Direct."]}).status_code == 200

    # Real DB and real soul.json are completely untouched
    reloaded = [c for c in real_store.list_corrections() if c.id == corr.id]
    assert len(reloaded) == 1 and reloaded[0].consumed is False
    assert real_store.list_consolidations() == []
    assert (imprints / "soul.json").read_text() == real_soul_raw
