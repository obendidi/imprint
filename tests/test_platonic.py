"""CPU unit tests for PlatonicSoulEngine (PureGPA hub, QA null-space projection, handle safety)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from imprint.platonic import (
    N_SLOTS,
    SLOT_DIM,
    PlatonicSoulEngine,
    attach_null_space,
    build_hub,
    decode_steering,
    hub_signature,
    load_gates,
)
from imprint.portal_mlx import get_model_layers


class _TinyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d

    def __call__(self, x: mx.array) -> mx.array:
        return x


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int, d: int) -> None:
        super().__init__()
        self.model = SimpleNamespace(layers=[_TinyLayer(d) for _ in range(n_layers)])


def _synthetic_taps(
    n_personas: int = 8,
    models: dict[str, tuple[list[int], int]] | None = None,
    seed: int = 0,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    models = models or {
        "qwen36": ([0, 1, 2, 3], 16),
        "gemma4": ([0, 1, 2, 3], 20),
        "llama32": ([0, 1, 2, 3], 24),
    }
    latent = rng.standard_normal((n_personas, 6))
    rep_rows: dict[str, dict[int, np.ndarray]] = {}
    qa_taps: dict[str, dict[int, np.ndarray]] = {}
    for m, (layers, d) in models.items():
        rep_rows[m] = {}
        qa_taps[m] = {}
        for li in layers:
            w = rng.standard_normal((6, d))
            rep_rows[m][li] = (latent @ w + 0.05 * rng.standard_normal((n_personas, d))).astype(np.float64)
            qa_taps[m][li] = rng.standard_normal((10, d)).astype(np.float64)
    return rep_rows, qa_taps


def test_build_hub_edge_cases_and_three_models() -> None:
    rep, qa = _synthetic_taps(n_personas=8)
    hub, coords = build_hub(rep, qa)
    assert coords.shape == (8, N_SLOTS * SLOT_DIM)
    assert np.isfinite(coords).all()

    # Static chain round-trip stays well-defined
    eng = PlatonicSoulEngine(latent_dim=256)
    c_score = eng.chain_consistency(hub, coords)
    assert 0.99 <= c_score <= 1.0001

    # Single model family without qwen36 must not produce NaN or KeyError
    rep1, qa1 = _synthetic_taps(n_personas=6, models={"custom": ([0, 1, 2, 3], 16)})
    hub1, coords1 = build_hub(rep1, qa1)
    assert np.isfinite(coords1).all()
    vecs, _ = decode_steering(hub1, "custom", coords1[0])
    assert all(np.isfinite(v).all() for v in vecs.values())

    # Fewer than 2 personas raises ValueError
    rep_bad, qa_bad = _synthetic_taps(n_personas=1)
    with pytest.raises(ValueError, match="at least 2"):
        build_hub(rep_bad, qa_bad)


def test_null_space_attached_per_model_matches_attaching_all_at_build() -> None:
    rep, qa = _synthetic_taps(n_personas=8)
    full, _ = build_hub(rep, qa)
    lazy, _ = build_hub(rep)
    z = np.random.default_rng(3).standard_normal(256)

    with pytest.raises(RuntimeError, match="attach_null_space"):
        decode_steering(lazy, "gemma4", z)
    with pytest.raises(RuntimeError, match="attach_null_space"):
        PlatonicSoulEngine(latent_dim=256).attach_target_adapter(_TinyModel(4, 20), "gemma4", lazy)
    with pytest.raises(KeyError, match="miss layers"):
        attach_null_space(lazy, "gemma4", {0: qa["gemma4"][0]})

    for m in qa:
        attach_null_space(lazy, m, qa[m])
        attach_null_space(lazy, m, qa[m])  # second call is a no-op
        a, _ = decode_steering(full, m, z)
        b, _ = decode_steering(lazy, m, z)
        assert all(np.array_equal(a[li], b[li]) for li in a)


def test_target_handle_zero_origin_toggle_off_detach_and_double_attach() -> None:
    rep, qa = _synthetic_taps(n_personas=8)
    hub, coords = build_hub(rep, qa)
    hub.tap_layers["llama32"] = [0, 1, 2, 3]
    for j in range(N_SLOTS):
        hub.payload["slots"][j]["llama32"]["layer"] = j

    model = _TinyModel(4, 24)
    orig_layers = list(get_model_layers(model))
    eng = PlatonicSoulEngine(latent_dim=256)
    handle = eng.attach_target_adapter(model, "llama32", hub)

    # Double attach refused cleanly
    with pytest.raises(RuntimeError, match="already"):
        eng.attach_target_adapter(model, "llama32", hub)

    x = mx.ones((1, 3, 24), dtype=mx.float32)

    # z=0 adds exact zero
    handle.gate(True)
    handle.apply_soul(np.zeros((256,), dtype=np.float32))
    out_zero = get_model_layers(model)[0](x)
    mx.eval(out_zero)
    assert float(mx.max(mx.abs(out_zero - x)).item()) == 0.0

    # Non-zero soul changes output when ON, bit-exact untouched when OFF
    handle.apply_soul(coords[0].astype(np.float32))
    out_on = get_model_layers(model)[0](x)
    handle.gate(False)
    out_off = get_model_layers(model)[0](x)
    mx.eval(out_on, out_off)
    assert float(mx.max(mx.abs(out_on - x)).item()) > 0.0
    assert float(mx.max(mx.abs(out_off - x)).item()) == 0.0

    # Detach restores exact original layer objects and refuses further apply_soul
    handle.detach()
    assert list(get_model_layers(model)) == orig_layers
    with pytest.raises(RuntimeError, match="detached"):
        handle.apply_soul(coords[0].astype(np.float32))


def test_load_gates_matrix_and_qa_nullspace_projection(tmp_path: Path) -> None:
    rep, qa = _synthetic_taps(n_personas=8)
    hub, _ = build_hub(rep, qa)
    slots = hub.payload["slots"]
    k = hub.payload["rep_dim"]
    d = 20
    r = 4

    # 1. Anti-leakage U* ID raises ValueError
    bad_path = tmp_path / "leak.npz"
    np.savez(bad_path, rep_dim=k, persona_ids=np.array(["P01", "U01"]))
    with pytest.raises(ValueError, match="Anti-leakage"):
        load_gates(bad_path, slots, k)

    # 2. Valid dynamic gate file loads and projects dynamic V strictly orthogonal to U_null
    valid_path = tmp_path / "valid.npz"
    rng = np.random.default_rng(7)
    data: dict[str, np.ndarray] = {
        "rep_dim": np.array(k),
        "persona_ids": np.array(["P01", "P02"]),
        "gemma4_sig": hub_signature(slots, "gemma4"),
        "gemma4_gain": np.array(1.0),
    }
    for j in range(N_SLOTS):
        data[f"gemma4_u{j}"] = rng.standard_normal((d,)).astype(np.float32)
        data[f"gemma4_b{j}"] = np.array(0.0, dtype=np.float32)
        data[f"gemma4_U{j}"] = rng.standard_normal((d, r)).astype(np.float32)
        data[f"gemma4_G{j}"] = rng.standard_normal((N_SLOTS * SLOT_DIM, r)).astype(np.float32)
        data[f"gemma4_V{j}"] = rng.standard_normal((r, d)).astype(np.float32)
    np.savez(valid_path, **data)

    loaded = load_gates(valid_path, slots, k, require_dynamic=True)
    assert "gemma4" in loaded and "V" in loaded["gemma4"]
    # load_gates returns V as stored; attaching the model's null space projects it
    assert np.array_equal(loaded["gemma4"]["V"][0], data["gemma4_V0"])
    gated_hub, _ = build_hub(rep, qa, gate_file=valid_path)
    for j in range(N_SLOTS):
        v_mat = gated_hub.payload["causal"]["gemma4"]["V"][j].astype(np.float64)
        u_null = gated_hub.payload["slots"][j]["gemma4"]["U_null"]
        assert float(np.max(np.abs(v_mat @ u_null))) < 1e-5

    # 3. Signature mismatch is skipped cleanly
    data["gemma4_sig"] = data["gemma4_sig"] + 10.0
    sig_bad = tmp_path / "sig_bad.npz"
    np.savez(sig_bad, **data)
    assert load_gates(sig_bad, slots, k) == {}

    # 4. u/b-only gate loads when require_dynamic=False and skips when require_dynamic=True
    ub_data = {
        "rep_dim": np.array(k),
        "persona_ids": np.array(["P01", "P02"]),
        "gemma4_sig": hub_signature(slots, "gemma4"),
        "gemma4_gain": np.array(1.0),
    }
    for j in range(N_SLOTS):
        ub_data[f"gemma4_u{j}"] = rng.standard_normal((d,)).astype(np.float32)
        ub_data[f"gemma4_b{j}"] = np.array(0.0, dtype=np.float32)
    ub_path = tmp_path / "ub_only.npz"
    np.savez(ub_path, **ub_data)
    assert load_gates(ub_path, slots, k, require_dynamic=True) == {}
    assert "gemma4" in load_gates(ub_path, slots, k, require_dynamic=False)


def test_get_model_layers_supports_qwen_gemma_and_llama_layouts() -> None:
    qwen_like = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=["q0", "q1"])))
    llama_like = SimpleNamespace(model=SimpleNamespace(layers=["l0", "l1"]))
    assert get_model_layers(qwen_like) is qwen_like.language_model.model.layers
    assert get_model_layers(llama_like) is llama_like.model.layers


def test_fresh_clone_calibration_tier_reports_fallback_when_env_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    rep, qa = _synthetic_taps(n_personas=6)
    pc = {m: {li: arr[:4] for li, arr in layers.items()} for m, layers in rep.items()}
    train_taps = {
        f"P{i:02d}": {m: {li: arr[i : i + 1] for li, arr in layers.items()} for m, layers in rep.items()}
        for i in range(6)
    }
    eng = PlatonicSoulEngine(latent_dim=256)
    hub = eng.calibrate_hub(pc, train_taps, qa)
    assert hub.payload["calibration_tier"] == "6-persona-closed-form"
    assert hub.payload["causal"] == {}
