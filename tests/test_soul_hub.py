"""Unit tests for the app's hub runtime: soul file, model mapping, calibration and QA cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import imprint.soul_hub as soul_hub
from imprint.platonic import MODEL_REGISTRY, decode_steering
from imprint.soul_hub import HubRuntime, HubUnavailable, Soul, hub_family, load_soul, save_soul

DIMS = {"qwen36": 16, "gemma4": 20, "llama32": 24}


def _write_calibration(base: Path, n_personas: int = 10) -> None:
    rng = np.random.default_rng(0)
    latent = rng.standard_normal((n_personas, 6))
    arrays: dict[str, np.ndarray] = {
        "persona_ids": np.array([f"P{i + 1:02d}" for i in range(n_personas)]),
    }
    for m, d in DIMS.items():
        for li in MODEL_REGISTRY[m]["tap_layers"]:
            w = rng.standard_normal((6, d))
            arrays[f"rep88_{m}_L{li}"] = latent @ w + 0.05 * rng.standard_normal((n_personas, d))
    (base / "synthetic_personas").mkdir(parents=True)
    np.savez(base / "synthetic_personas" / "train88_taps.npz", **arrays)


def _fake_qa(model_key: str) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(1)
    return {li: rng.standard_normal((16, DIMS[model_key])) for li in MODEL_REGISTRY[model_key]["tap_layers"]}


def test_hub_family_maps_calibrated_model_ids_only() -> None:
    assert hub_family("mlx-community/Qwen3.6-35B-A3B-4bit") == "qwen36"
    assert hub_family("lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit") == "gemma4"
    assert hub_family("mlx-community/Qwen3-1.7B-4bit") is None


def test_soul_file_round_trips_as_1024_bytes_and_rejects_bad_data(tmp_path: Path) -> None:
    z = np.random.default_rng(2).standard_normal(256).astype(np.float32)
    soul = Soul(z=z, origin="cold_start", source_model_id="", calibration_tier="t", created_at=1.0)
    path = tmp_path / "soul.json"
    save_soul(path, soul)
    data = json.loads(path.read_text())
    assert data["bytes"] == 1024 and data["format"] == "imprint-hub-soul/v1"
    loaded = load_soul(path)
    assert loaded is not None and np.array_equal(loaded.z, z)
    assert load_soul(tmp_path / "missing.json") is None

    with pytest.raises(ValueError, match="format"):
        Soul.from_json({**data, "format": "other"})
    bad = soul.to_json()
    bad["data_b64"] = Soul(np.full(256, np.nan, np.float32), "x", "", "t", 0.0).to_json()["data_b64"]
    with pytest.raises(ValueError, match="finite"):
        Soul.from_json(bad)


def test_runtime_fails_loudly_without_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    with pytest.raises(HubUnavailable, match="calibration"):
        HubRuntime().hub()


def test_runtime_builds_hub_and_caches_qa_null_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_calibration(tmp_path)
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", str(tmp_path))
    calls: list[str] = []

    def fake_extract(model: object, tokenizer: object, model_key: str) -> dict[int, np.ndarray]:
        calls.append(model_key)
        return _fake_qa(model_key)

    monkeypatch.setattr(soul_hub, "extract_qa_calib_taps", fake_extract)

    runtime = HubRuntime()
    hub = runtime.hub()
    assert runtime.calibration_tier().endswith("closed-form")
    assert runtime.steerable_families() == []  # no learned gates without the causal file
    z = np.random.default_rng(3).standard_normal(256)
    with pytest.raises(RuntimeError, match="attach_null_space"):
        decode_steering(hub, "gemma4", z)

    runtime.ensure_null_space(None, None, "gemma4")
    runtime.ensure_null_space(None, None, "gemma4")
    assert calls == ["gemma4"]
    assert (tmp_path / "cache" / "qa_calib_gemma4.npz").is_file()
    first, _ = decode_steering(hub, "gemma4", z)

    # A fresh runtime reads the cached taps instead of running the model again
    fresh = HubRuntime()
    fresh.ensure_null_space(None, None, "gemma4")
    assert calls == ["gemma4"]
    second, _ = decode_steering(fresh.hub(), "gemma4", z)
    assert all(np.array_equal(first[li], second[li]) for li in first)


def test_extract_soul_rejects_uncalibrated_models_and_empty_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_calibration(tmp_path)
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", str(tmp_path))
    runtime = HubRuntime()
    with pytest.raises(HubUnavailable, match="not a calibrated"):
        runtime.extract_soul(None, None, "mlx-community/Qwen3-1.7B-4bit", [{"prompt": "a", "response": "b"}])
    with pytest.raises(HubUnavailable, match="example replies"):
        runtime.extract_soul(None, None, "mlx-community/Qwen3.6-35B-A3B-4bit", [])


def test_resolve_personas_path_prefers_platonic_dir_and_raises_hub_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p_file = tmp_path / "personas.json"
    p_file.write_text('{"train_personas": []}')
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", str(tmp_path))
    monkeypatch.setattr(soul_hub, "PERSONAS_PATH", tmp_path / "missing_repo_personas.json")
    assert soul_hub._resolve_personas_path() == p_file

    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    with pytest.raises(HubUnavailable, match="personas.json"):
        soul_hub._resolve_personas_path()


def test_cold_start_models_persists_and_reloads_user_jepa_without_retrain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import imprint.gcpa_ledger as gcpa_ledger
    import imprint.user_jepa as user_jepa

    _write_calibration(tmp_path)
    personas = [
        {
            "id": f"P{i + 1:02d}",
            "name": f"Persona {i}",
            "examples": [
                {"prompt": f"q{j}", "response": f"Persona {i} distinctive style reply {j}."}
                for j in range(4)
            ],
        }
        for i in range(6)
    ]
    (tmp_path / "personas.json").write_text(json.dumps({"train_personas": personas}))
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", str(tmp_path))
    monkeypatch.setenv("IMPRINT_USER_JEPA_BANK", "0")

    class _FakeSigLIP:
        snapshot_dir = tmp_path / "fake-siglip"

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            out = np.zeros((len(texts), 16), dtype=np.float32)
            for idx, txt in enumerate(texts):
                for ch in txt.encode("utf-8"):
                    out[idx, ch % 16] += 1.0
            norms = np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8
            return out / norms

    monkeypatch.setattr(gcpa_ledger, "SigLIP2Encoder", _FakeSigLIP)

    train_calls = 0
    orig_train = user_jepa.GoodViewUserJEPA.train

    def counted_train(self: object, *args: object, **kwargs: object) -> dict[str, float]:
        nonlocal train_calls
        train_calls += 1
        return orig_train(self, *args, **kwargs)

    monkeypatch.setattr(user_jepa.GoodViewUserJEPA, "train", counted_train)

    rt1 = HubRuntime()
    soul1, _ = rt1.predict_soul(["Persona 1 distinctive style reply"])
    assert train_calls == 1
    assert (tmp_path / "cache" / "user_jepa_state.npz").is_file()
    assert (tmp_path / "cache" / "user_jepa_state.json").is_file()

    # Fresh HubRuntime reloads cached predictor from disk without calling train() again
    rt2 = HubRuntime()
    soul2, _ = rt2.predict_soul(["Persona 1 distinctive style reply"])
    assert train_calls == 1
    np.testing.assert_array_equal(soul1.z, soul2.z)
