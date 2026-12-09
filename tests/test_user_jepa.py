"""CPU unit tests for GoodViewUserJEPA (determinism, guards, fallback tiers, latency cap)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from imprint.user_jepa import GoodViewUserJEPA, _extract_hashed_subwords


def _fake_embed(texts: list[str]) -> np.ndarray:
    out = []
    for t in texts:
        v = np.zeros((32,), dtype=np.float32)
        for i, ch in enumerate(t.encode("utf-8")[:128]):
            v[(ch + i) % 32] += 1.0
        v /= np.linalg.norm(v) + 1e-8
        out.append(v)
    return np.stack(out, axis=0)


def _fake_personas(n: int, prefix: str = "P") -> list[dict]:
    out = []
    for i in range(1, n + 1):
        out.append(
            {
                "id": f"{prefix}{i:02d}",
                "examples": [
                    {"prompt": f"Q{k}?", "response": f"{prefix}{i:02d} style note #{k}: concise reply {i * 7 + k}."}
                    for k in range(6)
                ],
            }
        )
    return out


def test_user_jepa_determinism_edge_counts_and_latency_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    # Determinism across calls
    h1 = _extract_hashed_subwords(["Thesis: ship fast.\nEvidence: lower latency."])
    h2 = _extract_hashed_subwords(["Thesis: ship fast.\nEvidence: lower latency."])
    assert np.array_equal(h1, h2)

    # Edge cases: 1, 2, 3 personas + empty/blank messages + 200K-char adversarial message cap
    rng = np.random.default_rng(0)
    for n in (1, 2, 3):
        personas = _fake_personas(n)
        targets = {p["id"]: rng.standard_normal(256).astype(np.float32) for p in personas}
        jepa = GoodViewUserJEPA(latent_dim=256)
        info = jepa.train(personas, targets, _fake_embed)
        assert info["n_personas"] == float(n)
        assert info["extra_loaded"] == 0.0

        z_empty, _ = jepa.predict_soul(["", "   "], _fake_embed)
        assert z_empty.shape == (256,) and float(np.linalg.norm(z_empty)) == 0.0

        huge_msg = ("Thesis: keep diffs small. Evidence: faster review. " * 4500)  # >200K chars
        z_huge, lat_ms = jepa.predict_soul([huge_msg], _fake_embed)
        assert z_huge.shape == (256,) and np.isfinite(z_huge).all()
        assert lat_ms < 45.0


def test_user_jepa_missing_nan_unseen_and_zero_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    personas = _fake_personas(3)
    rng = np.random.default_rng(1)
    targets = {p["id"]: rng.standard_normal(256).astype(np.float32) for p in personas}

    # Missing target raises ValueError
    jepa = GoodViewUserJEPA(latent_dim=256)
    with pytest.raises(ValueError, match="Missing hub target"):
        jepa.train(personas, {"P01": targets["P01"]}, _fake_embed)

    # NaN target raises ValueError
    bad_targets = dict(targets)
    bad_targets["P02"] = bad_targets["P02"].copy()
    bad_targets["P02"][0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        jepa.train(personas, bad_targets, _fake_embed)

    # Unseen persona ID raises ValueError (anti-leakage guard)
    leak_personas = _fake_personas(2, prefix="U")
    leak_targets = {p["id"]: rng.standard_normal(256).astype(np.float32) for p in leak_personas}
    with pytest.raises(ValueError, match="Anti-leakage"):
        jepa.train(leak_personas, leak_targets, _fake_embed)

    # Zero targets degrade cleanly without calling embed_fn during predict_soul
    zero_targets = {p["id"]: np.zeros(256, dtype=np.float32) for p in personas}
    info = jepa.train(personas, zero_targets, _fake_embed)
    assert info["zero_targets"] == 1.0

    def _boom(_texts: list[str]) -> np.ndarray:
        raise AssertionError("embed_fn should not be called on zero-target fast path")

    z0, _ = jepa.predict_soul(["Hello world"], _boom)
    assert float(np.linalg.norm(z0)) == 0.0


def test_user_jepa_bank_tier_autoload_and_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _fake_personas(4, prefix="P")
    extra = _fake_personas(6, prefix="S")
    rng = np.random.default_rng(2)
    all_targets = {p["id"]: rng.standard_normal(256).astype(np.float32) for p in base + extra}

    (tmp_path / "synthetic_personas").mkdir()
    (tmp_path / "cache").mkdir()
    (tmp_path / "synthetic_personas" / "synth_80.json").write_text(
        json.dumps({"personas": extra})
    )
    np.savez(
        tmp_path / "cache" / "train88_hub_targets.npz",
        persona_ids=np.array([p["id"] for p in base + extra]),
        hub_targets=np.stack([all_targets[p["id"]] for p in base + extra], axis=0),
    )

    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", str(tmp_path))
    monkeypatch.delenv("IMPRINT_JEPA_EXTRA_DIR", raising=False)
    jepa = GoodViewUserJEPA(latent_dim=256)
    info = jepa.train(base, {p["id"]: all_targets[p["id"]] for p in base}, _fake_embed)
    assert info["extra_loaded"] == 1.0
    assert info["n_personas"] == 10.0

    # Empty env var cleanly disables the external bank
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    jepa2 = GoodViewUserJEPA(latent_dim=256)
    info2 = jepa2.train(base, {p["id"]: all_targets[p["id"]] for p in base}, _fake_embed)
    assert info2["extra_loaded"] == 0.0
    assert info2["n_personas"] == 4.0


def test_user_jepa_save_and_load_state_roundtrip_and_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPRINT_PLATONIC_DIR", "")
    personas = _fake_personas(4)
    rng = np.random.default_rng(5)
    targets = {p["id"]: rng.standard_normal(256).astype(np.float32) for p in personas}
    jepa = GoodViewUserJEPA(latent_dim=256)
    jepa.train(personas, targets, _fake_embed)

    cache_path = tmp_path / "jepa_cache"
    jepa.save_state(cache_path, fingerprint="fp-v1")
    loaded = GoodViewUserJEPA.load_state(cache_path, fingerprint="fp-v1")
    assert loaded is not None

    msgs = ["Thesis: ship fast.\nEvidence: lower latency."]
    z_orig, _ = jepa.predict_soul(msgs, _fake_embed)
    z_loaded, _ = loaded.predict_soul(msgs, _fake_embed)
    np.testing.assert_array_equal(z_orig, z_loaded)

    # Fingerprint mismatch invalidates cached state
    assert GoodViewUserJEPA.load_state(cache_path, fingerprint="fp-v2") is None
