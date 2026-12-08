"""Unit tests for UniversalLedgerIndex (multimodal GCPA alignment + SQLite persistence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imprint.gcpa_ledger import UniversalLedgerIndex
from imprint.storage import ImprintStore


def _make_paired_anchors(n: int = 12, da: int = 16, db: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, 8)).astype(np.float32)
    wa = rng.standard_normal((8, da)).astype(np.float32)
    wb = rng.standard_normal((8, db)).astype(np.float32)
    a = latent @ wa
    b = latent @ wb
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    return a, b


def test_ledger_append_persistence_relative_path_and_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPRINT_GCPA_ANCHORS", "")
    a, b = _make_paired_anchors(n=16, da=16, db=20, seed=1)
    idx = UniversalLedgerIndex(hub_dim=8)
    idx.fit_public_anchors(a, b)

    db_file = tmp_path / "ledger.db"
    store = ImprintStore(db_file)

    # Index two separate batches; both must remain searchable
    b1 = idx.index_facts(
        store,
        [{"id": "F1", "category": "project", "title": "Alpha cache", "content": "Redis latency cut."}],
        {"F1": a[0]},
    )
    b2 = idx.index_facts(
        store,
        [
            {"id": "F2", "category": "date", "title": "Beta trip", "content": "Train to Lyon."},
            {"id": "V1", "category": "visual", "modality": "image", "title": "Secret caption", "content": "Must not leak to BM25"},
        ],
        {"F2": a[1], "V1": a[2]},
    )
    assert set(b1) == {"F1"} and set(b2) == {"F2", "V1"}

    # Visual facts omit caption text in SQLite so BM25 cannot cheat
    visual_row = next(f for f in store.list_facts() if f.id == b2["V1"])
    assert visual_row.content == ""
    assert "Secret caption" not in visual_row.title

    # Both batches appear in search
    preds = idx.search(store, "Alpha cache", b[0], top_k=3)
    assert "F1" in preds and len(preds) == 3

    # Fresh UniversalLedgerIndex instance + relative DB path still finds all live SQLite facts
    monkeypatch.chdir(tmp_path)
    idx2 = UniversalLedgerIndex(hub_dim=8)
    idx2.fit_public_anchors(a, b)
    rel_store = ImprintStore(Path("ledger.db"))
    preds2 = idx2.search(rel_store, "Beta trip", b[1], top_k=3)
    assert preds2[0] == "F2"

    # Deleting a fact cascades in SQLite -> zero deletion leaks even in fresh index
    assert idx2.delete_fact(rel_store, b1["F1"]) is True
    preds_after = idx2.search(rel_store, "Alpha cache", b[0], top_k=5)
    assert "F1" not in preds_after
    assert len(rel_store.list_fact_embeddings()) == 2


def test_ledger_error_guards_and_min_anchors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing explicit override raises FileNotFoundError
    monkeypatch.setenv("IMPRINT_GCPA_ANCHORS", str(tmp_path / "does_not_exist.npz"))
    a, b = _make_paired_anchors(n=4, da=8, db=10, seed=2)
    idx = UniversalLedgerIndex(hub_dim=4)
    with pytest.raises(FileNotFoundError):
        idx.fit_public_anchors(a, b)

    # Empty override disables external bank; works with exactly 2 distinct anchors
    monkeypatch.setenv("IMPRINT_GCPA_ANCHORS", "")
    idx.fit_public_anchors(a[:2], b[:2])

    # Degenerate identical anchors raise ValueError
    with pytest.raises(ValueError):
        idx.fit_public_anchors(np.repeat(a[:1], 5, axis=0), np.repeat(b[:1], 5, axis=0))

    # Non-finite query raises ValueError
    store = ImprintStore(tmp_path / "q.db")
    idx.index_facts(
        store,
        [{"id": "F1", "category": "note", "title": "One", "content": "Hello."}],
        {"F1": a[0]},
    )
    bad_q = b[0].copy()
    bad_q[0] = np.nan
    with pytest.raises(ValueError):
        idx.search(store, "Hello", bad_q, top_k=1)


def test_alignment_fingerprint_skips_stale_rows_and_hf_home_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from imprint.gcpa_ledger import _find_siglip2_snapshot

    monkeypatch.setenv("IMPRINT_GCPA_ANCHORS", "")
    a1, b1 = _make_paired_anchors(n=12, da=16, db=20, seed=10)
    a2, b2 = _make_paired_anchors(n=12, da=16, db=20, seed=99)

    store = ImprintStore(tmp_path / "fp.db")
    idx1 = UniversalLedgerIndex(hub_dim=8)
    idx1.fit_public_anchors(a1, b1)
    idx1.index_facts(
        store,
        [{"id": "OLD", "category": "note", "title": "Old space", "content": "Indexed under align 1."}],
        {"OLD": a1[0]},
    )

    idx2 = UniversalLedgerIndex(hub_dim=8)
    idx2.fit_public_anchors(a2, b2)
    idx2.index_facts(
        store,
        [{"id": "NEW", "category": "note", "title": "New space", "content": "Indexed under align 2."}],
        {"NEW": a2[0]},
    )
    preds = idx2.search(store, "space", b2[0], top_k=5)
    assert preds == ["NEW"]

    # _find_siglip2_snapshot respects HF_HOME and only requires text_model_int8.onnx + tokenizer.json
    snap = (
        tmp_path
        / "hf_home"
        / "hub"
        / "models--onnx-community--siglip2-so400m-patch16-256-ONNX"
        / "snapshots"
        / "rev1"
    )
    (snap / "onnx").mkdir(parents=True)
    (snap / "onnx" / "text_model_int8.onnx").write_bytes(b"fake")
    (snap / "tokenizer.json").write_text("{}")
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    assert _find_siglip2_snapshot() == snap
