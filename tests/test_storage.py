"""Unit tests for ImprintStore (Fact Ledger, BM25 retrieval, corrections, consolidations)."""

from __future__ import annotations

from pathlib import Path

from imprint.storage import ConsolidationRun, ImprintStore


def test_fact_ledger_crud_and_bm25_retrieval(tmp_path: Path) -> None:
    store = ImprintStore(tmp_path / "imprint.db")
    f1 = store.add_fact(
        category="date",
        title="Design partner demo",
        content="Tuesday at 10:00 CET with three engineering founders.",
    )
    f2 = store.add_fact(
        category="person",
        title="Alex infra lead",
        content="Requires Terraform plan attached before any staging rollout.",
    )
    assert len(store.list_facts()) == 2

    hits = store.retrieve_facts("When is the Tuesday demo with founders?", top_k=2)
    assert hits and hits[0].id == f1.id

    hits2 = store.retrieve_facts("Terraform plan for Alex staging deploy", top_k=1)
    assert len(hits2) == 1 and hits2[0].id == f2.id

    assert store.delete_fact(f1.id) is True
    assert store.delete_fact(f1.id) is False
    assert [f.id for f in store.list_facts()] == [f2.id]


def test_corrections_and_consolidation_lifecycle(tmp_path: Path) -> None:
    store = ImprintStore(tmp_path / "imprint.db")
    c = store.add_correction(
        prompt="Should we ship now?",
        base_response="Certainly! There are many factors to consider.",
        preferred_response="Ship today.\n- Next step: send links.",
        note="Conclusion first",
    )
    assert len(store.list_corrections(only_pending=True)) == 1

    run = store.record_consolidation(
        ConsolidationRun(
            id=0,
            model_id="mlx-community/Qwen3.6-35B-A3B-4bit",
            steps=16,
            nll_before=3.5,
            nll_after=1.9,
            kl_drift=0.22,
            eval_gate_passed=True,
            promoted=True,
            num_examples=1,
            wall_seconds=4.1,
            artifact_path="data/imprint.npz",
            created_at=1000.0,
        )
    )
    assert run.id > 0
    store.mark_corrections_consumed([c.id])
    assert len(store.list_corrections(only_pending=True)) == 0
    assert len(store.list_consolidations()) == 1
