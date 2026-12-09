"""Unit tests for ImprintStore (Fact Ledger, BM25 retrieval, corrections, consolidations)."""

from __future__ import annotations

from pathlib import Path

from imprint.storage import SCHEMA_VERSION, CartridgeRecord, ConsolidationRun, ImprintStore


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


def test_fact_embeddings_cascade_pragma_and_schema_upgrade(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    # Simulate a legacy database before fact_embeddings existed
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL DEFAULT 'project',
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        INSERT INTO facts (category, title, content, created_at, updated_at)
        VALUES ('note', 'Legacy Fact', 'Stored before upgrade.', 1.0, 1.0);
        """
    )
    conn.commit()
    conn.close()

    store = ImprintStore(db_path)
    with store._session() as c:
        assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert c.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    f_emb = store.add_fact(
        category="project",
        title="Café Zoé",
        content="Weekly running workout in Lyon.",
        embedding=b"\x00\x00\x80\x3f" * 4,
        external_id="F1",
        modality="text",
    )
    assert len(store.list_fact_embeddings()) == 1
    recs = store.list_fact_embedding_records()
    assert recs[0][0] == f_emb.id and recs[0][1] == "F1" and recs[0][2] == "text"

    # Unicode accent folding + 5-char prefix stem + edge top_k
    assert store.retrieve_facts("cafe Zoe", top_k=1)[0].id == f_emb.id
    assert store.retrieve_facts("runs weekly", top_k=1)[0].id == f_emb.id
    assert store.retrieve_facts("cafe Zoe", top_k=0) == []
    assert len(store.retrieve_facts("cafe Zoe", top_k=None)) >= 1
    assert store.retrieve_facts("日本語テスト", top_k=2) == []

    # Deleting fact cascades to fact_embeddings cleanly (zero orphans)
    assert store.delete_fact(f_emb.id) is True
    assert store.list_fact_embeddings() == []
    assert store.list_fact_embedding_records() == []


def test_profile_system_prompt_and_imprint_kind_migrate_onto_old_database(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    db_path = tmp_path / "imprint.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                display_name TEXT NOT NULL DEFAULT 'Personal Assistant',
                summary TEXT NOT NULL DEFAULT '',
                voice_traits_json TEXT NOT NULL DEFAULT '[]',
                active_imprint_version INTEGER NOT NULL DEFAULT 0,
                active_model_id TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL DEFAULT 0
            );
            INSERT INTO profile (id, display_name) VALUES (1, 'Old profile');
            """
        )

    store = ImprintStore(db_path)
    profile = store.get_profile()
    assert profile["display_name"] == "Old profile"
    assert profile["system_prompt"] == "You are a personal assistant."
    assert profile["imprint_kind"] == "trained"

    updated = store.update_profile(system_prompt="You are Mara, a retired cargo pilot.")
    assert updated["system_prompt"] == "You are Mara, a retired cargo pilot."
    assert updated["display_name"] == "Old profile"
    assert store.update_profile(imprint_kind="hub")["imprint_kind"] == "hub"
    with pytest.raises(sqlite3.IntegrityError):
        store.update_profile(imprint_kind="other")


def test_store_closes_every_sqlite_connection(tmp_path: Path, monkeypatch: object) -> None:
    import sqlite3

    store = ImprintStore(tmp_path / "imprint.db")
    opened: list[sqlite3.Connection] = []
    real_connect = store._connect

    def _tracking_connect() -> sqlite3.Connection:
        conn = real_connect()
        opened.append(conn)
        return conn

    monkeypatch.setattr(store, "_connect", _tracking_connect)  # type: ignore[attr-defined]
    store.get_profile()
    store.update_profile(display_name="Atomic")
    f = store.add_fact(category="project", title="T", content="C")
    store.list_facts()
    store.add_message(role="user", content="hi")
    store.list_messages()
    store.clear_messages()
    c = store.add_correction(prompt="p", base_response="b", preferred_response="pref")
    store.list_corrections()
    store.mark_corrections_consumed([c.id])
    store.delete_correction(c.id)
    store.list_consolidations()
    store.delete_fact(f.id)
    record = CartridgeRecord(
        digest="d" * 64,
        base_model="m",
        revision="r",
        payload_kind="portal_full",
        has_card=False,
        created_at=1,
    )
    store.bind_soul("wenna", record)
    store.get_soul("wenna")
    store.get_souls(["wenna"])
    store.list_souls()
    store.get_cartridge(record.digest)
    store.list_cartridges()
    store.create_compile_job(job_id="j", name="wenna", base_model="m", revision="r")
    store.transition_compile_job("j", expected="queued", state="running")
    store.get_compile_job("j")
    store.list_compile_jobs()
    store.mark_interrupted_on_startup()
    store.delete_soul("wenna", on_orphan=lambda digest: None)

    assert len(opened) >= 24
    for conn in opened:
        try:
            conn.execute("SELECT 1")
            raise AssertionError("SQLite connection was leaked open")
        except sqlite3.ProgrammingError as exc:
            assert "closed database" in str(exc)
