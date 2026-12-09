"""SQLite user_version 0 -> 1 migration and content-addressed SoulRegistry behaviour."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from imprint.contracts import (
    PAYLOAD_PORTAL_FULL,
    PAYLOAD_PORTAL_LINEAR_256,
    Artifact,
    BaseRef,
    ImprintError,
    PortalMeta,
    make_error,
)
from imprint.registry import SoulRegistry
from imprint.storage import SCHEMA_VERSION, CartridgeRecord, ImprintStore, JobStateError

BASE = BaseRef("org/base-model", "a" * 40)

LEGACY_SCHEMA = """
CREATE TABLE profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    display_name TEXT NOT NULL DEFAULT 'Personal Assistant',
    summary TEXT NOT NULL DEFAULT '',
    voice_traits_json TEXT NOT NULL DEFAULT '[]',
    active_imprint_version INTEGER NOT NULL DEFAULT 0,
    active_model_id TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL DEFAULT 0
);
INSERT INTO profile (id, display_name) VALUES (1, 'Legacy profile');
CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL DEFAULT 'project',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
INSERT INTO facts (category, title, content, created_at, updated_at)
VALUES ('person', 'Alex', 'Infra lead.', 1.0, 1.0);
CREATE TABLE fact_embeddings (
    fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
    vec BLOB NOT NULL
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    base_content TEXT,
    imprinted_content TEXT,
    retrieved_fact_ids_json TEXT NOT NULL DEFAULT '[]',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
INSERT INTO messages (role, content, created_at) VALUES ('user', 'hello', 2.0);
"""

V1_TABLES = {"cartridges", "soul_names", "compile_jobs"}


# --- fakes -------------------------------------------------------------------------------
def _portal(rank: int) -> PortalMeta:
    return PortalMeta(
        first_layer=0,
        num_layers=8,
        num_experts=1,
        latent_dim=64,
        hidden_dim=2048,
        canonical_dim=2048,
        rank=rank,
        alpha=1.0,
        router_enabled=False,
        proj_names=("down_proj",),
        slots=(),
    )


def fake_inspect(path: Path) -> Artifact:
    """Test stand-in for `imprint.cartridge.inspect_cartridge`: JSON bytes, sha256 digest."""
    data = path.read_bytes()
    try:
        meta = json.loads(data)
    except ValueError:
        raise make_error("invalid_archive", f"{path.name} is not a cartridge") from None
    kind = meta["payload_kind"]
    return Artifact(
        path=path,
        digest=hashlib.sha256(data).hexdigest(),
        base=BaseRef(meta["base_model"], meta["revision"]),
        payload_kind=kind,
        portal=_portal(meta["rank"]) if kind == PAYLOAD_PORTAL_FULL else None,
        has_card=bool(meta.get("card")),
    )


def write_soul(
    path: Path,
    *,
    salt: str = "",
    base: BaseRef = BASE,
    kind: str = PAYLOAD_PORTAL_FULL,
    rank: int = 16,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model": base.model_id,
        "revision": base.revision,
        "payload_kind": kind,
        "rank": rank,
        "salt": salt,
        "card": True,
    }
    path.write_text(json.dumps(payload))
    return path


def make_registry(tmp_path: Path) -> SoulRegistry:
    store = ImprintStore(tmp_path / "data" / "imprint.db")
    return SoulRegistry(store, tmp_path / "data", inspector=fake_inspect)


def _tables(db: Path) -> set[str]:
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r[0] for r in rows}


def _schema_sql(db: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return sorted(r[0] or "" for r in conn.execute("SELECT sql FROM sqlite_master"))


def _user_version(db: Path) -> int:
    with sqlite3.connect(db) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def _legacy_db(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.executescript(LEGACY_SCHEMA)
    return path


# --- migration ---------------------------------------------------------------------------
def test_legacy_db_upgrades_to_v1_and_reopening_is_idempotent(tmp_path: Path) -> None:
    db = _legacy_db(tmp_path / "imprint.db")
    assert _user_version(db) == 0

    store = ImprintStore(db)
    assert _user_version(db) == SCHEMA_VERSION == 1
    assert V1_TABLES <= _tables(db)
    assert {"profile", "facts", "fact_embeddings", "messages", "corrections", "consolidations"} <= (
        _tables(db)
    )
    # Legacy rows and column upgrades survive the migration.
    assert store.get_profile()["display_name"] == "Legacy profile"
    assert store.get_profile()["system_prompt"] == "You are a personal assistant."
    assert [f.title for f in store.list_facts()] == ["Alex"]
    assert [m["content"] for m in store.list_messages()] == ["hello"]
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(fact_embeddings)")}
    assert {"external_id", "modality", "alignment_id"} <= cols

    with store._session() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    schema_before = _schema_sql(db)
    again = ImprintStore(db)
    assert _user_version(db) == 1
    assert _schema_sql(db) == schema_before
    assert again.get_profile()["display_name"] == "Legacy profile"
    assert len(again.list_facts()) == 1


def test_fresh_database_starts_at_v1(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "imprint.db"
    ImprintStore(db)
    assert _user_version(db) == 1
    assert V1_TABLES <= _tables(db)


def test_future_schema_version_is_rejected_without_changes(tmp_path: Path) -> None:
    db = _legacy_db(tmp_path / "imprint.db")
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA user_version = 99")
    tables_before = _tables(db)

    with pytest.raises(ImprintError) as err:
        ImprintStore(db)
    assert err.value.code == "unsupported_format"
    assert err.value.status_code == 422
    assert _user_version(db) == 99
    assert _tables(db) == tables_before


def test_concurrent_initializers_migrate_exactly_once(tmp_path: Path) -> None:
    db = _legacy_db(tmp_path / "imprint.db")
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def init() -> None:
        try:
            barrier.wait()
            ImprintStore(db)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=init) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert _user_version(db) == 1
    assert V1_TABLES <= _tables(db)
    assert len(ImprintStore(db).list_facts()) == 1


def test_concurrent_initializer_processes_migrate_exactly_once(tmp_path: Path) -> None:
    db = _legacy_db(tmp_path / "imprint.db")
    go = tmp_path / "go"
    script = (
        "import sys, time, pathlib\n"
        "from imprint.storage import ImprintStore\n"
        "go = pathlib.Path(sys.argv[2])\n"
        "while not go.exists(): time.sleep(0.001)\n"
        "ImprintStore(pathlib.Path(sys.argv[1]))\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", script, str(db), str(go)], stderr=subprocess.PIPE)
        for _ in range(3)
    ]
    time.sleep(0.3)  # let every process finish importing before the start signal
    go.touch()
    for proc in procs:
        _, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, stderr.decode()
    assert _user_version(db) == 1
    assert V1_TABLES <= _tables(db)


def test_compile_job_rows_enforce_cas_and_success_digest(tmp_path: Path) -> None:
    store = ImprintStore(tmp_path / "imprint.db")
    job = store.create_compile_job(job_id="j1", name="wenna", base_model="m", revision="r")
    assert job.state == "queued"
    assert store.transition_compile_job("j1", expected="queued", state="running").state == "running"
    assert store.transition_compile_job("j1", expected="queued", state="running") is None
    assert store.transition_compile_job("missing", expected="queued", state="running") is None
    with pytest.raises(sqlite3.IntegrityError):
        store.transition_compile_job("j1", expected="running", state="succeeded")
    with pytest.raises(ValueError):
        store.transition_compile_job("j1", expected="running", state="exploded")
    failed = store.transition_compile_job(
        "j1", expected=("queued", "running"), state="failed", error_code="invalid_tensor"
    )
    assert failed is not None and failed.error_code == "invalid_tensor"
    assert [j.id for j in store.list_compile_jobs()] == ["j1"]
    assert store.get_compile_job("nope") is None


# --- registry ----------------------------------------------------------------------------
def test_install_get_list_and_idempotent_reinstall(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    src = write_soul(tmp_path / "in" / "wenna.soul", salt="w")
    art = reg.install(src, name="wenna")

    expected = hashlib.sha256(src.read_bytes()).hexdigest()
    assert art.digest == expected
    assert art.path == reg.objects_dir / f"{expected}.soul"
    assert art.path.read_bytes() == src.read_bytes()
    assert src.exists()  # install copies; the source is untouched
    assert reg.get("wenna") == art
    assert reg.list_souls() == [("wenna", art)]
    assert reg.install(src, name="wenna") == art  # same (name, digest): no-op
    assert list(reg.staging_dir.iterdir()) == []

    # Same bytes under a second alias share one object.
    reg.install(src, name="wenna-copy")
    assert len(list(reg.objects_dir.iterdir())) == 1
    assert reg.remove("wenna") is True
    assert art.path.exists()
    assert reg.remove("wenna-copy") is True
    assert not art.path.exists()
    assert reg.store.get_cartridge(expected) is None
    assert reg.remove("wenna") is False


def test_alias_conflict_and_replace(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    first = reg.install(write_soul(tmp_path / "a.soul", salt="a"), name="wenna")
    other = write_soul(tmp_path / "b.imprint", salt="b")

    with pytest.raises(ImprintError) as err:
        reg.install(other, name="wenna")
    assert err.value.code == "name_conflict" and err.value.status_code == 409
    assert reg.get("wenna").digest == first.digest
    # The conflicting bytes were never published.
    assert [p.name for p in reg.objects_dir.iterdir()] == [f"{first.digest}.soul"]

    second = reg.install(other, name="wenna", replace=True)
    assert reg.get("wenna").digest == second.digest
    assert not first.path.exists()  # old object lost its last alias
    assert second.path.exists()

    # gc_object=False keeps the object and its catalog row.
    assert reg.remove("wenna", gc_object=False) is True
    assert second.path.exists()
    assert reg.store.get_cartridge(second.digest) is not None


def test_rejects_bad_names_extensions_and_archives(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    good = write_soul(tmp_path / "x.soul")
    for name in ("base", "Wenna", "1abc", "a" * 49, "with space"):
        with pytest.raises(ImprintError) as err:
            reg.install(good, name=name)
        assert err.value.code == "invalid_selector"

    txt = tmp_path / "x.txt"
    txt.write_text("{}")
    with pytest.raises(ImprintError) as err:
        reg.install(txt, name="wenna")
    assert err.value.code == "invalid_archive"

    garbage = tmp_path / "garbage.soul"
    garbage.write_bytes(b"\x00not json")
    with pytest.raises(ImprintError) as err:
        reg.install(garbage, name="wenna")
    assert err.value.code == "invalid_archive"
    assert list(reg.staging_dir.iterdir()) == []
    assert not reg.objects_dir.exists() or list(reg.objects_dir.iterdir()) == []

    lying = SoulRegistry(
        reg.store,
        reg.data_dir,
        inspector=lambda p: Artifact(
            path=p, digest="0" * 64, base=BASE, payload_kind=PAYLOAD_PORTAL_FULL
        ),
    )
    with pytest.raises(ImprintError) as err:
        lying.install(good, name="wenna")
    assert err.value.code == "digest_mismatch"
    assert reg.store.list_souls() == []


def test_crash_between_object_publish_and_db_commit_leaves_no_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = make_registry(tmp_path)
    src = write_soul(tmp_path / "wenna.soul", salt="crash")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    real_publish = reg._publish

    def publish_then_crash(staged: Path, d: str) -> None:
        real_publish(staged, d)
        raise RuntimeError("simulated crash after os.replace")

    monkeypatch.setattr(reg, "_publish", publish_then_crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        reg.install(src, name="wenna")

    # The object may exist as an orphan, but no row or alias was committed.
    assert reg.object_path(digest).exists()
    assert reg.store.get_cartridge(digest) is None
    assert reg.store.list_souls() == []
    with pytest.raises(ImprintError) as err:
        reg.get("wenna")
    assert err.value.code == "unknown_soul" and err.value.status_code == 404

    monkeypatch.setattr(reg, "_publish", real_publish)
    art = reg.install(src, name="wenna")
    assert art.digest == digest
    assert reg.get("wenna").path == reg.object_path(digest)
    assert list(reg.staging_dir.iterdir()) == []


def test_missing_or_tampered_object_fails_closed(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    art = reg.install(write_soul(tmp_path / "w.soul"), name="wenna")
    assert reg.get("wenna") == art

    art.path.unlink()
    for call in (
        lambda: reg.get("wenna"),
        lambda: reg.resolve("wenna", base=BASE),
        lambda: reg.list_souls(),
    ):
        with pytest.raises(ImprintError) as err:
            call()
        assert err.value.code == "invalid_archive" and err.value.status_code == 422

    # A different file at the object path is caught by re-inspection, not served from cache.
    write_soul(art.path, salt="tampered")
    with pytest.raises(ImprintError) as err:
        reg.get("wenna")
    assert err.value.code == "digest_mismatch"

    # A broken alias can still be removed.
    assert reg.remove("wenna") is True


def test_resolve_and_list_models(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    wenna = reg.install(write_soul(tmp_path / "w.soul", salt="w", rank=64), name="wenna")
    mara = reg.install(write_soul(tmp_path / "m.soul", salt="m", rank=64), name="mara")
    reg.install(write_soul(tmp_path / "w.soul", salt="w", rank=64), name="wenna-alias")
    reg.install(write_soul(tmp_path / "big.soul", salt="big", rank=8), name="tiny")
    reg.install(
        write_soul(tmp_path / "lin.soul", salt="l", kind=PAYLOAD_PORTAL_LINEAR_256),
        name="linear",
    )
    other_rev = BaseRef(BASE.model_id, "b" * 40)
    reg.install(write_soul(tmp_path / "rev.soul", salt="r", base=other_rev), name="oldrev")
    reg.install(
        write_soul(tmp_path / "o.soul", salt="o", base=BaseRef("org/other", "c" * 40)),
        name="othermodel",
    )

    assert reg.resolve("base", base=BASE) == ()
    assert reg.resolve("imprint:base", base=BASE) == ()
    terms = reg.resolve("wenna@0.5+mara:-1", base=BASE)
    assert [(t.artifact.digest, t.weight) for t in terms] == [
        (wenna.digest, 0.5),
        (mara.digest, -1.0),
    ]

    cases = {
        "nobody": "unknown_soul",
        "wenna+wenna-alias:1": "invalid_selector",
        "linear": "decoder_unavailable",
        "oldrev": "incompatible_base",
        "othermodel": "incompatible_base",
        "wenna+mara:1+tiny:1": "limit_exceeded",
        "Bad Name": "invalid_selector",
    }
    for selector, code in cases.items():
        with pytest.raises(ImprintError) as err:
            reg.resolve(selector, base=BASE)
        assert err.value.code == code, selector

    # Empty base revision accepts any revision of the same model.
    assert len(reg.resolve("oldrev", base=BaseRef(BASE.model_id, ""))) == 1

    assert reg.list_models(base=BASE) == ("base", "linear", "mara", "tiny", "wenna", "wenna-alias")
    assert reg.list_models(base=BaseRef("org/other", "c" * 40)) == ("base", "othermodel")
    assert "oldrev" in reg.list_models(base=BaseRef(BASE.model_id, ""))


def test_bind_with_job_requires_running_job(tmp_path: Path) -> None:
    reg = make_registry(tmp_path)
    reg.store.create_compile_job(job_id="j1", name="wenna", base_model="m", revision="r")
    src = write_soul(tmp_path / "w.soul")
    with pytest.raises(JobStateError):
        reg.install(src, name="wenna", job_id="j1")  # still queued
    assert reg.store.list_souls() == []
    assert not reg.objects_dir.exists() or list(reg.objects_dir.iterdir()) == []

    reg.store.transition_compile_job("j1", expected="queued", state="running")
    art = reg.install(src, name="wenna", job_id="j1")
    job = reg.store.get_compile_job("j1")
    assert job is not None and job.state == "succeeded" and job.result_digest == art.digest

    # Job history keeps the catalog row alive after the alias and object are gone.
    reg.remove("wenna")
    assert not art.path.exists()
    assert reg.store.get_cartridge(art.digest) == CartridgeRecord(
        digest=art.digest,
        base_model=BASE.model_id,
        revision=BASE.revision,
        payload_kind=PAYLOAD_PORTAL_FULL,
        has_card=True,
        created_at=reg.store.get_cartridge(art.digest).created_at,  # type: ignore[union-attr]
    )


def test_restart_recovery_marks_stale_jobs_interrupted_only_in_service(tmp_path: Path) -> None:
    from imprint.service import ModelService

    reg = make_registry(tmp_path)
    store = reg.store
    store.create_compile_job(job_id="queued", name="a", base_model="m", revision="r")
    store.create_compile_job(job_id="running", name="b", base_model="m", revision="r")
    store.transition_compile_job("running", expected="queued", state="running")
    store.create_compile_job(job_id="failed", name="c", base_model="m", revision="r")
    store.transition_compile_job(
        "failed", expected="queued", state="failed", error_code="invalid_tensor"
    )

    # Simulated restart: reopening the store and registry (read-only inspection) changes nothing.
    reopened = SoulRegistry(ImprintStore(store.db_path), reg.data_dir, inspector=fake_inspect)
    reopened.list_souls()
    states = {j.id: j.state for j in reopened.store.list_compile_jobs()}
    assert states == {"queued": "queued", "running": "running", "failed": "failed"}

    # A lock-free (mock) service cannot prove it is the only owner, so it leaves jobs alone.
    mock = ModelService(object(), reopened)  # type: ignore[arg-type]
    mock.start()
    mock.close()
    assert {j.id: j.state for j in reopened.store.list_compile_jobs()} == states

    svc = ModelService(object(), reopened, use_metal_lock=True)  # type: ignore[arg-type]
    svc.start()
    try:
        jobs = {j.id: j for j in svc.list_jobs()}
        assert jobs["queued"].state == "interrupted"
        assert jobs["running"].state == "interrupted"
        assert jobs["queued"].error_code == "interrupted"
        assert jobs["failed"].state == "failed"
        assert jobs["failed"].error_code == "invalid_tensor"
    finally:
        svc.close()
