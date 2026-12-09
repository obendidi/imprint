"""SQLite persistence for Imprint's Fact Ledger, corrections, and weight consolidation log."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from imprint.contracts import Job, make_error

TOKEN_RE = re.compile(r"\w{2,}")

SCHEMA_VERSION = 1
BUSY_TIMEOUT_MS = 5000
JOB_STATES: tuple[str, ...] = (
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
)
ACTIVE_JOB_STATES: tuple[str, ...] = ("queued", "running")

# Pre-versioning tables (user_version 0). Statements run one by one inside the migration
# transaction; `executescript()` would commit it implicitly.
_LEGACY_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS profile (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        display_name TEXT NOT NULL DEFAULT 'Personal Assistant',
        summary TEXT NOT NULL DEFAULT '',
        voice_traits_json TEXT NOT NULL DEFAULT '[]',
        active_imprint_version INTEGER NOT NULL DEFAULT 0,
        active_model_id TEXT NOT NULL DEFAULT '',
        updated_at REAL NOT NULL DEFAULT 0,
        system_prompt TEXT NOT NULL DEFAULT 'You are a personal assistant.',
        imprint_kind TEXT NOT NULL DEFAULT 'trained'
            CHECK (imprint_kind IN ('trained', 'hub'))
    )
    """,
    """
    INSERT OR IGNORE INTO profile (id, display_name, summary, voice_traits_json, updated_at)
    VALUES (1, 'My Imprint', '', '[]', 0)
    """,
    """
    CREATE TABLE IF NOT EXISTS facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        category TEXT NOT NULL DEFAULT 'project',
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fact_embeddings (
        fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
        vec BLOB NOT NULL,
        external_id TEXT NOT NULL DEFAULT '',
        modality TEXT NOT NULL DEFAULT 'text',
        alignment_id TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        base_content TEXT,
        imprinted_content TEXT,
        retrieved_fact_ids_json TEXT NOT NULL DEFAULT '[]',
        metrics_json TEXT NOT NULL DEFAULT '{}',
        created_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prompt TEXT NOT NULL,
        base_response TEXT NOT NULL,
        preferred_response TEXT NOT NULL,
        note TEXT NOT NULL DEFAULT '',
        consumed INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS consolidations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_id TEXT NOT NULL,
        steps INTEGER NOT NULL,
        nll_before REAL NOT NULL,
        nll_after REAL NOT NULL,
        kl_drift REAL NOT NULL,
        eval_gate_passed INTEGER NOT NULL,
        promoted INTEGER NOT NULL,
        num_examples INTEGER NOT NULL,
        wall_seconds REAL NOT NULL,
        artifact_path TEXT NOT NULL,
        created_at REAL NOT NULL
    )
    """,
)

# user_version 0 -> 1: soul registry and compile job tables (additive only).
_V1_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS cartridges (
        digest TEXT PRIMARY KEY NOT NULL CHECK(length(digest)=64),
        base_model TEXT NOT NULL,
        revision TEXT NOT NULL,
        payload_kind TEXT NOT NULL,
        has_card INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS soul_names (
        name TEXT PRIMARY KEY NOT NULL COLLATE BINARY,
        digest TEXT NOT NULL REFERENCES cartridges(digest)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS compile_jobs (
        id TEXT PRIMARY KEY NOT NULL,
        name TEXT NOT NULL,
        base_model TEXT NOT NULL,
        revision TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed','cancelled','interrupted')),
        result_digest TEXT REFERENCES cartridges(digest),
        error_code TEXT,
        error_detail TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        CHECK ((state='succeeded') = (result_digest IS NOT NULL))
    )
    """,
)


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch a rollback-journal database to WAL (persistent; done once per database file).

    SQLite can return SQLITE_BUSY for this switch without calling the busy handler when other
    connections hold locks, so wait here for up to the same busy timeout.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            busy = (getattr(exc, "sqlite_errorcode", 0) & 0xFF) == sqlite3.SQLITE_BUSY
            if not busy or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(char for char in decomposed if not unicodedata.combining(char))
    words = TOKEN_RE.findall(folded)
    out = list(words)
    for word in words:
        if len(word) >= 6 and word.isalpha():
            out.append("~" + word[:5])
    return out


@dataclass
class FactItem:
    id: int
    category: str  # "person" | "project" | "date" | "preference" | "constraint"
    title: str
    content: str
    created_at: float
    updated_at: float


@dataclass
class CorrectionItem:
    id: int
    prompt: str
    base_response: str
    preferred_response: str
    note: str
    consumed: bool
    created_at: float


@dataclass
class ConsolidationRun:
    id: int
    model_id: str
    steps: int
    nll_before: float
    nll_after: float
    kl_drift: float
    eval_gate_passed: bool
    promoted: bool
    num_examples: int
    wall_seconds: float
    artifact_path: str
    created_at: float


@dataclass(frozen=True)
class CartridgeRecord:
    """Catalog row for one installed content-addressed cartridge object."""

    digest: str
    base_model: str
    revision: str
    payload_kind: str
    has_card: bool
    created_at: int


class JobStateError(RuntimeError):
    """A compile job was not in the state a transactional step required."""

    def __init__(self, job_id: str, state: str | None) -> None:
        super().__init__(f"Compile job {job_id!r} is {state or 'missing'}, expected running.")
        self.job_id = job_id
        self.state = state


class ImprintStore:
    """Thread-safe SQLite store separating exact facts (Ledger) from weight training signals."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path), timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            _enable_wal(conn)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextlib.contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextlib.contextmanager
    def _write_txn(self) -> Iterator[sqlite3.Connection]:
        """Explicit `BEGIN IMMEDIATE` transaction: takes the write lock before the first read."""
        conn = self._connect()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def _schema_version(self, conn: sqlite3.Connection) -> int:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise make_error(
                "unsupported_format",
                f"Database {self.db_path} has schema version {version}; this Imprint build "
                f"supports up to {SCHEMA_VERSION}. Upgrade Imprint to open it.",
            )
        return version

    def _init_schema(self) -> None:
        with self._session() as conn:
            if self._schema_version(conn) == SCHEMA_VERSION:
                return
        with self._write_txn() as conn:
            # Another process may have migrated while this one waited for the write lock.
            if self._schema_version(conn) == SCHEMA_VERSION:
                return
            for statement in _LEGACY_SCHEMA:
                conn.execute(statement)
            self._upgrade_legacy_columns(conn)
            for statement in _V1_SCHEMA:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _upgrade_legacy_columns(conn: sqlite3.Connection) -> None:
        cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(fact_embeddings)").fetchall()
        }
        if "external_id" not in cols:
            conn.execute(
                "ALTER TABLE fact_embeddings ADD COLUMN external_id TEXT NOT NULL DEFAULT ''"
            )
        if "modality" not in cols:
            conn.execute(
                "ALTER TABLE fact_embeddings ADD COLUMN modality TEXT NOT NULL DEFAULT 'text'"
            )
        if "alignment_id" not in cols:
            conn.execute(
                "ALTER TABLE fact_embeddings ADD COLUMN alignment_id TEXT NOT NULL DEFAULT ''"
            )
        profile_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(profile)").fetchall()
        }
        if "system_prompt" not in profile_cols:
            conn.execute(
                "ALTER TABLE profile ADD COLUMN system_prompt TEXT NOT NULL "
                "DEFAULT 'You are a personal assistant.'"
            )
        if "imprint_kind" not in profile_cols:
            conn.execute(
                "ALTER TABLE profile ADD COLUMN imprint_kind TEXT NOT NULL DEFAULT 'trained' "
                "CHECK (imprint_kind IN ('trained', 'hub'))"
            )

    # --- Profile ---
    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "display_name": row["display_name"],
            "summary": row["summary"],
            "voice_traits": json.loads(row["voice_traits_json"]),
            "active_imprint_version": row["active_imprint_version"],
            "active_model_id": row["active_model_id"],
            "updated_at": row["updated_at"],
            "system_prompt": row["system_prompt"],
            "imprint_kind": row["imprint_kind"],
        }

    def get_profile(self) -> dict[str, Any]:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM profile WHERE id = 1").fetchone()
        return self._row_to_profile(row)

    def update_profile(
        self,
        *,
        display_name: str | None = None,
        summary: str | None = None,
        voice_traits: list[str] | None = None,
        active_imprint_version: int | None = None,
        active_model_id: str | None = None,
        system_prompt: str | None = None,
        imprint_kind: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._session() as conn:
            row = conn.execute("SELECT * FROM profile WHERE id = 1").fetchone()
            current = self._row_to_profile(row)
            conn.execute(
                """
                UPDATE profile
                SET display_name = ?, summary = ?, voice_traits_json = ?,
                    active_imprint_version = ?, active_model_id = ?, updated_at = ?,
                    system_prompt = ?, imprint_kind = ?
                WHERE id = 1
                """,
                (
                    display_name if display_name is not None else current["display_name"],
                    summary if summary is not None else current["summary"],
                    json.dumps(
                        voice_traits if voice_traits is not None else current["voice_traits"]
                    ),
                    (
                        active_imprint_version
                        if active_imprint_version is not None
                        else current["active_imprint_version"]
                    ),
                    (
                        active_model_id
                        if active_model_id is not None
                        else current["active_model_id"]
                    ),
                    now,
                    system_prompt if system_prompt is not None else current["system_prompt"],
                    imprint_kind if imprint_kind is not None else current["imprint_kind"],
                ),
            )
            updated = conn.execute("SELECT * FROM profile WHERE id = 1").fetchone()
        return self._row_to_profile(updated)

    # --- Fact Ledger ---
    def list_facts(self) -> list[FactItem]:
        with self._session() as conn:
            rows = conn.execute("SELECT * FROM facts ORDER BY updated_at DESC, id DESC").fetchall()
        return [FactItem(**dict(r)) for r in rows]

    def add_fact(
        self,
        *,
        category: str,
        title: str,
        content: str,
        embedding: bytes | None = None,
        external_id: str = "",
        modality: str = "text",
        alignment_id: str = "",
    ) -> FactItem:
        now = time.time()
        with self._session() as conn:
            cur = conn.execute(
                "INSERT INTO facts (category, title, content, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (category.strip() or "project", title.strip(), content.strip(), now, now),
            )
            fact_id = int(cur.lastrowid)
            if embedding is not None:
                conn.execute(
                    "INSERT INTO fact_embeddings (fact_id, vec, external_id, modality, alignment_id) VALUES (?, ?, ?, ?, ?)",
                    (
                        fact_id,
                        embedding,
                        external_id or str(fact_id),
                        modality or "text",
                        alignment_id,
                    ),
                )
        return FactItem(
            id=fact_id,
            category=category.strip() or "project",
            title=title.strip(),
            content=content.strip(),
            created_at=now,
            updated_at=now,
        )

    def list_fact_embeddings(self) -> list[tuple[int, bytes]]:
        with self._session() as conn:
            rows = conn.execute("SELECT fact_id, vec FROM fact_embeddings ORDER BY fact_id").fetchall()
            return [(row["fact_id"], row["vec"]) for row in rows]

    def list_fact_embedding_records(self) -> list[tuple[int, str, str, bytes]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT fact_id, external_id, modality, vec FROM fact_embeddings ORDER BY fact_id"
            ).fetchall()
            return [
                (
                    row["fact_id"],
                    row["external_id"] or str(row["fact_id"]),
                    row["modality"] or "text",
                    row["vec"],
                )
                for row in rows
            ]

    def list_fact_embedding_records_with_alignment(
        self,
    ) -> list[tuple[int, str, str, bytes, str]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT fact_id, external_id, modality, vec, alignment_id FROM fact_embeddings ORDER BY fact_id"
            ).fetchall()
            return [
                (
                    row["fact_id"],
                    row["external_id"] or str(row["fact_id"]),
                    row["modality"] or "text",
                    row["vec"],
                    row["alignment_id"] or "",
                )
                for row in rows
            ]

    def delete_fact(self, fact_id: int) -> bool:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        return cur.rowcount > 0

    def retrieve_facts(self, query: str, top_k: int | None = 3) -> list[FactItem]:
        """Lightweight BM25 retrieval over the Fact Ledger so exact facts stay outside weights."""
        return [fact for _, fact in self.score_facts(query)[:top_k]]

    def score_facts(self, query: str) -> list[tuple[float, FactItem]]:
        """Return positive BM25 scores in descending order."""
        q_tokens = sorted(set(_tokens(query)))
        if not q_tokens:
            return []
        facts = self.list_facts()
        if not facts:
            return []

        docs_tokens = [_tokens(f"{f.category} {f.title} {f.content}") for f in facts]
        n_docs = len(docs_tokens)
        avgdl = sum(len(d) for d in docs_tokens) / max(n_docs, 1)
        df: dict[str, int] = {}
        for d in docs_tokens:
            for tok in set(d):
                df[tok] = df.get(tok, 0) + 1

        scored: list[tuple[float, FactItem]] = []
        k1, b = 1.5, 0.75
        for fact, d_toks in zip(facts, docs_tokens):
            if not d_toks:
                continue
            tf: dict[str, int] = {}
            for tok in d_toks:
                tf[tok] = tf.get(tok, 0) + 1
            score = 0.0
            dl = len(d_toks)
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
                score += idf * (freq * (k1 + 1.0) / denom)
            if score > 0.0:
                scored.append((score, fact))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored

    # --- Messages ---
    def add_message(
        self,
        *,
        role: str,
        content: str,
        base_content: str | None = None,
        imprinted_content: str | None = None,
        retrieved_fact_ids: list[int] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> int:
        now = time.time()
        with self._session() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages
                    (role, content, base_content, imprinted_content, retrieved_fact_ids_json, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    role,
                    content,
                    base_content,
                    imprinted_content,
                    json.dumps(retrieved_fact_ids or []),
                    json.dumps(metrics or {}),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_messages(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in reversed(rows):
            out.append(
                {
                    "id": r["id"],
                    "role": r["role"],
                    "content": r["content"],
                    "base_content": r["base_content"],
                    "imprinted_content": r["imprinted_content"],
                    "retrieved_fact_ids": json.loads(r["retrieved_fact_ids_json"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def clear_messages(self) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM messages")

    # --- Corrections (SDFT training queue) ---
    def add_correction(
        self,
        *,
        prompt: str,
        base_response: str,
        preferred_response: str,
        note: str = "",
    ) -> CorrectionItem:
        now = time.time()
        with self._session() as conn:
            cur = conn.execute(
                """
                INSERT INTO corrections (prompt, base_response, preferred_response, note, consumed, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (prompt.strip(), base_response.strip(), preferred_response.strip(), note.strip(), now),
            )
            cid = int(cur.lastrowid)
        return CorrectionItem(
            id=cid,
            prompt=prompt.strip(),
            base_response=base_response.strip(),
            preferred_response=preferred_response.strip(),
            note=note.strip(),
            consumed=False,
            created_at=now,
        )

    def list_corrections(self, *, only_pending: bool = False) -> list[CorrectionItem]:
        sql = "SELECT * FROM corrections"
        if only_pending:
            sql += " WHERE consumed = 0"
        sql += " ORDER BY id DESC"
        with self._session() as conn:
            rows = conn.execute(sql).fetchall()
        return [
            CorrectionItem(
                id=r["id"],
                prompt=r["prompt"],
                base_response=r["base_response"],
                preferred_response=r["preferred_response"],
                note=r["note"],
                consumed=bool(r["consumed"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def delete_correction(self, correction_id: int) -> bool:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM corrections WHERE id = ?", (correction_id,))
        return cur.rowcount > 0

    def mark_corrections_consumed(self, ids: list[int]) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._session() as conn:
            conn.execute(f"UPDATE corrections SET consumed = 1 WHERE id IN ({placeholders})", ids)

    # --- Consolidation Runs ---
    def record_consolidation(self, run: ConsolidationRun) -> ConsolidationRun:
        with self._session() as conn:
            cur = conn.execute(
                """
                INSERT INTO consolidations
                    (model_id, steps, nll_before, nll_after, kl_drift, eval_gate_passed,
                     promoted, num_examples, wall_seconds, artifact_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.model_id,
                    run.steps,
                    run.nll_before,
                    run.nll_after,
                    run.kl_drift,
                    int(run.eval_gate_passed),
                    int(run.promoted),
                    run.num_examples,
                    run.wall_seconds,
                    run.artifact_path,
                    run.created_at,
                ),
            )
            run.id = int(cur.lastrowid)
        return run

    def list_consolidations(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM consolidations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["eval_gate_passed"] = bool(item["eval_gate_passed"])
            item["promoted"] = bool(item["promoted"])
            out.append(item)
        return out

    def export_portable_json(self) -> dict[str, Any]:
        return {
            "profile": self.get_profile(),
            "facts": [asdict(f) for f in self.list_facts()],
            "corrections": [asdict(c) for c in self.list_corrections()],
        }

    # --- Soul registry: cartridges + aliases ---
    @staticmethod
    def _row_to_cartridge(row: sqlite3.Row) -> CartridgeRecord:
        return CartridgeRecord(
            digest=row["digest"],
            base_model=row["base_model"],
            revision=row["revision"],
            payload_kind=row["payload_kind"],
            has_card=bool(row["has_card"]),
            created_at=int(row["created_at"]),
        )

    def get_cartridge(self, digest: str) -> CartridgeRecord | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM cartridges WHERE digest = ?", (digest,)).fetchone()
        return self._row_to_cartridge(row) if row else None

    def list_cartridges(self) -> list[CartridgeRecord]:
        with self._session() as conn:
            rows = conn.execute("SELECT * FROM cartridges ORDER BY created_at, digest").fetchall()
        return [self._row_to_cartridge(r) for r in rows]

    def get_soul(self, name: str) -> CartridgeRecord | None:
        """Return the cartridge bound to alias `name`, or None."""
        with self._session() as conn:
            row = conn.execute(
                "SELECT c.* FROM soul_names s JOIN cartridges c ON c.digest = s.digest "
                "WHERE s.name = ?",
                (name,),
            ).fetchone()
        return self._row_to_cartridge(row) if row else None

    def get_souls(self, names: Iterable[str]) -> dict[str, CartridgeRecord]:
        """Resolve several aliases in one statement (one consistent read snapshot)."""
        wanted = list(dict.fromkeys(names))
        if not wanted:
            return {}
        marks = ",".join("?" for _ in wanted)
        with self._session() as conn:
            rows = conn.execute(
                "SELECT s.name AS alias, c.* FROM soul_names s "
                f"JOIN cartridges c ON c.digest = s.digest WHERE s.name IN ({marks})",
                wanted,
            ).fetchall()
        return {r["alias"]: self._row_to_cartridge(r) for r in rows}

    def list_souls(self) -> list[tuple[str, CartridgeRecord]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT s.name AS alias, c.* FROM soul_names s "
                "JOIN cartridges c ON c.digest = s.digest ORDER BY s.name"
            ).fetchall()
        return [(r["alias"], self._row_to_cartridge(r)) for r in rows]

    def bind_soul(
        self,
        name: str,
        record: CartridgeRecord,
        *,
        replace: bool = False,
        publish: Callable[[], None] | None = None,
        on_orphan: Callable[[str], None] | None = None,
        job_id: str | None = None,
    ) -> str | None:
        """Insert or replace alias `name` -> `record` in one `BEGIN IMMEDIATE` transaction.

        Order inside the write lock: job state check, alias conflict check, `publish()` (the
        caller's durable object write), cartridge row, alias row, optional job `running ->
        succeeded`, then `on_orphan(previous_digest)` when a replaced cartridge lost its last
        alias. Any failure rolls back every row. Returns the previously bound digest, if any.
        """
        now = int(time.time())
        orphan: str | None = None
        with self._write_txn() as conn:
            if job_id is not None:
                row = conn.execute(
                    "SELECT state FROM compile_jobs WHERE id = ?", (job_id,)
                ).fetchone()
                if row is None or row["state"] != "running":
                    raise JobStateError(job_id, row["state"] if row else None)
            row = conn.execute("SELECT digest FROM soul_names WHERE name = ?", (name,)).fetchone()
            previous = row["digest"] if row else None
            if previous is not None and previous != record.digest and not replace:
                raise make_error(
                    "name_conflict",
                    f"Soul {name!r} is already bound to cartridge {previous[:12]}; "
                    "pass replace=True to rebind it.",
                )
            if publish is not None:
                publish()
            conn.execute(
                "INSERT OR IGNORE INTO cartridges "
                "(digest, base_model, revision, payload_kind, has_card, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.digest,
                    record.base_model,
                    record.revision,
                    record.payload_kind,
                    int(record.has_card),
                    record.created_at or now,
                ),
            )
            conn.execute(
                "INSERT INTO soul_names (name, digest) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET digest = excluded.digest",
                (name, record.digest),
            )
            if job_id is not None:
                conn.execute(
                    "UPDATE compile_jobs SET state = 'succeeded', result_digest = ?, "
                    "error_code = NULL, error_detail = '', updated_at = ? "
                    "WHERE id = ? AND state = 'running'",
                    (record.digest, now, job_id),
                )
            if previous is not None and previous != record.digest and on_orphan is not None:
                orphan = self._prune_orphan_row(conn, previous)
        if orphan is not None and on_orphan is not None:
            on_orphan(orphan)
        return previous

    def delete_soul(self, name: str, *, on_orphan: Callable[[str], None] | None = None) -> bool:
        """Remove alias `name`; call `on_orphan(digest)` after commit if its cartridge lost its last alias."""
        orphan: str | None = None
        with self._write_txn() as conn:
            row = conn.execute("SELECT digest FROM soul_names WHERE name = ?", (name,)).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM soul_names WHERE name = ?", (name,))
            if on_orphan is not None:
                orphan = self._prune_orphan_row(conn, row["digest"])
        if orphan is not None and on_orphan is not None:
            on_orphan(orphan)
        return True

    @staticmethod
    def _prune_orphan_row(conn: sqlite3.Connection, digest: str) -> str | None:
        if conn.execute("SELECT 1 FROM soul_names WHERE digest = ? LIMIT 1", (digest,)).fetchone():
            return None
        # Job history keeps its result_digest reference; only unreferenced rows go.
        conn.execute(
            "DELETE FROM cartridges WHERE digest = ? AND NOT EXISTS "
            "(SELECT 1 FROM compile_jobs WHERE result_digest = ?)",
            (digest, digest),
        )
        return digest

    # --- Compile jobs ---
    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            name=row["name"],
            base_model=row["base_model"],
            revision=row["revision"],
            state=row["state"],
            result_digest=row["result_digest"],
            error_code=row["error_code"],
            error_detail=row["error_detail"],
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
        )

    def create_compile_job(self, *, job_id: str, name: str, base_model: str, revision: str) -> Job:
        now = int(time.time())
        with self._session() as conn:
            conn.execute(
                "INSERT INTO compile_jobs "
                "(id, name, base_model, revision, state, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
                (job_id, name, base_model, revision, now, now),
            )
        return Job(
            id=job_id,
            name=name,
            base_model=base_model,
            revision=revision,
            state="queued",
            created_at=now,
            updated_at=now,
        )

    def get_compile_job(self, job_id: str) -> Job | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM compile_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_compile_jobs(self) -> list[Job]:
        """All compile jobs, newest first."""
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM compile_jobs ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def transition_compile_job(
        self,
        job_id: str,
        *,
        expected: str | Iterable[str],
        state: str,
        result_digest: str | None = None,
        error_code: str | None = None,
        error_detail: str = "",
    ) -> Job | None:
        """Compare-and-set: move the job to `state` only if it is currently in `expected`.

        Returns the updated job, or None when the job is missing or in another state.
        """
        allowed = (expected,) if isinstance(expected, str) else tuple(expected)
        for s in (state, *allowed):
            if s not in JOB_STATES:
                raise ValueError(f"Unknown compile job state {s!r}.")
        if not allowed:
            raise ValueError("expected must name at least one state.")
        marks = ",".join("?" for _ in allowed)
        with self._session() as conn:
            cur = conn.execute(
                "UPDATE compile_jobs SET state = ?, result_digest = ?, error_code = ?, "
                f"error_detail = ?, updated_at = ? WHERE id = ? AND state IN ({marks})",
                (
                    state,
                    result_digest,
                    error_code,
                    error_detail,
                    int(time.time()),
                    job_id,
                    *allowed,
                ),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM compile_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row)

    def mark_interrupted_on_startup(
        self, detail: str = "Imprint stopped before this job finished."
    ) -> int:
        """Mark every queued/running compile job `interrupted`. Only the job owner calls this."""
        marks = ",".join("?" for _ in ACTIVE_JOB_STATES)
        with self._session() as conn:
            cur = conn.execute(
                "UPDATE compile_jobs SET state = 'interrupted', error_code = 'interrupted', "
                f"error_detail = ?, updated_at = ? WHERE state IN ({marks})",
                (detail, int(time.time()), *ACTIVE_JOB_STATES),
            )
        return cur.rowcount
