"""SQLite persistence for Imprint's Fact Ledger, corrections, and weight consolidation log."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"\w{2,}")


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


class ImprintStore:
    """Thread-safe SQLite store separating exact facts (Ledger) from weight training signals."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    @contextlib.contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(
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
                );

                INSERT OR IGNORE INTO profile (id, display_name, summary, voice_traits_json, updated_at)
                VALUES (1, 'My Imprint', '', '[]', 0);

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'project',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fact_embeddings (
                    fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
                    vec BLOB NOT NULL,
                    external_id TEXT NOT NULL DEFAULT '',
                    modality TEXT NOT NULL DEFAULT 'text',
                    alignment_id TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    base_content TEXT,
                    imprinted_content TEXT,
                    retrieved_fact_ids_json TEXT NOT NULL DEFAULT '[]',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    base_response TEXT NOT NULL,
                    preferred_response TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    consumed INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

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
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(fact_embeddings)").fetchall()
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
