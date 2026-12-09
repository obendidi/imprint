"""Immutable, content-addressed local registry of installed `.soul` cartridges.

Layout under `data_dir`:

- `cartridges/objects/<sha256>.soul`: published objects, never modified in place.
- `cartridges/staging/`: private copies being hashed and validated before publish.

Aliases (`soul_names`) and cartridge metadata live in SQLite. An install copies the source
bytes into staging, hashes and inspects that exact copy, then publishes it with `os.replace`
and binds the alias inside one `BEGIN IMMEDIATE` transaction, so readers never see an alias
whose object was not fully written. Imports no MLX or engine code.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from imprint.contracts import (
    ACCEPTED_CARTRIDGE_EXTS,
    CARTRIDGE_EXT,
    MAX_BLEND_RANK,
    PAYLOAD_PORTAL_LINEAR_256,
    Artifact,
    BaseRef,
    Term,
    make_error,
    parse_selector,
    validate_soul_name,
)
from imprint.storage import CartridgeRecord, ImprintStore

Inspector = Callable[[Path], Artifact]

_COPY_CHUNK = 1 << 20


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _base_matches(record: CartridgeRecord, base: BaseRef) -> bool:
    return record.base_model == base.model_id and (
        not base.revision or record.revision == base.revision
    )


class SoulRegistry:
    """Resolve soul aliases to validated, immutable cartridge objects."""

    def __init__(
        self,
        store: ImprintStore,
        data_dir: Path,
        *,
        inspector: Inspector | None = None,
    ) -> None:
        self.store = store
        self.data_dir = Path(data_dir)
        self.objects_dir = self.data_dir / "cartridges" / "objects"
        self.staging_dir = self.data_dir / "cartridges" / "staging"
        self._inspector = inspector
        self._lock = threading.Lock()
        # digest -> ((st_size, st_mtime_ns), artifact); objects are immutable, so a matching
        # stat means the earlier full inspection still holds.
        self._cache: dict[str, tuple[tuple[int, int], Artifact]] = {}

    def object_path(self, digest: str) -> Path:
        return self.objects_dir / f"{digest}{CARTRIDGE_EXT}"

    # --- Writes ---
    def install(
        self,
        path: Path,
        *,
        name: str,
        replace: bool = False,
        job_id: str | None = None,
    ) -> Artifact:
        """Install the cartridge at `path` under alias `name`.

        Re-installing the same bytes under the same name is a no-op. Binding a name that
        already points at different bytes raises `name_conflict` unless `replace=True`.
        With `job_id`, the alias and the job's `running -> succeeded` transition commit in
        the same transaction; if the job is no longer running, nothing is published and
        `JobStateError` is raised.
        """
        validate_soul_name(name)
        src = Path(path)
        if src.suffix.lower() not in ACCEPTED_CARTRIDGE_EXTS:
            raise make_error(
                "invalid_archive",
                f"{src.name}: expected a {' or '.join(ACCEPTED_CARTRIDGE_EXTS)} cartridge.",
            )
        if not src.is_file():
            raise make_error("invalid_archive", f"Cartridge {src} does not exist.")

        staged, digest = self._stage(src)
        try:
            artifact = self._inspect(staged)
            if artifact.digest != digest:
                raise make_error(
                    "digest_mismatch",
                    f"Inspector reported digest {artifact.digest[:12]} but staged bytes hash "
                    f"to {digest[:12]}.",
                )
            record = CartridgeRecord(
                digest=digest,
                base_model=artifact.base.model_id,
                revision=artifact.base.revision,
                payload_kind=artifact.payload_kind,
                has_card=artifact.has_card,
                created_at=int(time.time()),
            )
            self.store.bind_soul(
                name,
                record,
                replace=replace,
                publish=lambda: self._publish(staged, digest),
                on_orphan=self._discard_object,
                job_id=job_id,
            )
        finally:
            staged.unlink(missing_ok=True)
        return self._remember(digest, artifact)

    def remove(self, name: str, *, gc_object: bool = True) -> bool:
        """Remove alias `name`. With `gc_object`, delete its object once no alias uses it."""
        validate_soul_name(name)
        return self.store.delete_soul(name, on_orphan=self._discard_object if gc_object else None)

    def _stage(self, src: Path) -> tuple[Path, str]:
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        fd, raw = tempfile.mkstemp(dir=self.staging_dir, prefix=".install-", suffix=CARTRIDGE_EXT)
        staged = Path(raw)
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as out, src.open("rb") as inp:
                while chunk := inp.read(_COPY_CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return staged, digest.hexdigest()

    def _publish(self, staged: Path, digest: str) -> None:
        # Content-addressed: replacing an existing object writes identical bytes and also
        # heals a truncated or tampered copy.
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        os.replace(staged, self.object_path(digest))
        _fsync_dir(self.objects_dir)

    def _discard_object(self, digest: str) -> None:
        self.object_path(digest).unlink(missing_ok=True)
        with self._lock:
            self._cache.pop(digest, None)

    # --- Reads ---
    def get(self, name: str) -> Artifact:
        validate_soul_name(name)
        record = self.store.get_soul(name)
        if record is None:
            raise make_error("unknown_soul", f"No soul named {name!r} is installed.")
        return self._load(record)

    def list_souls(self) -> list[tuple[str, Artifact]]:
        return [(name, self._load(record)) for name, record in self.store.list_souls()]

    def list_models(self, *, base: BaseRef) -> tuple[str, ...]:
        """`("base", *aliases)` for every installed soul built on `base`."""
        names = [name for name, record in self.store.list_souls() if _base_matches(record, base)]
        return ("base", *names)

    def resolve(self, selector: str, *, base: BaseRef) -> tuple[Term, ...]:
        """Resolve a model selector into servable terms for the active `base`."""
        parsed = parse_selector(selector)
        if not parsed:
            return ()
        records = self.store.get_souls(term.name for term in parsed)
        seen: dict[str, str] = {}
        for term in parsed:
            record = records.get(term.name)
            if record is None:
                raise make_error("unknown_soul", f"No soul named {term.name!r} is installed.")
            if record.digest in seen:
                raise make_error(
                    "invalid_selector",
                    f"Souls {seen[record.digest]!r} and {term.name!r} are the same cartridge.",
                )
            seen[record.digest] = term.name
            if record.payload_kind == PAYLOAD_PORTAL_LINEAR_256:
                raise make_error(
                    "decoder_unavailable",
                    f"Soul {term.name!r} is a {PAYLOAD_PORTAL_LINEAR_256} cartridge; no decoder "
                    "is available to serve it.",
                )
            if not _base_matches(record, base):
                raise make_error(
                    "incompatible_base",
                    f"Soul {term.name!r} targets {record.base_model}@{record.revision[:12]}, "
                    f"but the active base is {base.model_id}@{base.revision[:12]}.",
                )
        terms = tuple(
            Term(artifact=self._load(records[term.name]), weight=term.weight) for term in parsed
        )
        rank = sum(t.artifact.portal.rank for t in terms if t.artifact.portal is not None)
        if rank > MAX_BLEND_RANK:
            raise make_error(
                "limit_exceeded",
                f"Selector {selector!r} sums to rank {rank}; the maximum is {MAX_BLEND_RANK}.",
            )
        return terms

    def _load(self, record: CartridgeRecord) -> Artifact:
        obj = self.object_path(record.digest)
        try:
            st = obj.stat()
        except FileNotFoundError:
            raise make_error(
                "invalid_archive",
                f"Cartridge object {obj} is missing; reinstall or remove the soul.",
            ) from None
        key = (st.st_size, st.st_mtime_ns)
        with self._lock:
            hit = self._cache.get(record.digest)
        if hit is not None and hit[0] == key:
            return hit[1]
        artifact = self._inspect(obj)
        if artifact.digest != record.digest:
            raise make_error(
                "digest_mismatch",
                f"Cartridge object {obj} hashes to {artifact.digest[:12]}, "
                f"expected {record.digest[:12]}.",
            )
        artifact = dataclasses.replace(artifact, path=obj)
        with self._lock:
            self._cache[record.digest] = (key, artifact)
        return artifact

    def _remember(self, digest: str, artifact: Artifact) -> Artifact:
        obj = self.object_path(digest)
        artifact = dataclasses.replace(artifact, path=obj)
        try:
            st = obj.stat()
        except FileNotFoundError:
            return artifact
        with self._lock:
            self._cache[digest] = ((st.st_size, st.st_mtime_ns), artifact)
        return artifact

    def _inspect(self, path: Path) -> Artifact:
        if self._inspector is None:
            from imprint.cartridge import inspect_cartridge

            self._inspector = inspect_cartridge
        return self._inspector(path)
