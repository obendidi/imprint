"""Single-thread execution owner for every engine operation.

`ModelService` runs one dedicated OS thread that drains a bounded FIFO queue. Streaming chat,
cartridge compiles, card generation, and legacy workbench calls (`call`) all execute on that
thread, one at a time, so the loaded model is never touched concurrently. Async callers get
results through loop-safe handoffs; a full queue raises `queue_full` (HTTP 429).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import queue
import threading
import uuid
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from imprint.contracts import (
    CARTRIDGE_EXT,
    ChatSpec,
    CompileSpec,
    Delta,
    EngineProtocol,
    ImprintError,
    Job,
    make_error,
    validate_soul_name,
)
from imprint.registry import SoulRegistry
from imprint.storage import JobStateError

T = TypeVar("T")

log = logging.getLogger(__name__)

METAL_LOCK_NAME = ".imprint-metal.lock"


def _shutdown_error() -> ImprintError:
    return make_error("engine_unavailable", "The model service is shutting down.")


class MetalLock:
    """Nonblocking per-user lockfile so only one process loads a model onto the Metal GPU."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def acquire(self) -> None:
        import fcntl

        if self._fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise make_error(
                "engine_unavailable",
                f"Another Imprint process already owns the model (lock {self.path}).",
            ) from None
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd

    def release(self) -> None:
        import fcntl

        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@dataclass(eq=False)
class _Op:
    """One unit of work for the owner thread.

    `run` executes on the owner thread. `abort` replaces `run` for an op dropped at shutdown
    before it started. `interrupt` is called (from the closing thread) on the op running at
    shutdown, before `cancel` is set.
    """

    run: Callable[[], None]
    abort: Callable[[BaseException], None]
    cancel: threading.Event = field(default_factory=threading.Event)
    interrupt: Callable[[BaseException], None] | None = None


_UNSET = object()


class _Channel:
    """Bounded producer (owner thread) / consumer (event loop) handoff for one chat stream."""

    def __init__(self, loop: asyncio.AbstractEventLoop, capacity: int) -> None:
        self._loop = loop
        self._capacity = capacity
        self.cancel = threading.Event()
        self._cond = threading.Condition()
        self._buf: deque[Delta] = deque()
        self._terminal: object = _UNSET  # None = clean end, BaseException = error
        self._running = False
        self._consumer_closed = False
        self.ready = asyncio.Event()
        self.released = asyncio.Event()

    def _wake(self, event: asyncio.Event) -> None:
        try:
            self._loop.call_soon_threadsafe(event.set)
        except RuntimeError:  # event loop closed: nobody is consuming any more
            self.cancel.set()

    # --- owner thread ---
    def begin(self) -> bool:
        with self._cond:
            if self.cancel.is_set():
                return False
            self._running = True
            return True

    def put(self, delta: Delta) -> bool:
        """Block while the buffer is full; return False once the stream is cancelled."""
        with self._cond:
            while len(self._buf) >= self._capacity and not self.cancel.is_set():
                self._cond.wait()
            if self.cancel.is_set():
                return False
            self._buf.append(delta)
        self._wake(self.ready)
        return not self.cancel.is_set()

    def finish(self, exc: BaseException | None) -> None:
        with self._cond:
            if self._terminal is _UNSET:
                self._terminal = exc
        self._wake(self.ready)

    def release(self) -> None:
        with self._cond:
            self._running = False
        self._wake(self.released)

    def interrupt(self, exc: BaseException) -> None:
        self.finish(exc)
        self.cancel.set()
        with self._cond:
            self._cond.notify_all()

    def abandon(self, exc: BaseException) -> None:
        self.finish(exc)
        self._wake(self.released)

    # --- consumer (event loop) ---
    def close_consumer(self) -> bool:
        """Cancel from the consumer side. True if the producer is running and must be awaited."""
        with self._cond:
            self._consumer_closed = True
            self.cancel.set()
            self._cond.notify_all()
            return self._running

    async def wait_first(self) -> None:
        """Wait for the first delta or the end; raise a pre-stream error instead of yielding."""
        while True:
            with self._cond:
                if self._buf:
                    return
                if self._terminal is not _UNSET:
                    exc, self._terminal = self._terminal, None
                    if isinstance(exc, BaseException):
                        raise exc
                    return
                self.ready.clear()
            await self.ready.wait()

    async def next(self) -> Delta:
        while True:
            with self._cond:
                if self._consumer_closed:
                    raise StopAsyncIteration
                if self._buf:
                    delta = self._buf.popleft()
                    self._cond.notify_all()
                    return delta
                if self._terminal is not _UNSET:
                    exc, self._terminal = self._terminal, None
                    if isinstance(exc, BaseException):
                        raise exc
                    raise StopAsyncIteration
                self.ready.clear()
            await self.ready.wait()


class ChatStream:
    """Async iterator of `Delta` events for one chat request.

    `aclose()` cancels generation, wakes a producer blocked on a full buffer, and waits until
    the owner thread has released the engine. Dropping the stream without closing it cancels
    generation as well.
    """

    def __init__(self, channel: _Channel) -> None:
        self._channel = channel
        self._finalizer = weakref.finalize(self, channel.close_consumer)

    def __aiter__(self) -> ChatStream:
        return self

    async def __anext__(self) -> Delta:
        return await self._channel.next()

    async def aclose(self) -> None:
        if self._channel.close_consumer():
            await self._channel.released.wait()
        self._finalizer.detach()


class ModelService:
    """Own the engine on one thread; serialize chat, compile, card, and workbench calls."""

    def __init__(
        self,
        engine: EngineProtocol,
        registry: SoulRegistry,
        *,
        use_metal_lock: bool = False,
        max_pending: int = 16,
        stream_buffer: int = 32,
    ) -> None:
        if max_pending < 1 or stream_buffer < 1:
            raise ValueError("max_pending and stream_buffer must be >= 1.")
        self._engine = engine
        self._registry = registry
        self._store = registry.store
        self._max_pending = max_pending
        self._stream_buffer = stream_buffer
        self._lock = MetalLock(registry.data_dir / METAL_LOCK_NAME) if use_metal_lock else None
        self._queue: queue.Queue[_Op | None] = queue.Queue(maxsize=max_pending)
        self._submit_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._closing = False
        self._current: _Op | None = None
        self._job_cancels: dict[str, threading.Event] = {}

    # --- lifecycle ---
    def base_ref(self) -> Any:
        return self._engine.base_ref()

    def start(self) -> None:
        with self._submit_lock:
            if self._closed:
                raise make_error("engine_unavailable", "The model service was closed.")
            if self._started:
                return
            if self._lock is not None:
                # Holding the lock proves no other live process owns queued/running jobs.
                self._lock.acquire()
                try:
                    self._store.mark_interrupted_on_startup()
                except BaseException:
                    self._lock.release()
                    raise
            self._thread = threading.Thread(
                target=self._worker, name="imprint-model-owner", daemon=True
            )
            self._thread.start()
            self._started = True

    def close(self, timeout: float = 30.0) -> None:
        """Cancel the running op, fail every pending op, and stop the owner thread."""
        with self._submit_lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
        if not started:
            return
        exc = _shutdown_error()
        with self._state_lock:
            self._closing = True
            current = self._current
            own_jobs = list(self._job_cancels)
            self._job_cancels.clear()
        if current is not None:
            if current.interrupt is not None:
                current.interrupt(exc)
            current.cancel.set()
        while True:
            try:
                op = self._queue.get_nowait()
            except queue.Empty:
                break
            if op is not None:
                op.cancel.set()
                op.abort(exc)
        for job_id in own_jobs:
            self._store.transition_compile_job(
                job_id,
                expected=("queued", "running"),
                state="interrupted",
                error_code="interrupted",
                error_detail="Imprint shut down before this job finished.",
            )
        self._queue.put_nowait(None)
        assert self._thread is not None
        self._thread.join(timeout)
        if self._thread.is_alive():
            # Keep the Metal lock: the engine still holds the model until the process exits.
            log.warning("Model owner thread did not stop within %.1fs.", timeout)
            return
        if self._lock is not None:
            self._lock.release()

    def _worker(self) -> None:
        while True:
            op = self._queue.get()
            if op is None:
                return
            with self._state_lock:
                closing = self._closing
                if not closing:
                    self._current = op
            if closing:
                op.cancel.set()
                op.abort(_shutdown_error())
                continue
            try:
                op.run()
            except BaseException:
                log.exception("Model service operation failed.")
            finally:
                with self._state_lock:
                    self._current = None

    def _enqueue(self, op: _Op) -> None:
        with self._submit_lock:
            self._check_open()
            try:
                self._queue.put_nowait(op)
            except queue.Full:
                raise self._queue_full() from None

    def _check_open(self) -> None:
        if not self._started:
            raise make_error("engine_unavailable", "The model service is not started.")
        if self._closed:
            raise _shutdown_error()

    def _queue_full(self) -> ImprintError:
        return make_error(
            "queue_full",
            f"The model is busy ({self._max_pending} operations already waiting); retry later.",
        )

    # --- chat ---
    async def open_chat(self, req: ChatSpec) -> ChatStream:
        """Pin the selector's cartridges, queue generation, and wait for the first event.

        Selector, queue, and engine errors that happen before the first delta raise here, so
        callers can still answer with a plain error response instead of a broken stream.
        """
        terms = self._registry.resolve(req.model, base=self._engine.base_ref())
        channel = _Channel(asyncio.get_running_loop(), self._stream_buffer)

        def run() -> None:
            if not channel.begin():
                return
            try:
                it = self._engine.stream_chat(req, terms, channel.cancel)
                try:
                    for delta in it:
                        if not channel.put(delta):
                            break
                finally:
                    close = getattr(it, "close", None)
                    if callable(close):
                        close()
                channel.finish(None)
            except BaseException as exc:
                channel.finish(exc)
            finally:
                channel.release()

        self._enqueue(
            _Op(run=run, abort=channel.abandon, cancel=channel.cancel, interrupt=channel.interrupt)
        )
        stream = ChatStream(channel)
        try:
            await channel.wait_first()
        except BaseException:
            channel.close_consumer()
            raise
        return stream

    # --- compile jobs ---
    async def submit_compile(self, req: CompileSpec) -> Job:
        """Validate, persist a `queued` job, and enqueue it. Returns without waiting."""
        validate_soul_name(req.name)
        base = self._engine.base_ref()
        if req.base.model_id != base.model_id or (
            req.base.revision and req.base.revision != base.revision
        ):
            raise make_error(
                "incompatible_base",
                f"Compile targets {req.base.model_id}, but the loaded base is {base.model_id}.",
            )
        if not req.replace and self._store.get_soul(req.name) is not None:
            raise make_error(
                "name_conflict",
                f"Soul {req.name!r} already exists; pass replace=True to overwrite it.",
            )
        job_id = uuid.uuid4().hex
        cancel = threading.Event()
        op = _Op(
            run=lambda: self._run_compile(job_id, req, cancel),
            abort=lambda exc: None,  # close() marks this service's active jobs interrupted
            cancel=cancel,
        )
        with self._submit_lock:
            self._check_open()
            if self._queue.full():
                raise self._queue_full()
            job = self._store.create_compile_job(
                job_id=job_id, name=req.name, base_model=base.model_id, revision=base.revision
            )
            with self._state_lock:
                self._job_cancels[job_id] = cancel
            self._queue.put_nowait(op)
        return job

    def _run_compile(self, job_id: str, req: CompileSpec, cancel: threading.Event) -> None:
        try:
            if cancel.is_set() or not self._store.transition_compile_job(
                job_id, expected="queued", state="running"
            ):
                return
            self._registry.staging_dir.mkdir(parents=True, exist_ok=True)
            dest = self._registry.staging_dir / f"compile-{job_id}{CARTRIDGE_EXT}"
            try:
                artifact = self._engine.compile_cartridge(req, dest, cancel)
                if cancel.is_set():
                    self._finish_job(job_id, "cancelled", "cancelled", "Cancelled during compile.")
                    return
                self._registry.install(
                    artifact.path, name=req.name, replace=req.replace, job_id=job_id
                )
            finally:
                dest.unlink(missing_ok=True)
        except JobStateError:
            pass  # cancelled or interrupted while compiling; nothing was published
        except ImprintError as exc:
            state = "cancelled" if cancel.is_set() else "failed"
            self._finish_job(job_id, state, exc.code, exc.message)
        except Exception as exc:
            if cancel.is_set():
                self._finish_job(job_id, "cancelled", "cancelled", str(exc) or "Cancelled during compile.")
                return
            log.exception("Compile job %s failed.", job_id)
            self._finish_job(job_id, "failed", "internal_error", f"{type(exc).__name__}: {exc}")
        finally:
            with self._state_lock:
                self._job_cancels.pop(job_id, None)

    def _finish_job(self, job_id: str, state: str, code: str, detail: str) -> None:
        self._store.transition_compile_job(
            job_id, expected="running", state=state, error_code=code, error_detail=detail
        )

    def get_job(self, job_id: str) -> Job:
        job = self._store.get_compile_job(job_id)
        if job is None:
            raise make_error("unknown_job", f"No compile job {job_id!r}.")
        return job

    def list_jobs(self) -> list[Job]:
        return self._store.list_compile_jobs()

    async def cancel_job(self, job_id: str) -> Job:
        """Cancel a queued or running job. Finished jobs are returned unchanged."""
        job = self.get_job(job_id)
        if job.state not in ("queued", "running"):
            return job
        with self._state_lock:
            event = self._job_cancels.get(job_id)
        if event is not None:
            event.set()
        cancelled = self._store.transition_compile_job(
            job_id,
            expected=("queued", "running"),
            state="cancelled",
            error_code="cancelled",
            error_detail="Cancelled by request.",
        )
        return cancelled or self.get_job(job_id)

    # --- other engine work ---
    def call(self, fn: Callable[[], T]) -> T:
        """Run `fn` on the owner thread and block until it returns (sync bridge)."""
        if self._thread is not None and threading.current_thread() is self._thread:
            return fn()
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()

        def run() -> None:
            if not fut.set_running_or_notify_cancel():
                return
            try:
                fut.set_result(fn())
            except BaseException as exc:
                fut.set_exception(exc)

        def abort(exc: BaseException) -> None:
            if fut.set_running_or_notify_cancel():
                fut.set_exception(exc)

        self._enqueue(_Op(run=run, abort=abort))
        return fut.result()

    async def generate_card(self, selector: str) -> str:
        terms = self._registry.resolve(selector, base=self._engine.base_ref())
        return await self._run_async(lambda cancel: self._engine.generate_card(terms, cancel))

    async def _run_async(self, fn: Callable[[threading.Event], T]) -> T:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[T] = loop.create_future()
        cancel = threading.Event()

        def deliver(setter: Callable[[Any], object], value: object) -> None:
            def _apply() -> None:
                if not fut.done():
                    setter(value)

            try:
                loop.call_soon_threadsafe(_apply)
            except RuntimeError:
                pass  # loop closed; the awaiting caller is gone

        def run() -> None:
            if cancel.is_set():
                return
            try:
                result = fn(cancel)
            except BaseException as exc:
                deliver(fut.set_exception, exc)
                return
            deliver(fut.set_result, result)

        def abort(exc: BaseException) -> None:
            deliver(fut.set_exception, exc)

        self._enqueue(_Op(run=run, abort=abort, cancel=cancel))
        try:
            return await fut
        except asyncio.CancelledError:
            cancel.set()
            raise
