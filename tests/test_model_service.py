"""ModelService: single owner thread, FIFO ordering, streaming backpressure, jobs, shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from imprint.contracts import (
    PAYLOAD_PORTAL_FULL,
    Artifact,
    BaseRef,
    ChatSpec,
    CompileSpec,
    Delta,
    EngineProtocol,
    ImprintError,
    PortalMeta,
    Term,
    make_error,
)
from imprint.registry import SoulRegistry
from imprint.service import METAL_LOCK_NAME, ModelService
from imprint.storage import ImprintStore

BASE = BaseRef("org/base-model", "a" * 40)


# --- fakes -------------------------------------------------------------------------------
def fake_inspect(path: Path) -> Artifact:
    data = path.read_bytes()
    try:
        meta = json.loads(data)
    except ValueError:
        raise make_error("invalid_archive", f"{path.name} is not a cartridge") from None
    portal = PortalMeta(0, 8, 1, 64, 2048, 2048, meta["rank"], 1.0, False, ("down_proj",), ())
    return Artifact(
        path=path,
        digest=hashlib.sha256(data).hexdigest(),
        base=BaseRef(meta["base_model"], meta["revision"]),
        payload_kind=PAYLOAD_PORTAL_FULL,
        portal=portal,
        has_card=True,
    )


def write_soul(path: Path, *, salt: str, base: BaseRef = BASE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"base_model": base.model_id, "revision": base.revision, "rank": 8, "salt": salt}
    path.write_text(json.dumps(payload))
    return path


class FakeEngine:
    """Scriptable engine; records which thread ran each op and whether ops ever overlapped."""

    def __init__(self, base: BaseRef = BASE) -> None:
        self.base = base
        self.modes: dict[str, str] = {}
        self.log: list[str] = []
        self.threads: set[int] = set()
        self.active = 0
        self.max_active = 0
        self.closed: list[str] = []
        self.compile_started = threading.Event()
        self.compile_gate: threading.Event | None = None
        self.compile_error: Exception | None = None
        self._mu = threading.Lock()

    def base_ref(self) -> BaseRef:
        return self.base

    @contextlib.contextmanager
    def _op(self, label: str) -> Iterator[None]:
        with self._mu:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.threads.add(threading.get_ident())
            self.log.append(f"start:{label}")
        try:
            yield
        finally:
            with self._mu:
                self.active -= 1
                self.log.append(f"end:{label}")

    def stream_chat(
        self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
    ) -> Iterator[Delta]:
        mode = self.modes.get(req.model, "short")
        with self._op(req.model):
            try:
                if mode == "fail-first":
                    raise make_error("insufficient_memory", "adapter does not fit")
                if mode == "short":
                    for i in range(3):
                        yield Delta(text=f"{req.model}:{i}", completion_tokens=i + 1)
                elif mode == "endless":
                    while not cancel.is_set():
                        yield Delta(text="x")
                elif mode == "slow":
                    while not cancel.is_set():
                        time.sleep(0.01)
                        yield Delta(text="s")
                elif mode == "fail-after-one":
                    yield Delta(text="partial")
                    raise make_error("engine_unavailable", "GPU went away")
                yield Delta(text="", finish_reason="stop")
            finally:
                self.closed.append(req.model)

    def compile_cartridge(self, req: CompileSpec, dest: Path, cancel: threading.Event) -> Artifact:
        with self._op(f"compile:{req.name}"):
            self.compile_started.set()
            if self.compile_gate is not None:
                assert self.compile_gate.wait(5)
            if self.compile_error is not None:
                raise self.compile_error
            write_soul(dest, salt=f"{req.name}:{req.teacher_prompt}")
            return fake_inspect(dest)

    def generate_card(self, terms: tuple[Term, ...], cancel: threading.Event) -> str:
        with self._op("card"):
            return f"card:{len(terms)}"


def make_service(
    tmp_path: Path, *, data_dir: Path | None = None, **kwargs: object
) -> tuple[ModelService, FakeEngine, SoulRegistry]:
    data_dir = data_dir or tmp_path / "data"
    store = ImprintStore(tmp_path / "db" / "imprint.db")
    registry = SoulRegistry(store, data_dir, inspector=fake_inspect)
    engine = FakeEngine()
    assert isinstance(engine, EngineProtocol)
    svc = ModelService(engine, registry, **kwargs)  # type: ignore[arg-type]
    svc.start()
    return svc, engine, registry


@contextlib.contextmanager
def hold_owner(svc: ModelService) -> Iterator[threading.Event]:
    """Occupy the owner thread with a blocking `call` so later ops stay queued."""
    gate, started = threading.Event(), threading.Event()

    def block() -> None:
        started.set()
        assert gate.wait(5)

    t = threading.Thread(target=svc.call, args=(block,))
    t.start()
    assert started.wait(2)
    try:
        yield gate
    finally:
        gate.set()
        t.join(5)


async def idle(svc: ModelService) -> None:
    """Return once every op queued before this call has finished (FIFO barrier)."""
    await asyncio.to_thread(svc.call, lambda: None)


def chat(model: str) -> ChatSpec:
    return ChatSpec(model=model, messages=(("user", "hi"),), stream=True)


def compile_spec(name: str, **kwargs: object) -> CompileSpec:
    return CompileSpec(name=name, base=BASE, teacher_prompt="be terse", **kwargs)  # type: ignore[arg-type]


async def collect(svc: ModelService, model: str) -> list[str]:
    stream = await svc.open_chat(chat(model))
    return [d.text async for d in stream]


# --- tests -------------------------------------------------------------------------------
def test_chat_requests_run_fifo_on_one_owner_thread(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path)
    reg.install(write_soul(tmp_path / "a.soul", salt="a"), name="alpha")
    reg.install(write_soul(tmp_path / "b.soul", salt="b"), name="beta")

    async def main() -> list[list[str]]:
        with hold_owner(svc):
            tasks = [asyncio.create_task(collect(svc, m)) for m in ("alpha", "beta", "alpha")]
            await asyncio.sleep(0.05)  # all three are queued behind the blocker
            assert engine.log == []
        return await asyncio.gather(*tasks)

    try:
        outputs = asyncio.run(main())
    finally:
        svc.close()
    assert outputs[0] == ["alpha:0", "alpha:1", "alpha:2", ""]
    assert outputs[1] == ["beta:0", "beta:1", "beta:2", ""]
    assert engine.log == [
        "start:alpha",
        "end:alpha",
        "start:beta",
        "end:beta",
        "start:alpha",
        "end:alpha",
    ]
    assert engine.max_active == 1
    assert len(engine.threads) == 1
    assert threading.get_ident() not in engine.threads


@pytest.mark.parametrize("mode", ["endless", "slow"])
def test_closing_a_stream_mid_generation_frees_the_owner_immediately(
    tmp_path: Path, mode: str
) -> None:
    svc, engine, reg = make_service(tmp_path, stream_buffer=4)
    reg.install(write_soul(tmp_path / "s.soul", salt="s"), name="stuck")
    reg.install(write_soul(tmp_path / "n.soul", salt="n"), name="next")
    engine.modes["stuck"] = mode

    async def main() -> float:
        stream = await svc.open_chat(chat("stuck"))
        assert (await stream.__anext__()).text
        await asyncio.sleep(0.1)  # stop reading: the producer fills the buffer and blocks
        t0 = time.perf_counter()
        await asyncio.wait_for(stream.aclose(), 2)
        assert "stuck" in engine.closed  # engine generator closed before aclose returned
        first = await (await svc.open_chat(chat("next"))).__anext__()
        assert first.text == "next:0"
        elapsed = time.perf_counter() - t0
        assert [d async for d in stream] == []  # closed stream stays closed
        return elapsed

    try:
        elapsed = asyncio.run(main())
    finally:
        svc.close()
    assert elapsed < 0.2
    assert engine.max_active == 1


def test_dropping_a_stream_without_aclose_cancels_generation(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path, stream_buffer=2)
    reg.install(write_soul(tmp_path / "e.soul", salt="e"), name="leaky")
    engine.modes["leaky"] = "endless"

    async def main() -> None:
        stream = await svc.open_chat(chat("leaky"))
        del stream
        gc.collect()
        assert await asyncio.wait_for(collect(svc, "base"), 2) == ["base:0", "base:1", "base:2", ""]

    try:
        asyncio.run(main())
    finally:
        svc.close()
    assert engine.closed[0] == "leaky"


def test_errors_before_the_first_delta_raise_from_open_chat(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path)
    reg.install(write_soul(tmp_path / "f.soul", salt="f"), name="oom")
    reg.install(write_soul(tmp_path / "g.soul", salt="g"), name="flaky")
    engine.modes["oom"] = "fail-first"
    engine.modes["flaky"] = "fail-after-one"

    async def main() -> None:
        with pytest.raises(ImprintError) as err:
            await svc.open_chat(chat("nobody"))
        assert err.value.code == "unknown_soul"
        with pytest.raises(ImprintError) as err:
            await svc.open_chat(chat("oom"))
        assert err.value.code == "insufficient_memory"

        stream = await svc.open_chat(chat("flaky"))
        assert (await stream.__anext__()).text == "partial"
        with pytest.raises(ImprintError) as err:
            await stream.__anext__()
        assert err.value.code == "engine_unavailable"
        assert [d async for d in stream] == []

    try:
        asyncio.run(main())
    finally:
        svc.close()


def test_full_queue_rejects_with_429_and_persists_nothing(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path, max_pending=4)

    async def main() -> None:
        with hold_owner(svc):
            jobs = [await svc.submit_compile(compile_spec(f"soul{i}")) for i in range(4)]
            for attempt in (
                lambda: svc.submit_compile(compile_spec("overflow")),
                lambda: svc.open_chat(chat("base")),
                lambda: svc.generate_card("base"),
            ):
                with pytest.raises(ImprintError) as err:
                    await attempt()
                assert err.value.code == "queue_full" and err.value.status_code == 429
            with pytest.raises(ImprintError) as err:
                svc.call(lambda: None)
            assert err.value.code == "queue_full"
            assert sorted(j.id for j in svc.list_jobs()) == sorted(j.id for j in jobs)
        await idle(svc)
        assert {j.state for j in svc.list_jobs()} == {"succeeded"}

    try:
        asyncio.run(main())
    finally:
        svc.close()
    assert engine.max_active == 1


def test_compile_success_failure_and_upfront_validation(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path)

    async def main() -> None:
        job = await svc.submit_compile(compile_spec("wenna"))
        assert job.state == "queued"
        await idle(svc)
        done = svc.get_job(job.id)
        art = reg.get("wenna")
        assert done.state == "succeeded" and done.result_digest == art.digest
        assert list(reg.staging_dir.iterdir()) == []

        with pytest.raises(ImprintError) as err:
            await svc.submit_compile(compile_spec("wenna"))
        assert err.value.code == "name_conflict"
        with pytest.raises(ImprintError) as err:
            await svc.submit_compile(CompileSpec(name="x", base=BaseRef("org/other", "")))
        assert err.value.code == "incompatible_base"
        with pytest.raises(ImprintError) as err:
            await svc.submit_compile(compile_spec("base"))
        assert err.value.code == "invalid_selector"

        replaced = await svc.submit_compile(
            CompileSpec(name="wenna", base=BASE, teacher_prompt="v2", replace=True)
        )
        await idle(svc)
        assert svc.get_job(replaced.id).state == "succeeded"
        assert reg.get("wenna").digest != art.digest

        engine.compile_error = make_error("invalid_tensor", "NaN in adapter")
        bad = await svc.submit_compile(compile_spec("broken"))
        await idle(svc)
        failed = svc.get_job(bad.id)
        assert (failed.state, failed.error_code) == ("failed", "invalid_tensor")
        assert failed.result_digest is None
        with pytest.raises(ImprintError):
            reg.get("broken")

        engine.compile_error = RuntimeError("kaboom")
        boom = await svc.submit_compile(compile_spec("boom"))
        await idle(svc)
        assert svc.get_job(boom.id).error_code == "internal_error"

        with pytest.raises(ImprintError) as err:
            svc.get_job("missing")
        assert err.value.code == "unknown_job" and err.value.status_code == 404
        assert [j.id for j in svc.list_jobs()][0] in {boom.id, bad.id}

    try:
        asyncio.run(main())
    finally:
        svc.close()


def test_cancelling_queued_and_running_compiles_publishes_no_alias(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path)
    engine.compile_gate = threading.Event()

    async def main() -> None:
        running = await svc.submit_compile(compile_spec("running"))
        assert await asyncio.to_thread(engine.compile_started.wait, 2)
        queued = await svc.submit_compile(compile_spec("queued"))

        assert (await svc.cancel_job(queued.id)).state == "cancelled"
        # The engine ignores the cancel flag and still returns a finished cartridge.
        cancelled = await svc.cancel_job(running.id)
        assert (cancelled.state, cancelled.error_code) == ("cancelled", "cancelled")
        engine.compile_gate.set()
        await idle(svc)

        assert svc.get_job(running.id).state == "cancelled"
        assert svc.get_job(queued.id).state == "cancelled"
        assert reg.store.list_souls() == []
        assert not reg.objects_dir.exists() or list(reg.objects_dir.iterdir()) == []
        assert list(reg.staging_dir.iterdir()) == []
        assert [e for e in engine.log if e.startswith("start:")] == ["start:compile:running"]
        # Cancelling a finished job is a no-op.
        assert (await svc.cancel_job(running.id)).state == "cancelled"
        with pytest.raises(ImprintError) as err:
            await svc.cancel_job("missing")
        assert err.value.code == "unknown_job"

        # Cancelled through the database only (e.g. by another process): the in-process
        # cancel flag never fires, so the install transaction itself must refuse to publish.
        engine.compile_started.clear()
        engine.compile_gate = threading.Event()
        remote = await svc.submit_compile(compile_spec("remote"))
        assert await asyncio.to_thread(engine.compile_started.wait, 2)
        reg.store.transition_compile_job(remote.id, expected="running", state="cancelled")
        engine.compile_gate.set()
        await idle(svc)
        assert svc.get_job(remote.id).state == "cancelled"
        assert reg.store.list_souls() == []
        assert not reg.objects_dir.exists() or list(reg.objects_dir.iterdir()) == []

    try:
        asyncio.run(main())
    finally:
        svc.close()


def test_call_and_generate_card_run_on_the_owner_thread(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path)
    reg.install(write_soul(tmp_path / "c.soul", salt="c"), name="carded")

    try:
        owner = svc.call(threading.get_ident)
        assert owner != threading.get_ident()
        assert svc.call(lambda: svc.call(threading.get_ident)) == owner  # nested call runs inline
        with pytest.raises(ZeroDivisionError):
            svc.call(lambda: 1 / 0)
        assert asyncio.run(svc.generate_card("carded")) == "card:1"
        assert engine.threads == {owner}
    finally:
        svc.close()


def test_close_fails_pending_work_and_interrupts_running_ops(tmp_path: Path) -> None:
    svc, engine, reg = make_service(tmp_path, use_metal_lock=True)
    reg.install(write_soul(tmp_path / "e.soul", salt="e"), name="forever")
    engine.modes["forever"] = "endless"
    call_errors: list[BaseException] = []

    def pending_call() -> None:
        try:
            svc.call(lambda: None)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            call_errors.append(exc)

    async def main() -> None:
        stream = await svc.open_chat(chat("forever"))
        assert (await stream.__anext__()).text == "x"
        waiting_chat = asyncio.create_task(svc.open_chat(chat("base")))
        job = await svc.submit_compile(compile_spec("pending"))
        caller = threading.Thread(target=pending_call)
        caller.start()
        await asyncio.sleep(0.05)

        await asyncio.to_thread(svc.close)

        with pytest.raises(ImprintError) as err:
            await waiting_chat
        assert err.value.code == "engine_unavailable"
        with pytest.raises(ImprintError) as err:
            async for _ in stream:
                pass
        assert err.value.code == "engine_unavailable"
        caller.join(2)
        assert len(call_errors) == 1 and isinstance(call_errors[0], ImprintError)
        assert call_errors[0].code == "engine_unavailable"
        interrupted = svc.get_job(job.id)
        assert (interrupted.state, interrupted.error_code) == ("interrupted", "interrupted")
        assert reg.store.list_souls() == [("forever", reg.store.get_soul("forever"))]

        for attempt in (
            lambda: svc.open_chat(chat("base")),
            lambda: svc.submit_compile(compile_spec("late")),
        ):
            with pytest.raises(ImprintError) as err:
                await attempt()
            assert err.value.code == "engine_unavailable" and err.value.status_code == 503

    asyncio.run(main())
    assert "forever" in engine.closed
    assert not any(t.name == "imprint-model-owner" and t.is_alive() for t in threading.enumerate())
    svc.close()  # idempotent
    with pytest.raises(ImprintError):
        svc.start()


def test_custom_data_dir_and_exclusive_metal_lock(tmp_path: Path) -> None:
    data_dir = tmp_path / "custom root" / "imprint-data"
    svc, _, reg = make_service(tmp_path, data_dir=data_dir, use_metal_lock=True)
    try:
        art = reg.install(write_soul(tmp_path / "w.soul", salt="w"), name="wenna")
        assert art.path.parent == data_dir / "cartridges" / "objects"
        assert (data_dir / METAL_LOCK_NAME).is_file()

        rival = ModelService(FakeEngine(), reg, use_metal_lock=True)  # type: ignore[arg-type]
        with pytest.raises(ImprintError) as err:
            rival.start()
        assert err.value.code == "engine_unavailable"

        # A mock-mode service skips the lock entirely.
        mock = ModelService(FakeEngine(), reg)  # type: ignore[arg-type]
        mock.start()
        mock.close()
    finally:
        svc.close()

    successor = ModelService(FakeEngine(), reg, use_metal_lock=True)  # type: ignore[arg-type]
    successor.start()
    successor.close()
