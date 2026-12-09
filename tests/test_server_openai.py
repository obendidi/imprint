"""Tests for the OpenAI-compatible multi-soul `/v1` router."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi.testclient import TestClient

from imprint.api import create_app
from imprint.config import Settings
from imprint.contracts import (
    BaseRef,
    ChatSpec,
    CompileSpec,
    Delta,
    ImprintError,
    Job,
    make_error,
    parse_selector,
)


class _FakeRegistry:
    def __init__(self, souls: list[str] | None = None) -> None:
        self._souls = list(souls or ["wenna", "zeke"])

    def list_models(self, *, base: BaseRef) -> tuple[str, ...]:
        return ("base", *self._souls)


class _FakeChatStream:
    def __init__(self, deltas: list[Delta], *, pre_error: ImprintError | None = None) -> None:
        self._deltas = list(deltas)
        self._pre_error = pre_error
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Delta]:
        return self._gen()

    async def _gen(self) -> AsyncIterator[Delta]:
        if self._pre_error is not None:
            raise self._pre_error
        for d in self._deltas:
            yield d

    async def aclose(self) -> None:
        self.closed = True


class _FakeService:
    def __init__(self, registry: _FakeRegistry) -> None:
        self.registry = registry
        self.seen_chats: list[ChatSpec] = []
        self.streams: list[_FakeChatStream] = []
        self.jobs: dict[str, Job] = {}
        self.next_error: ImprintError | None = None
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def base_ref(self) -> BaseRef:
        return BaseRef(model_id="mlx-community/Qwen3.6-35B-A3B-4bit", revision="a" * 40)

    async def open_chat(self, req: ChatSpec) -> _FakeChatStream:
        self.seen_chats.append(req)
        terms = parse_selector(req.model)
        for t in terms:
            if t.name not in self.registry._souls:
                raise make_error("unknown_soul", f"Unknown soul {t.name!r}")
        if self.next_error is not None:
            err = self.next_error
            self.next_error = None
            stream = _FakeChatStream([], pre_error=err)
            self.streams.append(stream)
            return stream
        # Final delta carries text AND finish_reason to verify MLX-LM final-text forwarding
        tag = req.model if req.model != "base" else "base"
        deltas = [
            Delta(text=f"[{tag}] ", prompt_tokens=12, completion_tokens=1),
            Delta(text="trimmed wick.", prompt_tokens=12, completion_tokens=3, finish_reason="stop"),
        ]
        stream = _FakeChatStream(deltas)
        self.streams.append(stream)
        return stream

    async def submit_compile(self, req: CompileSpec) -> Job:
        jid = f"job-{uuid.uuid4().hex[:8]}"
        now = int(time.time())
        job = Job(
            id=jid,
            name=req.name,
            base_model=req.base.model_id,
            revision=req.base.revision,
            state="queued",
            created_at=now,
            updated_at=now,
        )
        self.jobs[jid] = job
        return job

    def get_job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise make_error("unknown_job", f"Unknown job {job_id!r}")
        return self.jobs[job_id]

    async def cancel_job(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        updated = Job(
            id=job.id,
            name=job.name,
            base_model=job.base_model,
            revision=job.revision,
            state="cancelled",
            created_at=job.created_at,
            updated_at=int(time.time()),
        )
        self.jobs[job_id] = updated
        return updated


def _make_client(tmp_path: Path) -> tuple[TestClient, _FakeService]:
    cfg = Settings(data_dir=tmp_path / "data", engine_mode="mock")
    reg = _FakeRegistry(["wenna", "zeke"])
    svc = _FakeService(reg)
    app = create_app(cfg, service=svc, registry=reg)
    return TestClient(app), svc


def test_v1_models_and_nonstreaming_chat_with_developer_and_multipart(tmp_path: Path) -> None:
    client, svc = _make_client(tmp_path)
    with client:
        assert svc.started is True
        # Seed a workbench message and fact to prove /v1 never leaks them
        client.post("/api/facts", json={"category": "secret", "title": "Code", "content": "ALPHA-999"})
        client.post("/api/chat", json={"message": "Workbench turn", "compare_ab": False})

        models = client.get("/v1/models").json()
        assert models["object"] == "list"
        ids = [m["id"] for m in models["data"]]
        assert ids == ["base", "wenna", "zeke"]

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "wenna@0.75+zeke:0.25",
                "messages": [
                    {"role": "developer", "content": "Keep it short."},
                    {"role": "user", "content": [{"type": "text", "text": "Look at the phones."}]},
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "wenna@0.75+zeke:0.25"
        assert body["choices"][0]["message"]["content"] == "[wenna@0.75+zeke:0.25] trimmed wick."
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        assert svc.streams[-1].closed is True

        # Verify developer -> system mapping, default temp 0.7, and ZERO workbench history leakage
        spec = svc.seen_chats[-1]
        assert spec.temperature == 0.7
        assert spec.messages == (("system", "Keep it short."), ("user", "Look at the phones."))

        # X-Imprint-Soul header overrides model field
        hdr_resp = client.post(
            "/v1/chat/completions",
            headers={"X-Imprint-Soul": "zeke"},
            json={"model": "base", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert hdr_resp.status_code == 200
        assert hdr_resp.json()["model"] == "zeke"
        assert "[zeke]" in hdr_resp.json()["choices"][0]["message"]["content"]
    assert svc.closed is True


def test_v1_streaming_sse_forwards_final_text_usage_and_errors(tmp_path: Path) -> None:
    client, svc = _make_client(tmp_path)
    with client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "wenna",
                "messages": [{"role": "user", "content": "Phones?"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            raw_lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]

        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[len("data: ") :]) for ln in raw_lines[:-1]]
        # Same id across all chunks
        assert len({c["id"] for c in chunks}) == 1
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert content == "[wenna] trimmed wick."
        finish_chunks = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"] == "stop"]
        assert len(finish_chunks) == 1
        assert chunks[-1]["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        assert svc.streams[-1].closed is True

        # Pre-stream errors return exact HTTP status codes (not 200 SSE!)
        assert client.post(
            "/v1/chat/completions",
            json={"model": "unknown_voice", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ).status_code == 404

        assert client.post(
            "/v1/chat/completions",
            json={"model": "wenna@9.9", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ).status_code == 400

        svc.next_error = make_error("queue_full", "busy")
        err_resp = client.post(
            "/v1/chat/completions",
            json={"model": "wenna", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert err_resp.status_code == 429
        assert err_resp.json()["error"]["code"] == "queue_full"
        assert svc.streams[-1].closed is True

        # Invalid message payloads return top-level OpenAI error envelope (not wrapped in detail)
        bad_role = client.post(
            "/v1/chat/completions",
            json={"model": "base", "messages": [{"role": "tool", "content": "x"}]},
        )
        assert bad_role.status_code == 400
        assert bad_role.json()["error"]["code"] == "invalid_request"


def test_v1_compile_job_lifecycle(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        r = client.post(
            "/v1/compile",
            json={"name": "wenna", "examples": [["hi", "Trim the wick."]], "steps": 8},
        )
        assert r.status_code == 202
        jid = r.json()["id"]
        assert r.json()["state"] == "queued"

        g = client.get(f"/v1/compile/{jid}")
        assert g.status_code == 200
        assert g.json()["id"] == jid

        d = client.delete(f"/v1/compile/{jid}")
        assert d.status_code == 200
        assert d.json()["state"] == "cancelled"

        assert client.get("/v1/compile/missing-id").status_code == 404
