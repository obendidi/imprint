"""OpenAI-compatible multi-soul HTTP router (`/v1/models`, `/v1/chat/completions`, `/v1/compile`)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from imprint.contracts import ChatSpec, CompileSpec, Delta, ImprintError, Job, validate_soul_name


def _extract_content_text(content: Any) -> str:
    """Extract plain text from string or OpenAI multipart list-of-parts content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
            else:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "code": "invalid_request",
                            "message": f"Unsupported content part: {item!r}",
                        }
                    },
                )
        return "".join(parts)
    raise HTTPException(
        status_code=400,
        detail={
            "error": {
                "code": "invalid_request",
                "message": "Message content must be a string or list of text parts.",
            }
        },
    )


def _normalize_messages(raw_messages: list[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
    if not raw_messages:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_request", "message": "messages must not be empty."}},
        )
    allowed = {"system", "developer", "user", "assistant"}
    out: list[tuple[str, str]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "invalid_request",
                        "message": f"Message {idx} must contain 'role' and 'content'.",
                    }
                },
            )
        role = str(msg["role"]).strip().lower()
        if role not in allowed:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "invalid_request",
                        "message": f"Unsupported message role {role!r}.",
                    }
                },
            )
        if role == "developer":
            role = "system"
        text = _extract_content_text(msg["content"])
        out.append((role, text))
    if out[-1][0] != "user":
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "invalid_request",
                    "message": "The final message must have role 'user'.",
                }
            },
        )
    return tuple(out)


class StreamOptions(BaseModel):
    include_usage: bool = False


class OpenAIChatRequest(BaseModel):
    model: str = Field(default="base", min_length=1)
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = Field(default=1, ge=1, le=1)


class CompileJobRequest(BaseModel):
    name: str = Field(..., min_length=1)
    examples: list[tuple[str, str]] = Field(default_factory=list)
    teacher_prompt: str = ""
    steps: int = Field(default=32, ge=2, le=576)
    lr: float = Field(default=4e-4, gt=0.0, le=5e-2)
    kl_weight: float = Field(default=0.3, ge=0.0, le=2.0)
    recipe: str = Field(default="fast", pattern="^(fast|deep)$")
    include_card: bool = True
    replace: bool = False


def _job_to_dict(job: Job) -> dict[str, Any]:
    return {
        "id": job.id,
        "name": job.name,
        "base_model": job.base_model,
        "revision": job.revision,
        "state": job.state,
        "result_digest": job.result_digest,
        "error_code": job.error_code,
        "error_detail": job.error_detail,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def _error_response(exc: ImprintError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})


def openai_router(service: Any, registry: Any) -> APIRouter:
    """Build the `/v1` FastAPI router backed by `ModelService` and `SoulRegistry`."""
    router = APIRouter(prefix="/v1", tags=["openai"])

    @router.get("/models")
    def list_models() -> dict[str, Any]:
        base = service.base_ref()
        names = registry.list_models(base=base)
        created = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": created,
                    "owned_by": "imprint",
                }
                for name in names
            ],
        }

    @router.post("/chat/completions")
    async def chat_completions(
        req: OpenAIChatRequest,
        x_imprint_soul: str | None = Header(default=None, alias="X-Imprint-Soul"),
    ) -> Any:
        messages = _normalize_messages(req.messages)
        selector = x_imprint_soul.strip() if (x_imprint_soul and x_imprint_soul.strip()) else req.model
        include_usage = bool(req.stream_options.include_usage) if req.stream_options else False
        spec = ChatSpec(
            model=selector,
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            repetition_penalty=req.repetition_penalty,
            stream=req.stream,
            include_usage=include_usage,
        )

        try:
            chat_stream = await service.open_chat(spec)
        except ImprintError as exc:
            return _error_response(exc)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.stream:
            text_parts: list[str] = []
            prompt_tokens = 0
            completion_tokens = 0
            finish_reason = "stop"
            try:
                async for delta in chat_stream:
                    if delta.text:
                        text_parts.append(delta.text)
                    if delta.prompt_tokens:
                        prompt_tokens = delta.prompt_tokens
                    if delta.completion_tokens:
                        completion_tokens = delta.completion_tokens
                    if delta.finish_reason is not None:
                        finish_reason = delta.finish_reason
            except ImprintError as exc:
                return _error_response(exc)
            finally:
                await chat_stream.aclose()

            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": selector,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(text_parts)},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        # Streaming SSE: obtain the first event before committing HTTP 200 headers so
        # pre-stream errors (incompatible_base, unknown_soul, queue_full, etc.) return HTTP errors.
        aiter = chat_stream.__aiter__()
        first_delta: Delta | None = None
        try:
            first_delta = await aiter.__anext__()
        except StopAsyncIteration:
            await chat_stream.aclose()
            first_delta = Delta(text="", finish_reason="stop")
        except ImprintError as exc:
            await chat_stream.aclose()
            return _error_response(exc)
        except Exception as exc:
            await chat_stream.aclose()
            return JSONResponse(
                status_code=500,
                content={"error": {"code": "engine_unavailable", "message": str(exc)}},
            )

        def _chunk_sse(delta_payload: dict[str, Any], finish: str | None = None, usage: dict[str, int] | None = None) -> str:
            payload: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": selector,
                "choices": [{"index": 0, "delta": delta_payload, "finish_reason": finish}],
            }
            if usage is not None:
                payload["usage"] = usage
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def _sse_gen() -> AsyncIterator[str]:
            prompt_tokens = 0
            completion_tokens = 0
            finish_reason: str | None = None
            failed = False
            try:
                yield _chunk_sse({"role": "assistant"})

                def _emit_delta_events(d: Delta) -> list[str]:
                    nonlocal prompt_tokens, completion_tokens, finish_reason
                    events: list[str] = []
                    if d.prompt_tokens:
                        prompt_tokens = d.prompt_tokens
                    if d.completion_tokens:
                        completion_tokens = d.completion_tokens
                    if d.text:
                        events.append(_chunk_sse({"content": d.text}))
                    if d.finish_reason is not None:
                        finish_reason = d.finish_reason
                    return events

                if first_delta is not None:
                    for ev in _emit_delta_events(first_delta):
                        yield ev

                if finish_reason is None:
                    async for d in aiter:
                        for ev in _emit_delta_events(d):
                            yield ev
                        if finish_reason is not None:
                            break

                yield _chunk_sse({}, finish=finish_reason or "stop")
                if include_usage:
                    usage_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": selector,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
                    yield f"data: {json.dumps(usage_payload, ensure_ascii=False)}\n\n"
            except ImprintError as exc:
                failed = True
                yield f"data: {json.dumps({'error': exc.to_dict()}, ensure_ascii=False)}\n\n"
            except Exception as exc:
                failed = True
                err = {"code": "engine_unavailable", "message": str(exc)}
                yield f"data: {json.dumps({'error': err}, ensure_ascii=False)}\n\n"
            finally:
                await chat_stream.aclose()
            if failed or True:
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/compile", status_code=202)
    async def submit_compile(req: CompileJobRequest) -> Any:
        try:
            validate_soul_name(req.name)
            if not req.examples and not req.teacher_prompt.strip():
                raise ImprintError(
                    "invalid_request",
                    "Provide at least one example reply or a teacher_prompt.",
                    status_code=400,
                )
            spec = CompileSpec(
                name=req.name,
                base=service.base_ref(),
                examples=tuple((str(p), str(r)) for p, r in req.examples),
                teacher_prompt=req.teacher_prompt,
                steps=req.steps,
                lr=req.lr,
                kl_weight=req.kl_weight,
                recipe=req.recipe,
                include_card=req.include_card,
                replace=req.replace,
            )
            job = await service.submit_compile(spec)
        except ImprintError as exc:
            return _error_response(exc)
        return JSONResponse(status_code=202, content=_job_to_dict(job))

    @router.get("/compile/{job_id}")
    def get_compile_job(job_id: str) -> Any:
        try:
            job = service.get_job(job_id)
        except ImprintError as exc:
            return _error_response(exc)
        return _job_to_dict(job)

    @router.delete("/compile/{job_id}")
    async def cancel_compile_job(job_id: str) -> Any:
        try:
            job = await service.cancel_job(job_id)
        except ImprintError as exc:
            return _error_response(exc)
        return _job_to_dict(job)

    return router
