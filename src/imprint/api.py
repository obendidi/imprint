"""FastAPI backend serving the Imprint API and local workbench UI."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from imprint.config import Settings
from imprint.contracts import Artifact, ImprintError, Job, validate_soul_name
from imprint.corpus import FOUNDER_VOICE_PROFILE, synthesize_onboarding_profile
from imprint.engine import (
    BaseImprintEngine,
    MLXImprintEngine,
    MockImprintEngine,
    has_real_imprint_data,
    load_benchmark_report,
    load_platonic_benchmark_report,
    resolve_base_revision,
)
from imprint.server_openai import openai_router
from imprint.soul_hub import HubUnavailable
from imprint.storage import ImprintStore

STATIC_DIR = Path(__file__).parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[2]
_MAX_UPLOAD_SOUL_BYTES = 64 * 1024 * 1024


def _serialize_artifact(
    name: str,
    art: Artifact,
    *,
    active_model_id: str = "",
    active_revision: str = "",
    include_card: bool = False,
) -> dict[str, Any]:
    size_bytes = art.path.stat().st_size if art.path.is_file() else 0
    compatible = art.base.model_id == active_model_id and (
        not active_revision or art.base.revision == active_revision
    )
    portal_info: dict[str, Any] | None = None
    if art.portal is not None:
        proj_set = set(art.portal.proj_names)
        portal_info = {
            "first_layer": art.portal.first_layer,
            "num_layers": art.portal.num_layers,
            "rank": art.portal.rank,
            "alpha": art.portal.alpha,
            "latent_dim": art.portal.latent_dim,
            "router_enabled": art.portal.router_enabled,
            "proj_names": list(art.portal.proj_names),
            "slot_count": len(art.portal.slots),
            "has_attention": bool(proj_set - {"gate_proj", "up_proj", "down_proj"}),
        }
    out: dict[str, Any] = {
        "name": name,
        "digest": art.digest,
        "payload_kind": art.payload_kind,
        "base_model": art.base.model_id,
        "revision": art.base.revision,
        "compatible": compatible,
        "size_bytes": size_bytes,
        "has_card": art.has_card,
        "portal": portal_info,
    }
    if include_card:
        card_md = ""
        if art.has_card:
            try:
                from imprint.cartridge import read_card

                card_md = read_card(art.path) or ""
            except Exception:
                card_md = ""
        out["card_md"] = card_md
    return out


def _serialize_job(job: Job) -> dict[str, Any]:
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


def _app_version() -> str:
    try:
        return pkg_version("imprint")
    except PackageNotFoundError:
        return "0.4.0"


def _build_chat_history(
    messages: list[dict[str, Any]], *, arm: str, max_messages: int = 12
) -> list[dict[str, str]]:
    """Build bounded multi-turn history for either the `base` or `imprinted` arm."""
    turns: list[dict[str, str]] = []
    for m in messages[-max_messages:]:
        role = m.get("role")
        if role == "user":
            content = str(m.get("content") or "")
        elif role == "assistant":
            key = "base_content" if arm == "base" else "imprinted_content"
            content = str(m.get(key) or m.get("content") or "")
        else:
            continue
        if content:
            turns.append({"role": role, "content": content})
    return turns


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    compare_ab: bool = True
    use_imprint: bool = True
    use_ledger: bool = True
    max_tokens: int = Field(default=220, ge=16, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


class FactCreate(BaseModel):
    category: str = "project"
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class CorrectionCreate(BaseModel):
    prompt: str = Field(..., min_length=1)
    base_response: str = ""
    preferred_response: str = Field(..., min_length=1)
    note: str = ""


class ConsolidateRequest(BaseModel):
    mode: str = Field(default="source", pattern="^(source|z_only|port)$")
    steps: int = Field(default=32, ge=2, le=120)
    lr: float = Field(default=4e-4, gt=0.0, le=5e-2)
    kl_weight: float = Field(default=0.3, ge=0.0, le=2.0)


class OnboardingSynthesizeRequest(BaseModel):
    display_name: str = "My Imprint"
    decision_style: str = ""
    formatting_rules: str = ""
    pet_peeves: str = ""
    sample_messages: list[str] = Field(default_factory=list)
    include_founder_pack: bool = False


class OnboardingRequest(BaseModel):
    display_name: str = "My Imprint"
    summary: str = ""
    voice_traits: list[str] = Field(default_factory=list)
    sample_pairs: list[CorrectionCreate] = Field(default_factory=list)
    run_consolidation: bool = False
    steps: int = Field(default=32, ge=2, le=120)


class PortRequest(BaseModel):
    target_model_id: str = Field(..., min_length=3)
    steps: int = Field(default=0, ge=0, le=80)


class ColdStartRequest(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=4)


class RouterBiasRequest(BaseModel):
    enabled: bool


class ProfileUpdate(BaseModel):
    system_prompt: str = Field(..., min_length=1, max_length=2000)


def create_app(
    settings: Settings | None = None,
    *,
    engine: BaseImprintEngine | None = None,
    store: ImprintStore | None = None,
    service: Any = None,
    registry: Any = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    if engine is None and store is None and cfg.engine_mode == "mock" and has_real_imprint_data(cfg.data_dir):
        cfg = replace(cfg, data_dir=cfg.data_dir / "preview")
    db = store or ImprintStore(cfg.data_dir / "imprint.db")
    eng: BaseImprintEngine
    if engine is not None:
        eng = engine
    elif cfg.engine_mode == "mock":
        eng = MockImprintEngine(cfg, db)
    else:
        eng = MLXImprintEngine(cfg, db)

    reg = registry
    svc = service
    if reg is None:
        try:
            from imprint.registry import SoulRegistry

            reg = SoulRegistry(db, cfg.data_dir)
        except ImportError:
            reg = None
    if svc is None and reg is not None:
        try:
            from imprint.service import ModelService

            svc = ModelService(eng, reg, use_metal_lock=(cfg.engine_mode == "mlx"))
        except ImportError:
            svc = None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if svc is not None and hasattr(svc, "start"):
            svc.start()
        try:
            yield
        finally:
            if svc is not None and hasattr(svc, "close"):
                svc.close()

    app = FastAPI(title="Imprint", version=_app_version(), lifespan=_lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.settings = cfg
    app.state.store = db
    app.state.engine = eng
    app.state.registry = reg
    app.state.service = svc
    if svc is not None and reg is not None:
        app.include_router(openai_router(svc, reg))

    def _on_owner(fn: Any) -> Any:
        """Serialize engine calls on ModelService's single owner thread whenever active."""
        if svc is not None and getattr(svc, "_started", False) and not getattr(svc, "_closed", False):
            return svc.call(fn)
        return fn()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return eng.status()

    @app.patch("/api/profile")
    def update_profile(req: ProfileUpdate) -> dict[str, Any]:
        system_prompt = req.system_prompt.strip()
        if not system_prompt:
            raise HTTPException(status_code=422, detail="system_prompt must not be blank")
        return {"profile": db.update_profile(system_prompt=system_prompt)}

    @app.get("/api/messages")
    def list_messages() -> dict[str, Any]:
        return {"messages": db.list_messages(limit=60)}

    @app.delete("/api/messages")
    def clear_messages() -> dict[str, Any]:
        db.clear_messages()
        return {"cleared": True}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        facts = db.retrieve_facts(req.message, top_k=3) if req.use_ledger else []
        fact_ids = [f.id for f in facts]
        prior_messages = db.list_messages(limit=24)
        base_history = _build_chat_history(prior_messages, arm="base")
        imp_history = _build_chat_history(prior_messages, arm="imprinted")

        try:
            if req.compare_ab:
                base_res, imp_res = _on_owner(
                    lambda: (
                        eng.generate(
                            req.message,
                            facts,
                            use_imprint=False,
                            max_tokens=req.max_tokens,
                            temperature=req.temperature,
                            history=base_history,
                        ),
                        eng.generate(
                            req.message,
                            facts,
                            use_imprint=True,
                            max_tokens=req.max_tokens,
                            temperature=req.temperature,
                            history=imp_history,
                        ),
                    )
                )
                metrics = {"base": asdict(base_res), "imprinted": asdict(imp_res)}
                db.add_message(role="user", content=req.message, retrieved_fact_ids=fact_ids)
                msg_id = db.add_message(
                    role="assistant",
                    content=imp_res.text,
                    base_content=base_res.text,
                    imprinted_content=imp_res.text,
                    retrieved_fact_ids=fact_ids,
                    metrics=metrics,
                )
                return {
                    "id": msg_id,
                    "compare_ab": True,
                    "base": asdict(base_res),
                    "imprinted": asdict(imp_res),
                    "retrieved_facts": [asdict(f) for f in facts],
                }

            res = _on_owner(
                lambda: eng.generate(
                    req.message,
                    facts,
                    use_imprint=req.use_imprint,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    history=imp_history if req.use_imprint else base_history,
                )
            )
            key = "imprinted" if req.use_imprint else "base"
            db.add_message(role="user", content=req.message, retrieved_fact_ids=fact_ids)
            msg_id = db.add_message(
                role="assistant",
                content=res.text,
                base_content=res.text if not req.use_imprint else None,
                imprinted_content=res.text if req.use_imprint else None,
                retrieved_fact_ids=fact_ids,
                metrics={key: asdict(res)},
            )
            return {
                "id": msg_id,
                "compare_ab": False,
                key: asdict(res),
                "retrieved_facts": [asdict(f) for f in facts],
            }
        except HubUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/facts")
    def list_facts() -> dict[str, Any]:
        return {"facts": [asdict(f) for f in db.list_facts()]}

    @app.post("/api/facts")
    def add_fact(req: FactCreate) -> dict[str, Any]:
        item = db.add_fact(category=req.category, title=req.title, content=req.content)
        return {"fact": asdict(item)}

    @app.delete("/api/facts/{fact_id}")
    def delete_fact(fact_id: int) -> dict[str, Any]:
        deleted = db.delete_fact(fact_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Fact not found")
        return {"deleted": True, "id": fact_id}

    @app.get("/api/corrections")
    def list_corrections() -> dict[str, Any]:
        return {"corrections": [asdict(c) for c in db.list_corrections()]}

    @app.post("/api/corrections")
    def add_correction(req: CorrectionCreate) -> dict[str, Any]:
        item = db.add_correction(
            prompt=req.prompt,
            base_response=req.base_response,
            preferred_response=req.preferred_response,
            note=req.note,
        )
        return {"correction": asdict(item)}

    @app.delete("/api/corrections/{correction_id}")
    def delete_correction(correction_id: int) -> dict[str, Any]:
        if not db.delete_correction(correction_id):
            raise HTTPException(status_code=404, detail="Correction not found")
        return {"deleted": True, "id": correction_id}

    @app.get("/api/consolidations")
    def list_consolidations() -> dict[str, Any]:
        return {"runs": db.list_consolidations()}

    @app.post("/api/consolidate")
    def consolidate(req: ConsolidateRequest) -> dict[str, Any]:
        try:
            return _on_owner(
                lambda: eng.consolidate(
                    mode=req.mode, steps=req.steps, lr=req.lr, kl_weight=req.kl_weight
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/presets/founder")
    def founder_preset() -> dict[str, Any]:
        return {
            "profile": FOUNDER_VOICE_PROFILE,
            "defaults": {
                "display_name": FOUNDER_VOICE_PROFILE["display_name"],
                "decision_style": "Lead with the concrete recommendation on line 1; skip pleasantries and fence-sitting.",
                "formatting_rules": "Use 2-3 short `- ` bullets with concrete numbers; always end with `Next step: <action>`.",
                "pet_peeves": "Certainly!, Great question!, vague adjectives (significantly, seamlessly, simply), emoji piles.",
            },
        }

    @app.post("/api/onboarding/synthesize")
    def onboarding_synthesize(req: OnboardingSynthesizeRequest) -> dict[str, Any]:
        return synthesize_onboarding_profile(
            display_name=req.display_name,
            decision_style=req.decision_style,
            formatting_rules=req.formatting_rules,
            pet_peeves=req.pet_peeves,
            sample_messages=req.sample_messages,
            include_founder_pack=req.include_founder_pack,
        )

    @app.post("/api/onboarding")
    @app.post("/api/onboarding/imprint")
    def onboarding(req: OnboardingRequest) -> dict[str, Any]:
        profile = db.update_profile(
            display_name=req.display_name,
            summary=req.summary,
            voice_traits=req.voice_traits,
        )
        existing = {c.preferred_response for c in db.list_corrections()}
        added = []
        for pair in req.sample_pairs:
            if pair.preferred_response.strip() in existing:
                continue
            item = db.add_correction(
                prompt=pair.prompt,
                base_response=pair.base_response,
                preferred_response=pair.preferred_response,
                note=pair.note or req.summary,
            )
            existing.add(item.preferred_response)
            added.append(asdict(item))
        consolidation_result = None
        if req.run_consolidation and db.list_corrections():
            consolidation_result = _on_owner(lambda: eng.consolidate(mode="source", steps=req.steps))
        return {
            "profile": profile,
            "added_corrections": len(added),
            "consolidation": consolidation_result,
        }

    @app.post("/api/port")
    def port_model(req: PortRequest) -> dict[str, Any]:
        try:
            return _on_owner(lambda: eng.port_to_model(req.target_model_id, steps=req.steps))
        except HubUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/router-bias")
    def toggle_router_bias(req: RouterBiasRequest) -> dict[str, Any]:
        return _on_owner(lambda: eng.set_router_bias(req.enabled))

    @app.get("/api/export/soul")
    def export_soul() -> JSONResponse:
        payload = db.export_portable_json()
        payload["soul"] = eng.soul_json()
        payload["status"] = eng.status()
        return JSONResponse(payload)

    @app.post("/api/cold-start")
    def cold_start(req: ColdStartRequest) -> dict[str, Any]:
        """Predict a 1 KB hub soul from up to 4 messages and apply it to the loaded model."""
        try:
            return _on_owner(lambda: eng.cold_start(req.messages))
        except HubUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/benchmarks")
    def benchmarks() -> dict[str, Any]:
        return load_benchmark_report(REPO_ROOT)

    @app.get("/api/platonic/benchmarks")
    def platonic_benchmarks() -> dict[str, Any]:
        return load_platonic_benchmark_report(REPO_ROOT)

    def _active_base_ref() -> tuple[str, str]:
        """Resolve `(model_id, revision)` without triggering a lazy model download."""
        st = eng.status()
        model_id = str(st.get("model_id") or "")
        if not model_id:
            return "", ""
        rev = resolve_base_revision(model_id, allow_fallback=(cfg.engine_mode == "mock")) or ""
        return model_id, rev

    @app.get("/api/souls")
    def list_souls() -> dict[str, Any]:
        if reg is None:
            return {"souls": [], "base_model": "", "revision": ""}
        active_model, active_rev = _active_base_ref()
        items = [
            _serialize_artifact(
                name,
                art,
                active_model_id=active_model,
                active_revision=active_rev,
            )
            for name, art in reg.list_souls()
        ]
        return {"souls": items, "base_model": active_model, "revision": active_rev}

    @app.get("/api/souls/{name}")
    def get_soul(name: str) -> dict[str, Any]:
        if reg is None:
            raise HTTPException(status_code=503, detail="Soul registry unavailable.")
        try:
            art = reg.get(name)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        active_model, active_rev = _active_base_ref()
        return {
            "soul": _serialize_artifact(
                name,
                art,
                active_model_id=active_model,
                active_revision=active_rev,
                include_card=True,
            )
        }

    @app.get("/api/souls/{name}/download")
    def download_soul(name: str) -> FileResponse:
        if reg is None:
            raise HTTPException(status_code=503, detail="Soul registry unavailable.")
        try:
            art = reg.get(name)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return FileResponse(
            art.path,
            media_type="application/octet-stream",
            filename=f"{name}.soul",
        )

    @app.post("/api/souls/install")
    async def install_soul_upload(request: Request, name: str, replace: bool = False) -> dict[str, Any]:
        if reg is None:
            raise HTTPException(status_code=503, detail="Soul registry unavailable.")
        try:
            validate_soul_name(name)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > _MAX_UPLOAD_SOUL_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded .soul archive exceeds the 64 MiB limit.",
                )
            chunks.append(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded .soul file is empty.")

        reg.staging_dir.mkdir(parents=True, exist_ok=True)
        fd, raw_path = tempfile.mkstemp(dir=reg.staging_dir, prefix=".upload-", suffix=".soul")
        tmp_path = Path(raw_path)
        try:
            with os.fdopen(fd, "wb") as fh:
                for chunk in chunks:
                    fh.write(chunk)
            art = reg.install(tmp_path, name=name, replace=replace)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        active_model, active_rev = _active_base_ref()
        return {
            "soul": _serialize_artifact(
                name,
                art,
                active_model_id=active_model,
                active_revision=active_rev,
                include_card=True,
            )
        }

    @app.delete("/api/souls/{name}")
    def remove_soul(name: str) -> dict[str, Any]:
        if reg is None:
            raise HTTPException(status_code=503, detail="Soul registry unavailable.")
        try:
            removed = reg.remove(name)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        if not removed:
            raise HTTPException(status_code=404, detail=f"No soul named {name!r} is installed.")
        return {"deleted": True, "name": name}

    @app.post("/api/souls/{name}/card")
    async def regenerate_soul_card(name: str) -> dict[str, Any]:
        if svc is None or reg is None:
            raise HTTPException(status_code=503, detail="Model service unavailable.")
        try:
            card_md = await svc.generate_card(name)
        except ImprintError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"name": name, "card_md": card_md}

    @app.get("/api/compile/jobs")
    def list_compile_jobs() -> dict[str, Any]:
        jobs = svc.list_jobs() if (svc is not None and hasattr(svc, "list_jobs")) else db.list_compile_jobs()
        return {"jobs": [_serialize_job(j) for j in jobs]}

    return app


def main() -> None:
    cfg = Settings.from_env()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
