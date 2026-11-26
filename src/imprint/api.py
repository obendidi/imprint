"""FastAPI backend serving the Imprint API and local workbench UI."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from imprint.config import Settings
from imprint.engine import (
    BaseImprintEngine,
    MLXImprintEngine,
    MockImprintEngine,
    load_benchmark_report,
)
from imprint.storage import ImprintStore

STATIC_DIR = Path(__file__).parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[2]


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
    steps: int = Field(default=16, ge=2, le=120)
    lr: float = Field(default=2e-3, gt=0.0, le=5e-2)
    kl_weight: float = Field(default=0.08, ge=0.0, le=2.0)


class OnboardingRequest(BaseModel):
    display_name: str = "My Imprint"
    summary: str = ""
    voice_traits: list[str] = Field(default_factory=list)
    sample_pairs: list[CorrectionCreate] = Field(default_factory=list)
    run_consolidation: bool = False


class PortRequest(BaseModel):
    target_model_id: str = Field(..., min_length=3)
    steps: int = Field(default=12, ge=2, le=80)


class RouterBiasRequest(BaseModel):
    enabled: bool


def create_app(
    settings: Settings | None = None,
    *,
    engine: BaseImprintEngine | None = None,
    store: ImprintStore | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    db = store or ImprintStore(cfg.data_dir / "imprint.db")
    eng: BaseImprintEngine
    if engine is not None:
        eng = engine
    elif cfg.engine_mode == "mock":
        eng = MockImprintEngine(cfg, db)
    else:
        eng = MLXImprintEngine(cfg, db)

    app = FastAPI(title="Imprint", version="0.1.0")
    app.state.settings = cfg
    app.state.store = db
    app.state.engine = eng

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return eng.status()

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
        db.add_message(role="user", content=req.message, retrieved_fact_ids=fact_ids)

        try:
            if req.compare_ab:
                base_res = eng.generate(
                    req.message,
                    facts,
                    use_imprint=False,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                imp_res = eng.generate(
                    req.message,
                    facts,
                    use_imprint=True,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                metrics = {"base": asdict(base_res), "imprinted": asdict(imp_res)}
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

            res = eng.generate(
                req.message,
                facts,
                use_imprint=req.use_imprint,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            key = "imprinted" if req.use_imprint else "base"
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
            return eng.consolidate(
                mode=req.mode, steps=req.steps, lr=req.lr, kl_weight=req.kl_weight
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/onboarding")
    def onboarding(req: OnboardingRequest) -> dict[str, Any]:
        profile = db.update_profile(
            display_name=req.display_name,
            summary=req.summary,
            voice_traits=req.voice_traits,
        )
        added = []
        for pair in req.sample_pairs:
            added.append(
                asdict(
                    db.add_correction(
                        prompt=pair.prompt,
                        base_response=pair.base_response,
                        preferred_response=pair.preferred_response,
                        note=pair.note or req.summary,
                    )
                )
            )
        consolidation_result = None
        if req.run_consolidation and db.list_corrections():
            consolidation_result = eng.consolidate(mode="source", steps=14)
        return {
            "profile": profile,
            "added_corrections": len(added),
            "consolidation": consolidation_result,
        }

    @app.post("/api/port")
    def port_model(req: PortRequest) -> dict[str, Any]:
        try:
            return eng.port_to_model(req.target_model_id, steps=req.steps)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/router-bias")
    def toggle_router_bias(req: RouterBiasRequest) -> dict[str, Any]:
        return eng.set_router_bias(req.enabled)

    @app.get("/api/export/soul")
    def export_soul() -> JSONResponse:
        payload = db.export_portable_json()
        payload["status"] = eng.status()
        return JSONResponse(payload)

    @app.get("/api/benchmarks")
    def benchmarks() -> dict[str, Any]:
        return load_benchmark_report(REPO_ROOT)

    return app


def main() -> None:
    cfg = Settings.from_env()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
