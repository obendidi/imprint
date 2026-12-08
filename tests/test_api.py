"""FastAPI integration tests using the deterministic mock engine."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from imprint.api import create_app
from imprint.config import Settings


def test_full_api_workflow(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", engine_mode="mock")
    app = create_app(cfg)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    st = client.get("/api/status").json()
    assert st["engine_mode"] == "mock"
    assert st["soul_bytes"] == 1024

    # Add & retrieve a fact
    f_res = client.post(
        "/api/facts",
        json={"category": "date", "title": "Board demo", "content": "Tuesday 10:00 CET."},
    )
    assert f_res.status_code == 200
    fact_id = f_res.json()["fact"]["id"]

    # A/B chat retrieves the fact and returns both Base and Imprinted cards
    c_res = client.post(
        "/api/chat",
        json={"message": "Prepare notes for Tuesday's Board demo.", "compare_ab": True},
    )
    assert c_res.status_code == 200
    body = c_res.json()
    assert body["compare_ab"] is True
    assert body["base"]["text"] != body["imprinted"]["text"]
    assert any(f["id"] == fact_id for f in body["retrieved_facts"])

    # Queue correction & consolidate
    corr = client.post(
        "/api/corrections",
        json={
            "prompt": "Prepare notes for Tuesday's Board demo.",
            "base_response": body["base"]["text"],
            "preferred_response": "Demo checklist ready.\n- Next step: run dry run Monday.",
        },
    )
    assert corr.status_code == 200
    cons = client.post("/api/consolidate", json={"mode": "z_only", "steps": 6})
    assert cons.status_code == 200
    assert cons.json()["run"]["promoted"] is True

    # Cross-family port
    port = client.post(
        "/api/port",
        json={"target_model_id": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit", "steps": 4},
    )
    assert port.status_code == 200
    assert port.json()["z_user_frozen_bytes"] == 1024
    assert port.json()["method"] == "alignment"

    # Onboarding wizard: synthesize -> imprint
    synth = client.post(
        "/api/onboarding/synthesize",
        json={
            "display_name": "Founder Voice",
            "decision_style": "Conclusion on line 1",
            "formatting_rules": "Short bullets; Next step line",
            "pet_peeves": "No pleasantries",
            "sample_messages": ["Cut scope to 3 flows.\n- Ships this week.\nNext step: freeze scope."],
            "include_founder_pack": True,
        },
    )
    assert synth.status_code == 200
    s_data = synth.json()
    assert len(s_data["pairs"]) >= 36

    imp = client.post(
        "/api/onboarding/imprint",
        json={
            "display_name": s_data["display_name"],
            "summary": s_data["summary"],
            "voice_traits": s_data["voice_traits"],
            "sample_pairs": s_data["pairs"][:4],
            "run_consolidation": True,
            "steps": 6,
        },
    )
    assert imp.status_code == 200
    assert imp.json()["consolidation"]["run"]["promoted"] is True

    # Delete fact cleanly
    assert client.delete(f"/api/facts/{fact_id}").status_code == 200
    assert client.get("/api/export/soul").status_code == 200

    # 0-step port goes through the hub, and only to calibrated models
    port0 = client.post(
        "/api/port",
        json={"target_model_id": "mlx-community/Llama-3.2-3B-Instruct-4bit", "steps": 0},
    )
    assert port0.status_code == 200
    assert port0.json()["method"] == "hub"
    assert client.get("/api/status").json()["imprint_kind"] == "hub"
    refused = client.post(
        "/api/port", json={"target_model_id": "mlx-community/Qwen3-1.7B-4bit", "steps": 0}
    )
    assert refused.status_code == 409
    assert "cannot be steered" in refused.json()["detail"]

    # Cold start saves a 1 KB soul, applies it, and the export carries it
    cs = client.post(
        "/api/cold-start",
        json={"messages": ["Thesis: keep PRs small.\nEvidence: faster reviews."]},
    )
    assert cs.status_code == 200
    cs_data = cs.json()
    assert cs_data["soul"]["bytes"] == 1024 and cs_data["soul"]["dim"] == 256
    assert cs_data["gradient_steps"] == 0
    assert cs_data["applied_to_model"] == "mlx-community/Llama-3.2-3B-Instruct-4bit"
    assert client.post("/api/cold-start", json={"messages": ["a"] * 5}).status_code == 422
    exported = client.get("/api/export/soul").json()["soul"]
    assert exported["bytes"] == 1024 and exported["origin"] == "cold_start"
    assert client.get("/api/status").json()["soul"]["origin"] == "cold_start"

    # A model the hub can't steer keeps the soul but does not apply it
    client.post("/api/port", json={"target_model_id": "mlx-community/Qwen3.6-35B-A3B-4bit", "steps": 4})
    on_qwen = client.post("/api/cold-start", json={"messages": ["Short. Direct."]}).json()
    assert on_qwen["applied_to_model"] is None and "cannot steer" in on_qwen["note"]
    assert client.get("/api/status").json()["imprint_kind"] == "trained"

    # A consolidation makes the trained adapter the active imprint again
    client.post("/api/corrections", json={"prompt": "p", "preferred_response": "Short reply."})
    assert client.post("/api/consolidate", json={"mode": "z_only", "steps": 4}).status_code == 200
    assert client.get("/api/status").json()["imprint_kind"] == "trained"

    pb = client.get("/api/platonic/benchmarks")
    assert pb.status_code == 200


def test_system_prompt_is_editable_and_used_in_prompts(tmp_path: Path) -> None:
    from imprint.engine import build_prompt_with_ledger

    client = TestClient(create_app(Settings(data_dir=tmp_path / "data", engine_mode="mock")))
    assert client.get("/api/status").json()["profile"]["system_prompt"] == (
        "You are a personal assistant."
    )
    res = client.patch("/api/profile", json={"system_prompt": "  You are Mara.  "})
    assert res.status_code == 200
    assert res.json()["profile"]["system_prompt"] == "You are Mara."
    assert client.patch("/api/profile", json={"system_prompt": ""}).status_code == 422
    assert client.patch("/api/profile", json={"system_prompt": "   "}).status_code == 422

    sys_prompt, _ = build_prompt_with_ledger("hi", [], system_prompt="You are Mara.")
    assert sys_prompt == "You are Mara."


def test_multiturn_chat_history_isolation_no_orphan_on_error_and_version(tmp_path: Path) -> None:
    from imprint.engine import GenerationResult, MockImprintEngine
    from imprint.soul_hub import HubUnavailable
    from imprint.storage import ImprintStore

    cfg = Settings(data_dir=tmp_path / "data", engine_mode="mock")
    store = ImprintStore(cfg.data_dir / "imprint.db")
    calls: list[tuple[bool, list[dict[str, str]] | None]] = []
    should_fail = {"flag": False}

    class _SpyEngine(MockImprintEngine):
        def generate(
            self,
            user_message: str,
            facts: list,
            *,
            use_imprint: bool,
            max_tokens: int = 256,
            temperature: float = 0.0,
            include_profile_in_prompt: bool = False,
            history: list[dict[str, str]] | None = None,
        ) -> GenerationResult:
            calls.append((use_imprint, history))
            if should_fail["flag"]:
                raise HubUnavailable("simulated hub failure")
            return super().generate(
                user_message,
                facts,
                use_imprint=use_imprint,
                max_tokens=max_tokens,
                temperature=temperature,
                include_profile_in_prompt=include_profile_in_prompt,
                history=history,
            )

    app = create_app(cfg, engine=_SpyEngine(cfg, store), store=store)
    assert app.version != "0.1.0"
    client = TestClient(app)

    # Turn 1
    r1 = client.post("/api/chat", json={"message": "First question", "compare_ab": True})
    assert r1.status_code == 200
    assert calls[0] == (False, []) and calls[1] == (True, [])

    # Turn 2 sees arm-isolated history from Turn 1
    r2 = client.post("/api/chat", json={"message": "Follow up", "compare_ab": True})
    assert r2.status_code == 200
    base_hist = calls[2][1]
    imp_hist = calls[3][1]
    assert base_hist is not None and imp_hist is not None
    assert base_hist[0] == {"role": "user", "content": "First question"}
    assert base_hist[1] == {"role": "assistant", "content": r1.json()["base"]["text"]}
    assert imp_hist[1] == {"role": "assistant", "content": r1.json()["imprinted"]["text"]}
    assert base_hist[1]["content"] != imp_hist[1]["content"]

    # Failed generation does NOT orphan a user message in SQLite
    count_before = len(client.get("/api/messages").json()["messages"])
    should_fail["flag"] = True
    r3 = client.post("/api/chat", json={"message": "Should fail", "compare_ab": False})
    assert r3.status_code == 409
    assert len(client.get("/api/messages").json()["messages"]) == count_before

    # UI boots with loadMessages() and omits unverified hardcoded Stage A/B table
    html = client.get("/").text
    assert "loadMessages()" in html
    assert "Colab Stage B reference" not in html
