"""End-to-end integration test across Slices A (cartridge), B (engine), C (registry/service), D (OpenAI + CLI)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from imprint.api import create_app
from imprint.cli import main as cli_main
from imprint.config import Settings


def test_full_v1_stack_compile_serve_stream_and_cli(tmp_path: Path, capsys) -> None:
    cfg = Settings(data_dir=tmp_path, engine_mode="mock")
    app = create_app(cfg)

    with TestClient(app) as client:
        # 1. Initially only "base" is listed
        r = client.get("/v1/models")
        assert r.status_code == 200
        assert [m["id"] for m in r.json()["data"]] == ["base"]

        # 2. Submit async compile job via /v1/compile
        rc = client.post(
            "/v1/compile",
            json={
                "name": "wenna",
                "examples": [
                    ["What do you make of phones?", "Keep the wick trimmed and watch the flame."],
                    ["Should we rewrite it?", "No. Profile first."],
                ],
                "steps": 4,
                "recipe": "fast",
                "include_card": True,
            },
        )
        assert rc.status_code == 202
        job_id = rc.json()["id"]

        # Poll until job finishes
        job = rc.json()
        for _ in range(50):
            job = client.get(f"/v1/compile/{job_id}").json()
            if job["state"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert job["state"] == "succeeded", job
        assert job["result_digest"]

        # 3. /v1/models now lists both base and wenna
        r2 = client.get("/v1/models")
        assert [m["id"] for m in r2.json()["data"]] == ["base", "wenna"]

        # 4. Non-streaming completion with compiled soul + developer role + multipart content
        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "wenna@0.8",
                "messages": [
                    {"role": "developer", "content": "Reply concisely."},
                    {"role": "user", "content": [{"type": "text", "text": "Ship it?"}]},
                ],
                "max_tokens": 32,
            },
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["model"] == "wenna@0.8"
        assert "Direct call" in body["choices"][0]["message"]["content"]
        assert body["usage"]["total_tokens"] > 0

        # 5. Streaming SSE completion with X-Imprint-Soul header + include_usage
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"X-Imprint-Soul": "wenna"},
            json={
                "model": "ignored-client-name",
                "messages": [{"role": "user", "content": "Check status"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as sresp:
            assert sresp.status_code == 200
            lines = [ln for ln in sresp.iter_lines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        assert any(c.get("usage", {}).get("completion_tokens", 0) > 0 for c in chunks)

        # 6. Unknown soul fails with HTTP 404 BEFORE SSE headers commit
        r_err = client.post(
            "/v1/chat/completions",
            json={
                "model": "nonexistent",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert r_err.status_code == 404
        assert r_err.json()["error"]["code"] == "unknown_soul"

    # 7. CLI offline inspection on the exact same data_dir
    assert cli_main(["--data-dir", str(tmp_path), "souls", "ls"]) == 0
    out = capsys.readouterr().out
    assert "wenna" in out
    assert "card" in out

    assert cli_main(["--data-dir", str(tmp_path), "souls", "show", "wenna"]) == 0
    out_show = capsys.readouterr().out
    assert "Specimen Card" in out_show

    assert cli_main(["--data-dir", str(tmp_path), "card", "wenna"]) == 0
    assert "Specimen Card" in capsys.readouterr().out

    # 8. CLI PEFT export directly from the registered .soul cartridge
    peft_out = tmp_path / "peft_export"
    assert (
        cli_main(["--data-dir", str(tmp_path), "export", "wenna", "--llama-cpp", str(peft_out)])
        == 0
    )
    assert (peft_out / "adapter_config.json").is_file()
    assert (peft_out / "adapter_model.safetensors").is_file()
