"""Tests for the voice-first CLI, RAM tier gating, and secret scrubbing."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import imprint.cli as cli
from imprint.config import check_model_fits_memory, recommend_model_for_memory
from imprint.contracts import BaseRef, ChatSpec, Delta, Term
from imprint.scrub import load_example_replies, looks_like_rules_not_replies, scrub_secrets
from imprint.storage import ImprintStore

_GIB = 1024**3


def test_memory_tiers_and_oversized_model_guard() -> None:
    assert recommend_model_for_memory(8 * _GIB)[0] == "mock"
    assert recommend_model_for_memory(16 * _GIB)[:2] == ("mlx", "mlx-community/Llama-3.2-3B-Instruct-4bit")
    assert recommend_model_for_memory(24 * _GIB)[:2] == ("mlx", "mlx-community/Llama-3.2-3B-Instruct-4bit")
    assert recommend_model_for_memory(32 * _GIB)[:2] == (
        "mlx",
        "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
    )
    assert recommend_model_for_memory(48 * _GIB)[:2] == ("mlx", "mlx-community/Qwen3.6-35B-A3B-4bit")

    ok16, msg16 = check_model_fits_memory("mlx-community/Qwen3.6-35B-A3B-4bit", 16 * _GIB)
    assert ok16 is False
    assert "Llama-3.2-3B" in msg16
    assert check_model_fits_memory("mlx-community/Llama-3.2-3B-Instruct-4bit", 16 * _GIB)[0] is True
    assert check_model_fits_memory("mlx-community/Qwen3.6-35B-A3B-4bit", 48 * _GIB)[0] is True


def test_scrub_secrets_and_rule_warning(tmp_path: Path) -> None:
    raw = (
        "Always check sk-ant-abc1234567890123 and sk-proj-xyz9876543210987.\n"
        "Token ghp_abcdefghijklmnopqrst123456 and AWS AKIAIOSFODNN7EXAMPLE.\n"
        "HF hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456 and Slack xoxb-1234567890-abcdef123456.\n"
        "Google AIzaSyA1234567890abcdefghijklmnopqrstuv.\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----\n"
        "OPENAI_API_KEY=supersecretvalue\n"
        "Email alice@example.com with eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123456\n"
    )
    cleaned, count = scrub_secrets(raw)
    assert count >= 11
    for secret in (
        "sk-ant-",
        "sk-proj-",
        "ghp_",
        "hf_AbCdEf",
        "xoxb-1234",
        "AIzaSyA",
        "BEGIN RSA PRIVATE KEY",
        "AKIAIOSFODNN7EXAMPLE",
        "supersecretvalue",
        "alice@example.com",
        "eyJhbGci",
    ):
        assert secret not in cleaned

    rules_file = tmp_path / "rules.txt"
    rules_file.write_text("Always lead with No.\nNever force-push to main.\nYou are a strict reviewer.\n")
    pairs, _ = load_example_replies(rules_file)
    assert looks_like_rules_not_replies([r for _, r in pairs]) is True

    voice_file = tmp_path / "voice.txt"
    voice_file.write_text("Trim the wick before dusk.\n\nThe fog comes off Keld fast.\n")
    v_pairs, _ = load_example_replies(voice_file)
    assert len(v_pairs) == 2
    assert looks_like_rules_not_replies([r for _, r in v_pairs]) is False


def test_cli_init_new_dry_run_and_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "detect_physical_memory_bytes", lambda: 16 * _GIB)
    rc = cli.main(["--data-dir", str(tmp_path / "d16"), "init"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Llama-3.2-3B-Instruct-4bit" in out

    # After init on 16 GB, RAM fit check uses saved Llama-3.2-3B instead of env default Qwen3.6
    store16 = ImprintStore(tmp_path / "d16" / "imprint.db")
    cfg16 = cli._make_settings(cli._build_parser().parse_args(["--data-dir", str(tmp_path / "d16"), "chat"]))
    assert cli._enforce_memory_fit(cfg16, force=False, store=store16) is None

    # Filename alias sanitization handles dots, spaces, uppercase, and leading digits
    assert cli._sanitize_soul_alias("Wenna.v2") == "wenna-v2"
    assert cli._sanitize_soul_alias("123 test") == "s-123-test"

    # Dry-run warns on imperative rules and scrubs secrets without touching MLX
    src = tmp_path / "sample.txt"
    src.write_text(
        "Always use short bullets.\nNever commit ghp_abcdefghijklmnopqrst123456.\nYou are terse.\n"
    )
    rc2 = cli.main(["--data-dir", str(tmp_path / "d16"), "new", "founder", str(src), "--dry-run"])
    assert rc2 == 0
    captured = capsys.readouterr()
    assert "imperative rules" in captured.err
    assert "Redactions: 1" in captured.out
    assert "ghp_" not in captured.out
    assert "fast (32 steps" in captured.out

    # --recipe deep defaults to 144 steps; explicit --steps overrides
    rc3 = cli.main(["--data-dir", str(tmp_path / "d16"), "new", "wenna", str(src), "--recipe", "deep", "--dry-run"])
    assert rc3 == 0
    assert "deep (144 steps" in capsys.readouterr().out
    rc4 = cli.main(
        ["--data-dir", str(tmp_path / "d16"), "new", "wenna", str(src), "--recipe", "deep", "--steps", "64", "--dry-run"]
    )
    assert rc4 == 0
    assert "deep (64 steps" in capsys.readouterr().out


def test_cli_chat_slash_commands_and_fix_queue(tmp_path: Path) -> None:
    store = ImprintStore(tmp_path / "imprint.db")

    class _DummyEngine:
        def base_ref(self) -> BaseRef:
            return BaseRef("mock/model", "0" * 40)

        def stream_chat(
            self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
        ) -> Iterator[Delta]:
            yield Delta(text=f"reply({req.model}): {req.messages[-1][1]}", finish_reason="stop")

    class _DummyRegistry:
        def resolve(self, selector: str, *, base: BaseRef) -> tuple[Term, ...]:
            from imprint.contracts import make_error

            if selector == "missing":
                raise make_error("unknown_soul", "No soul named 'missing'.")
            return ()

    scripted = iter(
        [
            "Hello there",
            "/prompt",
            "/soul Bad Name",
            "/soul missing",
            "Should recover",
            "/soul wenna",
            "Phones?",
            "/fix Trim the wick.",
            "/base",
            "/quit",
        ]
    )
    outputs: list[str] = []
    args = cli._build_parser().parse_args(["--data-dir", str(tmp_path), "chat", "--base"])
    cfg = cli._make_settings(args)
    rc = cli._cmd_chat(
        cfg,
        args,
        input_fn=lambda _p="": next(scripted),
        output_fn=outputs.append,
        engine=_DummyEngine(),
        registry=_DummyRegistry(),
        store=store,
    )
    assert rc == 0
    assert any("Error [invalid_selector]" in o for o in outputs)
    assert any("Error [unknown_soul]" in o for o in outputs)
    assert any("System prompt: Reply to the user." in o for o in outputs)
    assert any("reply(wenna): Phones?" in o for o in outputs)
    corrs = store.list_corrections()
    assert len(corrs) == 1
    assert corrs[0].prompt == "Phones?"
    assert corrs[0].preferred_response == "Trim the wick."
