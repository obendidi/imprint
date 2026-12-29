"""Voice-first CLI entry point for Imprint (`imprint new`, `chat`, `sleep`, `card`, `serve`, `souls`, `export`, `ui`).

Bare `imprint` (no arguments) remains a compatibility alias for `imprint ui` so existing
scripts and CI (`IMPRINT_ENGINE=mock uv run imprint`) keep working unchanged.
Offline commands (`init`, `souls`, `export`, `new --dry-run`) never import MLX.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import re
import sys
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from imprint.config import (
    Settings,
    check_model_fits_memory,
    detect_physical_memory_bytes,
    recommend_model_for_memory,
)
from imprint.contracts import (
    ChatSpec,
    CompileSpec,
    ImprintError,
    parse_selector,
    validate_soul_name,
)
from imprint.scrub import load_example_replies, looks_like_rules_not_replies


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imprint",
        description="SOUL.md is a prompt. A .soul is weights. Local voice cartridges for open-weights models.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override IMPRINT_DATA_DIR")
    sub = parser.add_subparsers(dest="command")

    # imprint init
    p_init = sub.add_parser("init", help="Detect machine RAM tier, pick a fitting model, and initialize data dir")
    p_init.add_argument("--force", action="store_true", help="Allow oversized models")

    # imprint new <name> <source>
    p_new = sub.add_parser("new", help="Train a .soul cartridge from example replies (.txt, .md, .jsonl)")
    p_new.add_argument("name", help="Soul alias (lowercase, e.g. wenna)")
    p_new.add_argument("source", type=Path, help="Path to example replies (.txt, .md, .jsonl)")
    p_new.add_argument("--recipe", choices=("fast", "deep"), default="fast", help="Training recipe (default: fast L8)")
    p_new.add_argument("--steps", type=int, default=None, help="Optimization steps (default: 32 for fast, 144 for deep)")
    p_new.add_argument("--lr", type=float, default=4e-4, help="Learning rate")
    p_new.add_argument("--kl-weight", type=float, default=0.3, help="KL regularization weight")
    p_new.add_argument("--no-card", action="store_true", help="Skip generating specimen card.md")
    p_new.add_argument("--replace", action="store_true", help="Overwrite an existing soul alias")
    p_new.add_argument("--dry-run", action="store_true", help="Inspect scrubbed samples and warnings without training")
    p_new.add_argument("--model", default=None, help="Override base model id")
    p_new.add_argument("--force", action="store_true", help="Override RAM fit check")

    # imprint chat [soul]
    p_chat = sub.add_parser("chat", help="Terminal chat with /base, /soul, /prompt, and /fix")
    p_chat.add_argument("soul", nargs="?", default="base", help="Soul selector (default: base)")
    p_chat.add_argument("--base", action="store_true", help="Start with base model (soul off)")
    p_chat.add_argument("--model", default=None, help="Override base model id")
    p_chat.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    p_chat.add_argument("--max-tokens", type=int, default=220, help="Max completion tokens")
    p_chat.add_argument("--force", action="store_true", help="Override RAM fit check")

    # imprint sleep
    p_sleep = sub.add_parser("sleep", help="Fold queued /fix corrections into the active workbench adapter with rollback")
    p_sleep.add_argument("--steps", type=int, default=32, help="Consolidation steps")
    p_sleep.add_argument("--lr", type=float, default=4e-4, help="Learning rate")
    p_sleep.add_argument("--kl-weight", type=float, default=0.3, help="KL weight")

    # imprint card <name>
    p_card = sub.add_parser("card", help="Display or regenerate a soul's 8-question card.md specimen sheet")
    p_card.add_argument("name", help="Registered soul alias")
    p_card.add_argument("--regenerate", action="store_true", help="Regenerate specimen sheet from current weights")

    # imprint serve
    p_serve = sub.add_parser("serve", help="Serve registered souls over an OpenAI-compatible /v1 HTTP API")
    p_serve.add_argument("souls", nargs="*", help="Optional .soul files to install before serving")
    p_serve.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8765)")
    p_serve.add_argument("--model", default=None, help="Override base model id")
    p_serve.add_argument("--force", action="store_true", help="Override RAM fit check")

    # imprint souls {ls, add, rm, show}
    p_souls = sub.add_parser("souls", help="Manage local .soul cartridges offline")
    souls_sub = p_souls.add_subparsers(dest="souls_cmd", required=True)
    souls_sub.add_parser("ls", help="List installed souls")
    p_add = souls_sub.add_parser("add", help="Install a .soul cartridge into the local registry")
    p_add.add_argument("file", type=Path, help="Path to .soul or .imprint file")
    p_add.add_argument("--name", required=True, help="Local soul alias")
    p_add.add_argument("--replace", action="store_true", help="Replace an existing alias")
    p_rm = souls_sub.add_parser("rm", help="Remove a soul alias from the local registry")
    p_rm.add_argument("name", help="Soul alias to remove")
    p_show = souls_sub.add_parser("show", help="Inspect manifest and card.md for an installed soul")
    p_show.add_argument("name", help="Soul alias")

    # imprint export <name> --llama-cpp <out_dir>
    p_export = sub.add_parser("export", help="Export a .soul cartridge to PEFT LoRA (for llama.cpp / vLLM)")
    p_export.add_argument("name", help="Registered soul alias or path to .soul file")
    p_export.add_argument("--llama-cpp", dest="out_dir", type=Path, required=True, help="Output directory")
    p_export.add_argument("--allow-drop-router-bias", action="store_true", help="Allow dropping nonzero router bias")

    # imprint ui
    p_ui = sub.add_parser("ui", help="Launch the local Imprint web workbench")
    p_ui.add_argument("--host", default=None, help="Bind host")
    p_ui.add_argument("--port", type=int, default=None, help="Bind port")

    return parser


def _make_settings(args: argparse.Namespace) -> Settings:
    cfg = Settings.from_env()
    if getattr(args, "data_dir", None) is not None:
        cfg = dataclasses.replace(cfg, data_dir=args.data_dir.expanduser().resolve())
    if getattr(args, "host", None):
        cfg = dataclasses.replace(cfg, host=args.host)
    if getattr(args, "port", None):
        cfg = dataclasses.replace(cfg, port=args.port)
    if getattr(args, "model", None):
        cfg = dataclasses.replace(cfg, model_id=args.model, model_id_explicit=True)
    return cfg


def _make_registry(cfg: Settings, *, inspector: Any = None) -> tuple[Any, Any]:
    from imprint.registry import SoulRegistry
    from imprint.storage import ImprintStore

    store = ImprintStore(cfg.data_dir / "imprint.db")
    reg = SoulRegistry(store, cfg.data_dir, inspector=inspector)
    return store, reg


def _make_engine(cfg: Settings, store: Any) -> Any:
    from imprint.engine import MLXImprintEngine, MockImprintEngine

    if cfg.engine_mode == "mock":
        return MockImprintEngine(cfg, store)
    return MLXImprintEngine(cfg, store)


def _resolve_effective_model(cfg: Settings, store: Any | None = None) -> str:
    if cfg.model_id_explicit or store is None:
        return cfg.model_id
    saved = str(store.get_profile().get("active_model_id") or "").strip()
    return saved or cfg.model_id


def _enforce_memory_fit(cfg: Settings, *, force: bool, store: Any | None = None) -> int | None:
    if cfg.engine_mode == "mock" or force:
        return None
    mem = detect_physical_memory_bytes()
    model_id = _resolve_effective_model(cfg, store)
    fits, msg = check_model_fits_memory(model_id, mem)
    if not fits:
        print(f"Error: {msg}", file=sys.stderr)
        return 2
    return None


@contextlib.contextmanager
def _cli_metal_lock(cfg: Settings) -> Iterator[None]:
    """Acquire the shared per-data-dir Metal GPU lock for direct MLX CLI commands."""
    if cfg.engine_mode != "mlx":
        yield
        return
    from imprint.service import METAL_LOCK_NAME, MetalLock

    lock = MetalLock(cfg.data_dir / METAL_LOCK_NAME)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def _sanitize_soul_alias(stem: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", stem.lower()).strip("-_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"s-{cleaned}" if cleaned else "s-soul"
    cleaned = cleaned[:48]
    if cleaned == "base":
        cleaned = "s-base"
    return validate_soul_name(cleaned)


def _cmd_init(cfg: Settings, args: argparse.Namespace) -> int:
    mem = detect_physical_memory_bytes()
    mode, model_id, reason = recommend_model_for_memory(mem)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    from imprint.storage import ImprintStore

    store = ImprintStore(cfg.data_dir / "imprint.db")
    if mode == "mlx" and not cfg.model_id_explicit:
        store.update_profile(active_model_id=model_id)
    print(f"Initialized Imprint workspace at {cfg.data_dir}")
    print(f"Hardware tier: {reason}")
    print(f"Recommended engine: {mode} | model: {model_id}")
    return 0


def _cmd_souls(cfg: Settings, args: argparse.Namespace, *, inspector: Any = None) -> int:
    _, reg = _make_registry(cfg, inspector=inspector)
    sub = args.souls_cmd
    if sub == "ls":
        items = reg.list_souls()
        if not items:
            print("No souls installed. Create one with `imprint new <name> <replies.txt>` or `imprint souls add <file.soul> --name <name>`.")
            return 0
        for name, art in items:
            size_kb = art.path.stat().st_size / 1024.0 if art.path.is_file() else 0.0
            card_tag = "card" if art.has_card else "no-card"
            print(f"{name:20s}  {art.payload_kind:18s}  {size_kb:7.1f} KB  {card_tag:7s}  {art.base.model_id}")
        return 0
    if sub == "add":
        art = reg.install(args.file, name=args.name, replace=args.replace)
        print(f"Installed soul '{args.name}' ({art.digest[:12]}, {art.base.model_id})")
        return 0
    if sub == "rm":
        removed = reg.remove(args.name)
        if not removed:
            print(f"Soul '{args.name}' not found.", file=sys.stderr)
            return 1
        print(f"Removed soul '{args.name}'.")
        return 0
    if sub == "show":
        art = reg.get(args.name)
        print(f"Name:    {args.name}")
        print(f"Digest:  {art.digest}")
        print(f"Payload: {art.payload_kind}")
        print(f"Base:    {art.base.model_id} ({art.base.revision[:12]})")
        print(f"Path:    {art.path}")
        if art.has_card:
            try:
                from imprint.cartridge import read_card

                card = read_card(art.path)
                if card:
                    print("\n--- card.md ---\n" + card)
            except ImportError:
                pass
        return 0
    return 1


def _cmd_new(cfg: Settings, args: argparse.Namespace) -> int:
    validate_soul_name(args.name)
    pairs, redactions = load_example_replies(args.source)
    if not pairs:
        print(f"Error: no example replies found in {args.source}", file=sys.stderr)
        return 1
    replies_only = [r for _, r in pairs]
    warn_rules = looks_like_rules_not_replies(replies_only)
    if warn_rules:
        print(
            "Warning: input looks like imperative rules rather than example replies in a voice. "
            "Souls learn how to talk; keep rules and facts in text or the fact ledger.",
            file=sys.stderr,
        )
    steps = args.steps if args.steps is not None else (144 if args.recipe == "deep" else 32)
    if args.dry_run:
        print(f"Dry run for soul '{args.name}' from {args.source}")
        print(f"  Examples:   {len(pairs)}")
        print(f"  Redactions: {redactions} secret(s) scrubbed")
        print(f"  Recipe:     {args.recipe} ({steps} steps, lr={args.lr}, kl={args.kl_weight})")
        for i, (_, r) in enumerate(pairs[:3], 1):
            preview = r.replace("\n", " ")[:90]
            print(f"  Sample {i}:   {preview}")
        return 0

    store, reg = _make_registry(cfg)
    err_code = _enforce_memory_fit(cfg, force=args.force, store=store)
    if err_code is not None:
        return err_code

    with _cli_metal_lock(cfg):
        engine = _make_engine(cfg, store)
        if hasattr(engine, "ensure_loaded"):
            engine.ensure_loaded()
        dest = cfg.data_dir / "cartridges" / "staging" / f"{args.name}.soul"
        dest.parent.mkdir(parents=True, exist_ok=True)
        spec = CompileSpec(
            name=args.name,
            base=engine.base_ref(),
            examples=tuple(pairs),
            steps=steps,
            lr=args.lr,
            kl_weight=args.kl_weight,
            recipe=args.recipe,
            include_card=not args.no_card,
            replace=args.replace,
        )
        print(f"Training soul '{args.name}' ({len(pairs)} examples, recipe={args.recipe}, steps={steps})...")
        art = engine.compile_cartridge(spec, dest, threading.Event())
        installed = reg.install(art.path, name=args.name, replace=args.replace)
        if dest.exists() and dest != installed.path:
            dest.unlink()
    print(f"Installed '{args.name}' ({installed.digest[:12]}) at {installed.path}")
    return 0


def _cmd_chat(
    cfg: Settings,
    args: argparse.Namespace,
    *,
    input_fn: Any = input,
    output_fn: Any = print,
    engine: Any = None,
    registry: Any = None,
    store: Any = None,
) -> int:
    if store is None or registry is None:
        store, registry = _make_registry(cfg)
    own_engine = engine is None
    if own_engine:
        err_code = _enforce_memory_fit(cfg, force=getattr(args, "force", False), store=store)
        if err_code is not None:
            return err_code

    lock_cm = _cli_metal_lock(cfg) if own_engine else contextlib.nullcontext()
    with lock_cm:
        if engine is None:
            engine = _make_engine(cfg, store)

        system_prompt = "Reply to the user."
        active_selector = "base" if args.base else args.soul
        history: list[tuple[str, str]] = []
        last_prompt = ""
        last_reply = ""

        output_fn(f"Imprint chat (active: {active_selector}). Commands: /base, /soul <name>, /prompt, /fix <reply>, /quit")
        while True:
            try:
                raw = input_fn("> ")
            except EOFError:
                break
            line = raw.strip()
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/base":
                active_selector = "base"
                output_fn("Switched to base model (soul off).")
                continue
            if line == "/prompt":
                output_fn(f"System prompt: {system_prompt}")
                continue
            if line.startswith("/soul"):
                parts = line.split(None, 1)
                if len(parts) < 2 or not parts[1].strip():
                    output_fn(f"Active soul: {active_selector}")
                    continue
                cand = parts[1].strip()
                try:
                    parse_selector(cand)
                except ImprintError as exc:
                    output_fn(f"Error [{exc.code}]: {exc.message}")
                    continue
                active_selector = cand
                output_fn(f"Switched soul to: {active_selector}")
                continue
            if line.startswith("/fix"):
                parts = line.split(None, 1)
                if len(parts) < 2 or not parts[1].strip():
                    output_fn("Usage: /fix <preferred reply>")
                    continue
                if not last_prompt:
                    output_fn("Send a message first before queuing a /fix.")
                    continue
                store.add_correction(
                    prompt=last_prompt,
                    base_response=last_reply,
                    preferred_response=parts[1].strip(),
                    note=f"cli-fix:{active_selector}",
                )
                output_fn("Queued correction for the active workbench adapter. Run `imprint sleep` to fold it in.")
                continue

            try:
                terms = () if active_selector == "base" else registry.resolve(active_selector, base=engine.base_ref())
                msgs = (("system", system_prompt), *history[-12:], ("user", line))
                req = ChatSpec(
                    model=active_selector,
                    messages=msgs,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    stream=True,
                )
                chunks: list[str] = []
                for delta in engine.stream_chat(req, terms, threading.Event()):
                    if delta.text:
                        chunks.append(delta.text)
            except ImprintError as exc:
                output_fn(f"Error [{exc.code}]: {exc.message}")
                continue
            reply = "".join(chunks).strip()
            output_fn(reply)
            last_prompt = line
            last_reply = reply
            history.append(("user", line))
            history.append(("assistant", reply))
    return 0


def _cmd_sleep(cfg: Settings, args: argparse.Namespace) -> int:
    from imprint.storage import ImprintStore

    store = ImprintStore(cfg.data_dir / "imprint.db")
    err_code = _enforce_memory_fit(cfg, force=False, store=store)
    if err_code is not None:
        return err_code
    with _cli_metal_lock(cfg):
        engine = _make_engine(cfg, store)
        res = engine.consolidate(mode="source", steps=args.steps, lr=args.lr, kl_weight=args.kl_weight)
    run = res.get("run", res)
    print(
        f"Sleep consolidation complete: promoted={run.get('promoted')} "
        f"nll={run.get('nll_before')}->{run.get('nll_after')} kl={run.get('kl_drift')}"
    )
    return 0


def _cmd_card(cfg: Settings, args: argparse.Namespace) -> int:
    store, reg = _make_registry(cfg)
    art = reg.get(args.name)
    if not args.regenerate:
        from imprint.cartridge import read_card

        card = read_card(art.path)
        if card:
            print(card)
            return 0
    err_code = _enforce_memory_fit(cfg, force=False, store=store)
    if err_code is not None:
        return err_code
    with _cli_metal_lock(cfg):
        engine = _make_engine(cfg, store)
        terms = reg.resolve(args.name, base=engine.base_ref())
        card_md = engine.generate_card(terms, threading.Event())
    print(card_md)
    return 0


def _cmd_export(cfg: Settings, args: argparse.Namespace) -> int:
    from imprint.lora_export import export_cartridge_to_peft

    target = Path(args.name)
    if not target.is_file():
        _, reg = _make_registry(cfg)
        target = reg.get(args.name).path
    summary = export_cartridge_to_peft(
        target, args.out_dir, allow_drop_router_bias=args.allow_drop_router_bias
    )
    print(f"Exported PEFT LoRA to {args.out_dir}: {summary}")
    return 0


def _cmd_serve(cfg: Settings, args: argparse.Namespace, *, install_souls: bool = True) -> int:
    store, reg = _make_registry(cfg)
    err_code = _enforce_memory_fit(cfg, force=getattr(args, "force", False), store=store)
    if err_code is not None:
        return err_code

    if install_souls and getattr(args, "souls", None):
        for raw_p in args.souls:
            p = Path(raw_p)
            if p.is_file():
                alias = _sanitize_soul_alias(p.stem)
                reg.install(p, name=alias, replace=False)

    import uvicorn

    from imprint.api import create_app

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _make_settings(args)
    try:
        if args.command is None or args.command == "ui":
            return _cmd_serve(cfg, args, install_souls=False)
        if args.command == "init":
            return _cmd_init(cfg, args)
        if args.command == "souls":
            return _cmd_souls(cfg, args)
        if args.command == "new":
            return _cmd_new(cfg, args)
        if args.command == "chat":
            return _cmd_chat(cfg, args)
        if args.command == "sleep":
            return _cmd_sleep(cfg, args)
        if args.command == "card":
            return _cmd_card(cfg, args)
        if args.command == "export":
            return _cmd_export(cfg, args)
        if args.command == "serve":
            return _cmd_serve(cfg, args, install_souls=True)
    except ImprintError as exc:
        print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
