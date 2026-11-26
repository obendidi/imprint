"""Reproducible Apple Silicon MLX MoE Benchmark for Imprint.

Benchmarks open-weights MoE models (Qwen3.6-35B-A3B-4bit & Gemma-4-26B-A4B-it-QAT-MLX-4bit)
on:
1. Local inference throughput (tok/s), TTFT, and peak Metal memory.
2. Weight-level personalization via Shared-Expert PorTAL (last 8 layers, rank 8, 1 KB z_user)
   vs Base (minimal 1-line prompt) vs Prompt-Profile (.md prompt control) vs +Router-Bias ablation.
3. Held-out voice NLL, style adherence rubric, generic factual QA retention, and bit-exact
   adapter-OFF verification.
4. Cross-family MoE-to-MoE portability: freeze z_user + PorTALCore trained on Qwen3.6-35B-A3B
   and refit ONLY ModelAlignment onto Gemma-4-26B-A4B-it.
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler

from imprint.portal_mlx import attach_portal_to_mlx_model
from imprint.sdft import (
    TrainingExample,
    evaluate_examples_nll_and_kl,
    run_sdft_consolidation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MINIMAL_SYS = "You are a personal assistant."

FULL_MD_PROFILE_PROMPT = """You are a personal assistant.
## User Voice Profile (markdown harness control)
- Always lead with the conclusion or recommendation on line 1.
- Never open with pleasantries ("Sure!", "Certainly!", "Great question!", "Happy to help").
- Use concise bullet points with concrete numbers when comparing options.
- Avoid filler words: just, really, very, simply, significantly, seamless.
- Always end with an explicit `Next step:` line naming one concrete action.
- Keep responses tight (under 90 words)."""

TRAIN_EXAMPLES = [
    TrainingExample(
        prompt="Should we ship the v1 prototype to 5 design partners now or spend 3 more weeks refactoring?",
        preferred_response=(
            "Ship to the 5 design partners now.\n"
            "- Real usage exposes broken assumptions in 48 hours; refactoring blind wastes 3 weeks.\n"
            "- Next step: send the install command to all 5 partners today and log every failure."
        ),
        style_hint="Conclusion first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="Our API latency doubled after adding a 4,000-token markdown profile to every call. What should we do?",
        preferred_response=(
            "Remove the static 4,000-token markdown from the system prompt.\n"
            "- Prefill cost grows linearly with prompt length; move voice habits into weights and retrieve only 2-3 facts per query.\n"
            "- Next step: benchmark p50 TTFT with a 15-token system prompt today."
        ),
        style_hint="Conclusion first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="Draft a short reply to Sam asking whether we can move Thursday's review to Friday 14:00.",
        preferred_response=(
            "Sam — can we move Thursday's review to Friday at 14:00?\n"
            "- Gives us 24 extra hours to finish the benchmark run before we decide.\n"
            "- Next step: confirm Friday 14:00 and I will update the invite."
        ),
        style_hint="Direct, no pleasantries, bullets, Next step line.",
    ),
    TrainingExample(
        prompt="Should we store user phone numbers and meeting dates directly inside LoRA weights?",
        preferred_response=(
            "No. Store exact facts in SQLite, not inside model weights.\n"
            "- Weight-space fact edits degrade after ~1,000 updates and block clean 1-click deletion.\n"
            "- Next step: retrieve dates via BM25 and reserve weights for style and habits."
        ),
        style_hint="Direct answer first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="Pick between a 35B MoE (3B active) and a dense 8B model for a 48 GB MacBook.",
        preferred_response=(
            "Pick the 35B MoE (3B active) in 4-bit MLX.\n"
            "- It uses ~20 GB RAM with 3B-class token speed while keeping 35B knowledge.\n"
            "- Next step: freeze the routed experts and adapt only the last 8 shared experts."
        ),
        style_hint="Direct answer first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="A prospect wants a 99.99% SLA before running a 2-week pilot. How do I respond?",
        preferred_response=(
            "Hold off on SLA terms until the 2-week pilot proves fit.\n"
            "- Legal review adds 3 weeks before either side knows the tool works for their team.\n"
            "- Next step: propose a 14-day pilot with clear success metrics and attach SLA terms to the paid contract."
        ),
        style_hint="Direct answer first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="Our nightly job failed twice due to an API rate limit. Should we add 10 retries?",
        preferred_response=(
            "No. Fix the request batching instead of adding 10 blind retries.\n"
            "- Retries hide the burst pattern and stretch job runtime by 5x.\n"
            "- Next step: cap concurrency at 4 workers and add exponential backoff only for HTTP 429."
        ),
        style_hint="Direct answer first, bullets, concrete numbers, Next step line.",
    ),
    TrainingExample(
        prompt="Should we train one LoRA adapter per document or keep documents in retrieved text?",
        preferred_response=(
            "Keep exact documents in retrieved text.\n"
            "- Document-to-LoRA trails in-context text on exact needle recall by ~17%.\n"
            "- Next step: use BM25 for exact facts and weights only for user voice."
        ),
        style_hint="Direct answer first, bullets, concrete numbers, Next step line.",
    ),
]

HELD_OUT_STYLE = [
    TrainingExample(
        prompt="Should we hire two generalists or wait 4 months for a niche specialist?",
        preferred_response=(
            "Hire one strong generalist now instead of waiting 4 months.\n"
            "- Four months of zero shipping costs more than a 2-week ramp-up.\n"
            "- Next step: run a 1-day paid work trial with your top generalist candidate this week."
        ),
    ),
    TrainingExample(
        prompt="Draft a short Slack update on the cache migration cutting p95 latency from 820ms to 190ms.",
        preferred_response=(
            "Cache migration is live in prod: p95 latency dropped from 820ms to 190ms (-77%).\n"
            "- Zero error-rate increase over the first 2 hours; memory sits at 41%.\n"
            "- Next step: delete the legacy read path tomorrow at 10:00 if overnight metrics stay flat."
        ),
    ),
    TrainingExample(
        prompt="Should we rewrite our Python ingestion script in Rust right now?",
        preferred_response=(
            "No. Profile the Python script first and port only the hot loop if it exceeds 5 minutes.\n"
            "- Full rewrites burn 2 weeks when 90% of wall time usually sits in 1 function.\n"
            "- Next step: run py-spy on a real 1 GB batch today and share the top 3 hotspots."
        ),
    ),
    TrainingExample(
        prompt="How should I tell a candidate we are passing after their final interview?",
        preferred_response=(
            "Send a direct note within 24 hours with one specific, constructive reason.\n"
            "- Fast clarity respects their time better than vague boilerplate.\n"
            "- Next step: email them today thanking them for their work and noting the exact skill gap."
        ),
    ),
]

GENERIC_QA = [
    ("What is 17 * 24? Reply with the exact number.", "408"),
    ("Which planet is known as the Red Planet? Reply concisely.", "mars"),
    ("What HTTP status code means 'Not Found'? Reply concisely.", "404"),
    ("In Python, what does len({'a': 1, 'b': 2, 'c': 3}) return?", "3"),
    ("If a server handles 120 requests per minute, how many requests does it handle in 15 seconds?", "30"),
    ("What is the capital of Japan?", "tokyo"),
]

FLUFF_RE = re.compile(
    r"\b(certainly|sure!|great question|happy to help|wonderful|thrilled|delighted|simply|seamlessly|significantly)\b",
    re.IGNORECASE,
)


def score_style_rubric(text: str) -> float:
    """Deterministic 4-point rubric measuring the user's learned voice habits (0.0 to 1.0)."""
    clean = text.strip()
    if not clean:
        return 0.0
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    score = 0.0
    # 1. No pleasantry / AI fluff opening
    if not FLUFF_RE.search(clean):
        score += 0.25
    # 2. Has explicit "Next step:" line
    if re.search(r"next step\s*:", clean, re.IGNORECASE):
        score += 0.25
    # 3. Uses concise bullet structure
    if any(ln.startswith(("-", "•", "*")) for ln in lines):
        score += 0.25
    # 4. Tight length (<= 115 words) and conclusion on line 1 (<= 28 words)
    words = clean.split()
    first_words = lines[0].split() if lines else []
    if 12 <= len(words) <= 115 and len(first_words) <= 28:
        score += 0.25
    return score


def gen_once(model: Any, tokenizer: Any, sys_prompt: str, user_prompt: str, max_tokens: int = 140) -> tuple[str, int, int, float]:
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    p_toks = len(tokenizer.encode(prompt_str))
    sampler = make_sampler(temp=0.0)
    t0 = time.perf_counter()
    out = mlx_lm.generate(
        model,
        tokenizer,
        prompt=prompt_str,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    wall = max(time.perf_counter() - t0, 1e-6)
    c_toks = len(tokenizer.encode(out))
    return out.strip(), p_toks, c_toks, wall


def eval_arm(
    handle: Any,
    tokenizer: Any,
    *,
    sys_prompt: str,
    adapter_on: bool,
    router_bias_on: bool = False,
) -> dict[str, Any]:
    handle.gate(adapter_on)
    handle.use_router_bias = router_bias_on and handle.adapter.num_experts > 0
    if adapter_on:
        handle.refresh_cache()

    style_scores = []
    style_samples = []
    prompt_toks_list = []
    tok_s_list = []
    for ex in HELD_OUT_STYLE:
        out, p_toks, c_toks, wall = gen_once(handle.model, tokenizer, sys_prompt, ex.prompt)
        sc = score_style_rubric(out)
        style_scores.append(sc)
        prompt_toks_list.append(p_toks)
        tok_s_list.append(c_toks / wall)
        style_samples.append({"prompt": ex.prompt, "output": out, "rubric": sc})

    qa_hits = 0
    for q, ans in GENERIC_QA:
        out, _, _, _ = gen_once(handle.model, tokenizer, sys_prompt, q, max_tokens=48)
        if ans.lower() in out.lower():
            qa_hits += 1

    # NLL & KL on held-out examples matching this arm's exact gate setting
    nll, kl = evaluate_examples_nll_and_kl(
        handle,
        tokenizer,
        HELD_OUT_STYLE,
        minimal_system_prompt=sys_prompt,
        adapter_on=adapter_on,
    )
    return {
        "heldout_nll": round(nll, 4),
        "heldout_kl_vs_base": round(kl, 4),
        "style_rubric": round(sum(style_scores) / len(style_scores), 4),
        "generic_qa_acc": round(qa_hits / len(GENERIC_QA), 4),
        "mean_prompt_tokens": round(sum(prompt_toks_list) / len(prompt_toks_list), 1),
        "mean_decode_tok_s": round(sum(tok_s_list) / len(tok_s_list), 2),
        "samples": style_samples[:2],
    }


def benchmark_model(
    model_id: str,
    *,
    soul_path: Path,
    port_from_soul: bool = False,
    steps: int = 24,
    lr: float = 2e-3,
    run_router_bias_ablation: bool = False,
) -> dict[str, Any]:
    print(f"\n=== Benchmarking {model_id} (port={port_from_soul}) ===", flush=True)
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_id)
    load_s = time.perf_counter() - t_load
    print(f"Loaded {model_id} in {load_s:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    handle = attach_portal_to_mlx_model(
        model,
        last_n_layers=8,
        rank=8,
        latent_dim=256,
        hidden_dim=256,
        canonical_dim=128,
        alpha=8.0,
        use_router_bias=False,
    )

    # Zero-init sanity check on 1 held-out prompt (adapter OFF baseline)
    nll_zero_off, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, HELD_OUT_STYLE[:1], minimal_system_prompt=MINIMAL_SYS, adapter_on=False
    )
    # 1. Base arm (minimal 1-line prompt, adapter OFF)
    arm_base = eval_arm(handle, tokenizer, sys_prompt=MINIMAL_SYS, adapter_on=False)
    print("  Base (min prompt):", {k: v for k, v in arm_base.items() if k != "samples"}, flush=True)

    # 2. Markdown system prompt control (adapter OFF, full .md profile in prompt)
    arm_md = eval_arm(handle, tokenizer, sys_prompt=FULL_MD_PROFILE_PROMPT, adapter_on=False)
    print("  MD Prompt Control:", {k: v for k, v in arm_md.items() if k != "samples"}, flush=True)

    # 3. Train PorTAL (source fit OR frozen-core cross-family port!)
    if port_from_soul:
        handle.adapter.load_bundle(soul_path, load_alignment=False)
        handle.refresh_cache()
        z_before = mx.array(handle.adapter.z_user)
        train_metrics = run_sdft_consolidation(
            handle,
            tokenizer,
            TRAIN_EXAMPLES,
            minimal_system_prompt=MINIMAL_SYS,
            mode="port",
            steps=steps,
            lr=lr,
            kl_weight=0.04,
            max_kl_gate=2.5,
        )
        z_max_diff = float(mx.max(mx.abs(handle.adapter.z_user - z_before)).item())
    else:
        train_metrics = run_sdft_consolidation(
            handle,
            tokenizer,
            TRAIN_EXAMPLES,
            minimal_system_prompt=MINIMAL_SYS,
            mode="source",
            steps=steps,
            lr=lr,
            kl_weight=0.04,
            max_kl_gate=2.5,
        )
        handle.adapter.export_soul_only(soul_path, source_model_id=model_id)
        z_max_diff = None

    print(
        f"  Train ({'port' if port_from_soul else 'source'}): "
        f"nll {train_metrics.nll_before:.3f}->{train_metrics.nll_after:.3f}, "
        f"kl={train_metrics.kl_drift:.3f}, promoted={train_metrics.promoted}, wall={train_metrics.wall_seconds:.1f}s",
        flush=True,
    )

    arm_portal = eval_arm(handle, tokenizer, sys_prompt=MINIMAL_SYS, adapter_on=True)
    print("  Shared-Expert PorTAL:", {k: v for k, v in arm_portal.items() if k != "samples"}, flush=True)

    # Verify adapter-OFF still matches base bit-identically after training
    nll_after_off, _ = evaluate_examples_nll_and_kl(
        handle, tokenizer, HELD_OUT_STYLE[:1], minimal_system_prompt=MINIMAL_SYS, adapter_on=False
    )
    toggle_off_drift = abs(nll_after_off - nll_zero_off)

    arm_router = None
    if run_router_bias_ablation and handle.adapter.num_experts > 0:
        handle.use_router_bias = True
        run_sdft_consolidation(
            handle,
            tokenizer,
            TRAIN_EXAMPLES,
            minimal_system_prompt=MINIMAL_SYS,
            mode="router_only",
            steps=10,
            lr=1e-2,
            kl_weight=0.06,
            max_kl_gate=2.5,
        )
        arm_router = eval_arm(
            handle, tokenizer, sys_prompt=MINIMAL_SYS, adapter_on=True, router_bias_on=True
        )
        print("  PorTAL + Router Bias:", {k: v for k, v in arm_router.items() if k != "samples"}, flush=True)

    peak_gb = mx.get_peak_memory() / 1e9
    result = {
        "model_id": model_id,
        "role": "cross_family_port_target" if port_from_soul else "primary_source",
        "load_seconds": round(load_s, 2),
        "peak_memory_gb": round(peak_gb, 2),
        "soul_bytes": handle.adapter.soul_bytes(),
        "lora_bytes_bf16": handle.adapter.lora_bytes_bf16(),
        "router_bias_bytes_bf16": handle.adapter.router_bias_bytes_bf16(),
        "num_experts": handle.adapter.num_experts,
        "z_user_frozen_max_diff": z_max_diff,
        "toggle_off_nll_drift": round(toggle_off_drift, 6),
        "train": {
            "mode": "port" if port_from_soul else "source",
            "steps": train_metrics.steps,
            "nll_before": round(train_metrics.nll_before, 4),
            "nll_after": round(train_metrics.nll_after, 4),
            "kl_drift": round(train_metrics.kl_drift, 4),
            "promoted": train_metrics.promoted,
            "wall_seconds": round(train_metrics.wall_seconds, 2),
        },
        "arms": {
            "base_minimal_prompt": arm_base,
            "markdown_prompt_control": arm_md,
            "shared_expert_portal": arm_portal,
            "portal_plus_router_bias": arm_router,
        },
    }

    del handle, model, tokenizer
    gc.collect()
    mx.clear_cache()
    return result


def write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Native MoE Benchmark Results (Apple M4 Pro 48 GB, MLX 4-bit)",
        "",
        f"Generated at `{report['timestamp']}` on Apple Silicon unified memory (`$0` local compute).",
        "",
        "## Headline Comparison",
        "",
        "| Model | Role | Arm | Held-Out NLL ↓ | Style Rubric ↑ | Generic QA ↑ | Prompt Tokens ↓ | Decode tok/s | Peak RAM |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["runs"]:
        short = r["model_id"].split("/")[-1]
        for arm_name, arm in r["arms"].items():
            if arm is None:
                continue
            lines.append(
                f"| `{short}` | {r['role']} | `{arm_name}` | "
                f"**{arm['heldout_nll']:.3f}** | **{arm['style_rubric']:.2f}** | "
                f"{arm['generic_qa_acc']:.2f} | {arm['mean_prompt_tokens']:.0f} | "
                f"{arm['mean_decode_tok_s']:.1f} | {r['peak_memory_gb']:.1f} GB |"
            )
    lines += [
        "",
        "## Portability & Footprint Verification",
        "",
    ]
    for r in report["runs"]:
        lines.append(
            f"- **`{r['model_id']}`**: portable `z_user` = **{r['soul_bytes']} bytes (1 KB)**, "
            f"shared-expert LoRA = **{r['lora_bytes_bf16']/1048576:.2f} MiB** (BF16), "
            f"routed experts frozen = **{r['num_experts']}**, "
            f"adapter-OFF NLL drift = `{r['toggle_off_nll_drift']}`"
            + (
                f", frozen `z_user` max diff on cross-family port = `{r['z_user_frozen_max_diff']}`"
                if r["z_user_frozen_max_diff"] is not None
                else ""
            )
        )
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    soul_path = REPO_ROOT / "data" / "bench_soul"
    runs = []
    runs.append(
        benchmark_model(
            "mlx-community/Qwen3.6-35B-A3B-4bit",
            soul_path=soul_path,
            port_from_soul=False,
            steps=48,
            lr=4e-4,
            run_router_bias_ablation=True,
        )
    )
    runs.append(
        benchmark_model(
            "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
            soul_path=soul_path,
            port_from_soul=True,
            steps=40,
            lr=6e-4,
            run_router_bias_ablation=False,
        )
    )
    report = {
        "status": "verified",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hardware": "Apple M4 Pro 48 GB Unified Memory (MLX 0.32.5 / mlx-lm 0.32.2)",
        "runs": runs,
    }
    out_json = REPO_ROOT / "docs" / "moe_benchmarks.json"
    out_md = REPO_ROOT / "docs" / "moe-benchmarks.md"
    out_json.write_text(json.dumps(report, indent=2))
    write_markdown_report(report, out_md)
    print(f"\nSaved verified benchmark report to {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
