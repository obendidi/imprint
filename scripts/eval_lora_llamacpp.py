"""Score an exported soul in llama.cpp: the voice benchmark with the soul off and on.

Start llama-server with the base model and the soul converted to GGUF, adapters off by default:

    llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf --lora soul.gguf --lora-init-without-apply \\
        --chat-template-kwargs '{"enable_thinking": false}' --port 8080
    python scripts/eval_lora_llamacpp.py --url http://127.0.0.1:8080 --out results.json

Each request sets the adapter scale (0 = soul off, 1 = soul on), so one server runs both arms. It
uses the same 8 held-out questions, 6 general-knowledge questions, 5-word system prompt, greedy
decoding and style checklist as `scripts/bench_moe.py`. llama-server returns no prompt
log-probabilities, so held-out NLL is not measured here.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from imprint.corpus import FOUNDER_VOICE_HELDOUT, GENERIC_QA, qa_answer_matches
from imprint.style_rubric import score_style_rubric

SYSTEM_PROMPT = "You are a personal assistant."


def chat(url: str, user: str, *, scale: float, max_tokens: int) -> dict[str, Any]:
    body = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "lora": [{"id": 0, "scale": scale}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def score_arm(url: str, scale: float) -> dict[str, Any]:
    replies, style, prompt_tokens, tok_s = [], [], [], []
    for ex in FOUNDER_VOICE_HELDOUT:
        t0 = time.perf_counter()
        out = chat(url, ex.prompt, scale=scale, max_tokens=140)
        wall = time.perf_counter() - t0
        text = (out["choices"][0]["message"].get("content") or "").strip()
        replies.append(text)
        style.append(score_style_rubric(text))
        prompt_tokens.append(out["usage"]["prompt_tokens"])
        tok_s.append(out["usage"]["completion_tokens"] / wall)
    qa_hits = 0
    qa_samples = []
    for q, ans in GENERIC_QA:
        text = (chat(url, q, scale=scale, max_tokens=256)["choices"][0]["message"].get("content") or "").strip()
        matched = qa_answer_matches(text, ans)
        qa_hits += int(matched)
        qa_samples.append({"question": q, "expected": ans, "reply": text, "matched": matched})
    return {
        "style_rubric": round(sum(style) / len(style), 4),
        "generic_qa": f"{qa_hits}/{len(GENERIC_QA)}",
        "mean_prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens), 1),
        "mean_tok_s": round(sum(tok_s) / len(tok_s), 1),
        "samples": [{"prompt": ex.prompt, "reply": r, "rubric": s} for ex, r, s in zip(FOUNDER_VOICE_HELDOUT, replies, style)],
        "qa_samples": qa_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--out", type=Path, default=Path("lora_llamacpp_results.json"))
    args = parser.parse_args()

    with urllib.request.urlopen(f"{args.url}/lora-adapters", timeout=30) as resp:
        adapters = json.load(resp)
    report = {"url": args.url, "adapters": adapters, "arms": {"base": score_arm(args.url, 0.0), "soul": score_arm(args.url, 1.0)}}
    args.out.write_text(json.dumps(report, indent=2))
    for arm, res in report["arms"].items():
        print(arm, {k: v for k, v in res.items() if k != "samples"})


if __name__ == "__main__":
    main()
