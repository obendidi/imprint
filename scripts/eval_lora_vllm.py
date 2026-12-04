"""Score an exported soul in vLLM: the voice benchmark with the soul off and on.

Runs on any machine with vLLM and a GPU large enough for the base model, without MLX:

    pip install vllm
    pip install --no-deps -e .            # Imprint's corpus and style checklist, no MLX needed
    python scripts/eval_lora_vllm.py --adapter exports/my-voice --out results.json

It uses the same 8 held-out questions, 6 general-knowledge questions, 5-word system prompt, greedy
decoding and style checklist as `scripts/bench_moe.py`, so the numbers compare with the MLX run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from imprint.corpus import FOUNDER_VOICE_HELDOUT, GENERIC_QA
from imprint.style_rubric import score_style_rubric

SYSTEM_PROMPT = "You are a personal assistant."
# Fields every PEFT LoRA loader understands; used when a runtime rejects the full config.
MINIMAL_CONFIG_KEYS = ("peft_type", "task_type", "base_model_name_or_path", "r", "lora_alpha", "target_modules", "bias")


def chat_prompt(tokenizer: Any, user: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def minimal_adapter_copy(adapter: Path) -> Path:
    out = Path(tempfile.mkdtemp(prefix="soul-minimal-"))
    shutil.copy(adapter / "adapter_model.safetensors", out / "adapter_model.safetensors")
    config = json.loads((adapter / "adapter_config.json").read_text())
    (out / "adapter_config.json").write_text(json.dumps({k: config[k] for k in MINIMAL_CONFIG_KEYS if k in config}))
    return out


def score_arm(llm: Any, tokenizer: Any, lora: Any) -> dict[str, Any]:
    from vllm import SamplingParams

    greedy = SamplingParams(temperature=0.0, max_tokens=140)
    prompts = [chat_prompt(tokenizer, ex.prompt) for ex in FOUNDER_VOICE_HELDOUT]
    t0 = time.perf_counter()
    outs = llm.generate(prompts, greedy, lora_request=lora, use_tqdm=False)
    gen_seconds = time.perf_counter() - t0
    replies = [o.outputs[0].text.strip() for o in outs]
    style = [score_style_rubric(r) for r in replies]

    qa_outs = llm.generate(
        [chat_prompt(tokenizer, q) for q, _ in GENERIC_QA],
        SamplingParams(temperature=0.0, max_tokens=48),
        lora_request=lora,
        use_tqdm=False,
    )
    qa_hits = sum(ans.lower() in o.outputs[0].text.lower() for (_, ans), o in zip(GENERIC_QA, qa_outs))

    # Held-out NLL: mean negative log-likelihood of each reference reply (plus EOS) given its prompt.
    eos = tokenizer.eos_token or ""
    seqs, starts = [], []
    for ex in FOUNDER_VOICE_HELDOUT:
        prefix = tokenizer.encode(chat_prompt(tokenizer, ex.prompt), add_special_tokens=False)
        reply = tokenizer.encode(ex.preferred_response + eos, add_special_tokens=False)
        seqs.append({"prompt_token_ids": prefix + reply})
        starts.append(len(prefix))
    scored = llm.generate(seqs, SamplingParams(max_tokens=1, prompt_logprobs=0), lora_request=lora, use_tqdm=False)
    nlls = []
    for seq, start, out in zip(seqs, starts, scored):
        ids = seq["prompt_token_ids"]
        lps = [out.prompt_logprobs[i][ids[i]].logprob for i in range(start, len(ids))]
        nlls.append(-sum(lps) / len(lps))

    return {
        "heldout_nll": round(sum(nlls) / len(nlls), 4),
        "style_rubric": round(sum(style) / len(style), 4),
        "generic_qa": f"{qa_hits}/{len(GENERIC_QA)}",
        "mean_prompt_tokens": round(sum(len(o.prompt_token_ids) for o in outs) / len(outs), 1),
        "generated_tokens": sum(len(o.outputs[0].token_ids) for o in outs),
        "generate_seconds": round(gen_seconds, 2),
        "samples": [{"prompt": ex.prompt, "reply": r, "rubric": s} for ex, r, s in zip(FOUNDER_VOICE_HELDOUT, replies, style)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--adapter", type=Path, required=True, help="Folder written by scripts/export_lora.py")
    parser.add_argument("--model", default=None, help="Base model; defaults to the adapter's base_model_name_or_path")
    parser.add_argument("--out", type=Path, default=Path("lora_vllm_results.json"))
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = parser.parse_args()

    import vllm
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    model = args.model or config["base_model_name_or_path"]
    report: dict[str, Any] = {"model": model, "vllm": vllm.__version__, "adapter": str(args.adapter), "arms": {}}

    t0 = time.perf_counter()
    llm = LLM(
        model=model,
        enable_lora=True,
        max_lora_rank=int(config["r"]),
        max_loras=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    report["load_seconds"] = round(time.perf_counter() - t0, 1)
    tokenizer = llm.get_tokenizer()

    report["arms"]["base"] = score_arm(llm, tokenizer, None)
    args.out.write_text(json.dumps(report, indent=2))
    for lora_id, (name, path) in enumerate((("full_config", args.adapter), ("minimal_config", None)), start=1):
        try:
            path = path or minimal_adapter_copy(args.adapter)
            report["arms"]["soul"] = score_arm(llm, tokenizer, LoRARequest(f"soul-{name}", lora_id, str(path)))
            report["adapter_config_used"] = name
            break
        except Exception as exc:  # recorded so a rejected config still yields a report
            report.setdefault("adapter_errors", {})[name] = "".join(traceback.format_exception_only(exc)).strip()
            traceback.print_exc()
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "arms"}, indent=2))
    for arm, res in report["arms"].items():
        print(arm, {k: v for k, v in res.items() if k != "samples"})


if __name__ == "__main__":
    main()
