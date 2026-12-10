# Run a soul in llama.cpp

**Any trained `.soul` cartridge exports offline to a standard PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`) that converts to GGUF and runs in `llama.cpp` on macOS, Linux, Windows, CPU, or NVIDIA GPUs.** On the voice benchmark, the exported adapter raised Qwen3.6's style score from `0.50` to `0.84` in `llama.cpp`, against `0.94` inside Imprint.

Status: <span class="status status--measured">Measured</span> for trained adapters on Qwen3.6. Supported export presets cover `Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`, `Llama-3.2-3B-Instruct`, and `Qwen3-1.7B`. Experimental hub vectors cannot be exported.

Training requires Apple Silicon MLX; `imprint export` is pure Python and runs on any OS without loading a base model.

## 1. Export the `.soul` cartridge

Export an installed soul alias or any `.soul` file directly:

```bash
uv run imprint export wenna --llama-cpp ./exports/wenna-peft
```

This writes `adapter_config.json` and `adapter_model.safetensors` with the exact trained `alpha` read from `manifest.json`, matching Imprint's internal adapter to within `5e-7`. If the cartridge includes nonzero MoE `router_bias`, the exporter refuses to silently drop it unless you pass `--allow-drop-router-bias`.

*(For legacy workbench `.npz` bundles outside the `.soul` registry, `uv run python scripts/export_lora.py --out exports/my-voice` remains available.)*

## 2. Convert to GGUF for llama.cpp

Use the converter from your `llama.cpp` release (tested on build `b12774`):

```bash
git clone --depth 1 --branch b12774 https://github.com/ggml-org/llama.cpp
uv venv .venv-llama --python 3.13
VIRTUAL_ENV=.venv-llama uv pip install -r llama.cpp/requirements/requirements-convert_lora_to_gguf.txt
VIRTUAL_ENV=.venv-llama uv pip install -U transformers
.venv-llama/bin/python llama.cpp/convert_lora_to_gguf.py \
  --base-model-id Qwen/Qwen3.6-35B-A3B --outtype f16 \
  --outfile wenna.gguf ./exports/wenna-peft
```

For an L8 shared-expert soul on Qwen3.6, `wenna.gguf` is `987 KB` in f16 (48 tensors across `blk.32`–`blk.39` `ffn_{gate,up,down}_shexp`).

## 3. Serve with `llama-server`

```bash
curl -L -C - -O https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-Q4_K_M.gguf
llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf --lora wenna.gguf \
  --chat-template-kwargs '{"enable_thinking": false}' -c 4096 -ngl 99
```

`llama-server` serves an OpenAI-compatible API on `http://127.0.0.1:8080/v1`. Pass `"lora": [{"id": 0, "scale": 1.0}]` per request (or `"scale": 0` for the untouched base model) when started with `--lora-init-without-apply`.

## 4. Evaluate

`scripts/eval_lora_llamacpp.py` runs the voice benchmark against `llama-server` with the adapter off and on:

```bash
uv run python scripts/eval_lora_llamacpp.py --out results.json
```

## Measured results

Measured on 2026-12-04 on an Apple M4 Pro (48 GB), `llama.cpp 1.1.0` (build `b12774`, Metal), with the Founder Voice adapter trained on 36 examples. Raw outputs: [`docs/lora_llamacpp_results.json`](https://github.com/obendidi/imprint/blob/main/docs/lora_llamacpp_results.json).

| Metric | Base model | With exported soul | Same soul in Imprint (MLX) |
| :--- | :---: | :---: | :---: |
| Style score (8 unseen questions) | 0.50 | 0.84 | 0.94 |
| General QA | 5/6 | 6/6 | 6/6 |
| Prompt tokens per message | 40.4 | 40.4 | 40 |
| End-to-end throughput | 40.4 tok/s | 32.4 tok/s | 67.4 tok/s |

- 6 of 8 soul replies ended with a `Next step:` line (0 of 8 without it), and all 8 used bullets.
- 2 of 8 replies looped on this earlier `kl_weight=0.03` run.
- The drop from `0.94` to `0.84` is likely from quantization differences (`Q4_K_M` GGUF vs 4-bit MLX) and f16 adapter storage; not isolated experimentally.

## Other runtimes

| Runtime | Status |
| :--- | :--- |
| **Imprint `/v1` (`imprint serve`)** | <span class="status status--measured">Measured</span> — native Apple Silicon MLX multi-soul serving with 5 µs hot-swap and blending |
| **llama.cpp** | <span class="status status--measured">Measured</span> — this guide |
| **vLLM** | <span class="status status--built">Built</span> — `scripts/eval_lora_vllm.py` targets vLLM PEFT LoRA; not yet benchmarked on an NVIDIA GPU |
| **Ollama** | Not supported — Ollama 0.40.17 dropped dynamic LoRA loading |
| **Experimental hub vectors** | Not exportable — hub steering injects activation directions not exposed by external LoRA loaders |
