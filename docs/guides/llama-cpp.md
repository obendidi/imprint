# Run a soul in llama.cpp

**A trained soul can leave Imprint as a standard LoRA adapter, about 1 MB, and run in llama.cpp on a Mac, on Linux, on an NVIDIA GPU or on a plain CPU.** On the voice benchmark it raised the style score from 0.50 to 0.84 in llama.cpp, against 0.94 inside Imprint.

Status: <span class="status status--measured">Measured</span> for trained souls on Qwen3.6. Hub souls (0-step switch, cold start) can't be exported yet.

Training still happens in Imprint, which needs MLX today. Only the finished soul moves.

## 1. Export the soul

Train a soul in Imprint first ([Your first soul](../tutorials/first-soul.md)), then:

```bash
uv run python scripts/export_lora.py --out exports/my-voice
```

This writes a PEFT adapter, `adapter_model.safetensors` (about 2 MB, float32) and `adapter_config.json`, for the original Hugging Face checkpoint `Qwen/Qwen3.6-35B-A3B`. It reads `alpha` from the bundle's `.json` metadata (defaulting to `8.0` on legacy bundles), covers the shared expert of layers 32 to 39 (or all adapted attention/MLP slots when `include_attn=True`), and refuses to silently drop non-zero `router_bias` unless `--allow-drop-router-bias` is passed. The export matches Imprint's own adapter to within 5 × 10⁻⁷.

## 2. Convert it for llama.cpp

llama.cpp loads adapters in its GGUF format. Use the converter from the llama.cpp release you run (build `b12774` here). Its pinned `transformers` 4.57.6 doesn't know Qwen3.6, so upgrade it:

```bash
git clone --depth 1 --branch b12774 https://github.com/ggml-org/llama.cpp
uv venv .venv-llama --python 3.13
VIRTUAL_ENV=.venv-llama uv pip install -r llama.cpp/requirements/requirements-convert_lora_to_gguf.txt
VIRTUAL_ENV=.venv-llama uv pip install -U transformers
.venv-llama/bin/python llama.cpp/convert_lora_to_gguf.py \
  --base-model-id Qwen/Qwen3.6-35B-A3B --outtype f16 \
  --outfile my-voice.gguf exports/my-voice
```

The result is `my-voice.gguf`, 987 KB in f16: 48 tensors on `blk.32` to `blk.39` `ffn_{gate,up,down}_shexp`.

## 3. Run it

Get the base model (20.5 GB), then start llama-server with the soul:

```bash
curl -L -C - -O https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-Q4_K_M.gguf
llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf --lora my-voice.gguf \
  --chat-template-kwargs '{"enable_thinking": false}' -c 4096 -ngl 99
```

llama-server answers on `http://127.0.0.1:8080` with an OpenAI-compatible API (`/v1/chat/completions`). Use the same short system line you used in Imprint, such as `You are a personal assistant.`

To switch the soul per request, add `"lora": [{"id": 0, "scale": 1.0}]` to the request body, or `"scale": 0` for the plain model. Start the server with `--lora-init-without-apply` to make "off" the default.

## 4. Check it

`scripts/eval_lora_llamacpp.py` runs the voice benchmark against a running llama-server, with the soul off and then on. Start the server as above with `--lora-init-without-apply` added, then:

```bash
uv run python scripts/eval_lora_llamacpp.py --out results.json
```

It uses the same 8 held-out questions, 6 general-knowledge questions, 5-word system prompt, greedy decoding and style checklist as the MLX benchmark.

## Results

Measured on 2026-12-04 on an Apple M4 Pro (48 GB), llama.cpp 1.1.0 (build `b12774`, Metal), with the Founder Voice soul trained on 36 examples. Raw output, with every reply: [`docs/lora_llamacpp_results.json`](https://github.com/obendidi/imprint/blob/main/docs/lora_llamacpp_results.json).

| | Base model | With the soul | Same soul in Imprint (MLX) |
| :--- | :---: | :---: | :---: |
| Style score, 8 unseen questions | 0.50 | 0.84 | 0.94 |
| General questions right | 5/6 | 6/6 | 6/6 |
| Prompt tokens per message | 40.4 | 40.4 | 40 |
| Generation speed | 40.4 tok/s | 32.4 tok/s | 67.4 tok/s |

- With the soul, 6 of 8 replies ended with a `Next step:` line (0 of 8 without it), and all 8 used bullets.
- 2 of the 8 soul replies looped: one repeats `Next step:` four times, another prints 49 empty bullets. The checklist still scored them 0.75 and 0.50.
- The base model scores the same in llama.cpp and in Imprint, so the test setup matches.
- Speed in both columns is reply tokens divided by total request time (`mlx_lm.generate` wall time in `bench_moe.py` and HTTP request time in `eval_lora_llamacpp.py`), so both include prompt prefill plus decode.
- The soul is weaker here than in Imprint. Likely causes, not tested: the base weights are quantized differently (GGUF `Q4_K_M` vs MLX 4-bit), and the adapter is stored in f16.

## Other runtimes

| Runtime | Status |
| :--- | :--- |
| llama.cpp | <span class="status status--measured">Measured</span>, this page |
| vLLM | <span class="status status--built">Built</span>. vLLM 0.34 reports LoRA support for this model class, and `scripts/eval_lora_vllm.py` runs the same benchmark. It has not run on a GPU yet. |
| Ollama | Not possible. Ollama no longer loads LoRA adapters (`LoRA adapters are no longer supported` in 0.40.17). The soul would have to be merged into a full copy of the model, about 23 GB per soul. |
| Hub souls, anywhere | Not exportable yet. They steer the model's internal states, which these runtimes don't expose. llama.cpp control vectors could carry part of a hub soul; untested. |

The export also knows the layer names for Gemma-4-26B-A4B, but no Gemma-4 soul has been exported and run outside Imprint yet.
