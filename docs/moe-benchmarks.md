# Native MoE Benchmark Results (Apple M4 Pro 48 GB, MLX 4-bit)

Generated at `2026-11-27 01:11:14 CET` on Apple M4 Pro 48 GB Unified Memory (MLX 0.32.5 / mlx-lm 0.32.2) (`$0` local compute). Trained on **36 voice examples** and scored on **8 unseen held-out scenarios** + 6 generic QA checks.

## Headline Comparison

| Model | Role | Arm | Held-Out NLL ↓ | Style Rubric ↑ | Generic QA ↑ | Prompt Tokens ↓ | Decode tok/s | Peak RAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `base_minimal_prompt` | **2.861** | **0.50** | 0.83 | 40 | 85.2 | 29.2 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `markdown_prompt_control` | **2.475** | **1.00** | 1.00 | 155 | 67.0 | 29.2 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `shared_expert_portal` | **2.104** | **0.94** | 1.00 | 40 | 67.4 | 29.2 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `portal_plus_router_bias` | **2.103** | **0.94** | 1.00 | 40 | 68.5 | 29.2 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `base_minimal_prompt` | **4.518** | **0.56** | 1.00 | 42 | 66.1 | 21.8 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `markdown_prompt_control` | **3.875** | **1.00** | 1.00 | 155 | 51.7 | 21.8 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `shared_expert_portal` | **2.564** | **0.91** | 1.00 | 42 | 49.6 | 21.8 GB |

## Portability & Footprint Verification

- **`mlx-community/Qwen3.6-35B-A3B-4bit`**: portable `z_user` = **1024 bytes (1 KB)**, shared-expert LoRA = **0.94 MiB** (BF16), routed experts frozen = **256**, adapter-OFF NLL drift = `0.0`
- **`lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit`**: portable `z_user` = **1024 bytes (1 KB)**, shared-expert LoRA = **1.80 MiB** (BF16), routed experts frozen = **128**, adapter-OFF NLL drift = `0.0`, frozen `z_user` max diff on cross-family port = `0.0`
