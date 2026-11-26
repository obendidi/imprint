# Native MoE Benchmark Results (Apple M4 Pro 48 GB, MLX 4-bit)

Generated at `2026-11-27 00:33:56 CET` on Apple Silicon unified memory (`$0` local compute).

## Headline Comparison

| Model | Role | Arm | Held-Out NLL ↓ | Style Rubric ↑ | Generic QA ↑ | Prompt Tokens ↓ | Decode tok/s | Peak RAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `base_minimal_prompt` | **2.777** | **0.56** | 0.83 | 40 | 72.9 | 24.4 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `markdown_prompt_control` | **2.414** | **0.94** | 1.00 | 147 | 61.9 | 24.4 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `shared_expert_portal` | **2.328** | **0.69** | 0.83 | 40 | 38.7 | 24.4 GB |
| `Qwen3.6-35B-A3B-4bit` | primary_source | `portal_plus_router_bias` | **2.340** | **0.69** | 0.83 | 40 | 35.0 | 24.4 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `base_minimal_prompt` | **4.859** | **0.56** | 1.00 | 41 | 44.1 | 17.1 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `markdown_prompt_control` | **4.289** | **1.00** | 1.00 | 147 | 57.6 | 17.1 GB |
| `gemma-4-26B-A4B-it-QAT-MLX-4bit` | cross_family_port_target | `shared_expert_portal` | **3.207** | **0.50** | 1.00 | 41 | 50.7 | 17.1 GB |

## Portability & Footprint Verification

- **`mlx-community/Qwen3.6-35B-A3B-4bit`**: portable `z_user` = **1024 bytes (1 KB)**, shared-expert LoRA = **0.94 MiB** (BF16), routed experts frozen = **256**, adapter-OFF NLL drift = `0.0`
- **`lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit`**: portable `z_user` = **1024 bytes (1 KB)**, shared-expert LoRA = **1.80 MiB** (BF16), routed experts frozen = **128**, adapter-OFF NLL drift = `0.0`, frozen `z_user` max diff on cross-family port = `0.0`
