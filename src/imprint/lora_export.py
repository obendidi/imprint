"""Export a trained soul as a standard PEFT LoRA adapter for the original Hugging Face model.

The trained adapter bundle (`active_imprint.npz`) holds the soul (`z_user`), the generator core and
the per-model alignment. This module runs the generator in NumPy, so the export needs no MLX, and
writes `adapter_model.safetensors` plus `adapter_config.json`. Runtimes that load PEFT adapters
(vLLM, Hugging Face PEFT, llama.cpp after conversion) can then apply the soul to the base model.

Imprint applies `delta = scaling * (x @ A) @ B` with `A: [in, r]` and `B: [r, out]`. PEFT stores
`lora_A.weight: [r, in]` and `lora_B.weight: [out, r]` and scales by `lora_alpha / r`, so the export
writes the transposes and keeps `lora_alpha = alpha`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class HFTarget:
    """Where the adapted projections live in the original Hugging Face checkpoint."""

    base_model_id: str
    num_hidden_layers: int
    module_template: str  # formatted with `layer` and `proj`


# MLX model id -> the Hugging Face checkpoint it was quantized from.
HF_TARGETS: dict[str, HFTarget] = {
    "mlx-community/Qwen3.6-35B-A3B-4bit": HFTarget(
        base_model_id="Qwen/Qwen3.6-35B-A3B",
        num_hidden_layers=40,
        module_template="model.language_model.layers.{layer}.mlp.shared_expert.{proj}",
    ),
    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit": HFTarget(
        base_model_id="google/gemma-4-26B-A4B-it",
        num_hidden_layers=30,
        module_template="model.language_model.layers.{layer}.mlp.{proj}",
    ),
}


def _linear(params: dict[str, np.ndarray], name: str, x: np.ndarray) -> np.ndarray:
    return x @ params[f"{name}.weight"].T + params[f"{name}.bias"]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def materialize_lora(params: dict[str, np.ndarray]) -> list[tuple[int, str, np.ndarray, np.ndarray]]:
    """Return `(relative_layer, proj_name, A [in, r], B [r, out])` for every adapted projection.

    Mirrors `PorTALCore.generate_canonical` and `ModelAlignment.map_slot` in float64.
    """
    p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    z = p["z_user"]
    layer_emb, proj_emb = p["core.layer_emb"], p["core.proj_emb"]
    num_layers, n_proj = layer_emb.shape[0], proj_emb.shape[0]
    canonical_dim = p["alignment.p_in_gate"].shape[1]

    gamma = _linear(p, "core.film_gamma", z)
    beta = _linear(p, "core.film_beta", z)
    layer_idx = np.repeat(np.arange(num_layers), n_proj)
    proj_idx = np.tile(np.arange(n_proj), num_layers)
    h = (layer_emb[layer_idx] + proj_emb[proj_idx]) * (1.0 + gamma) + beta
    h = _silu(_linear(p, "core.trunk_fc1", h))
    h = _silu(_linear(p, "core.trunk_fc2", h))

    rank = p["core.head_a.weight"].shape[0] // canonical_dim
    a_hat = _linear(p, "core.head_a", h).reshape(num_layers * n_proj, canonical_dim, rank)
    b_hat = _linear(p, "core.head_b", h).reshape(num_layers * n_proj, rank, canonical_dim)

    short = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
    out: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    for slot in range(num_layers * n_proj):
        rel_layer, proj = divmod(slot, n_proj)
        name = PROJ_NAMES[proj]
        p_in = p[f"alignment.p_in_{short[name]}"]
        p_out = p[f"alignment.p_out_{short[name]}"]
        out.append((rel_layer, name, p_in @ a_hat[slot], b_hat[slot] @ p_out))
    return out


def export_peft_lora(
    bundle_npz: Path,
    out_dir: Path,
    *,
    model_id: str,
    alpha: float = 8.0,
) -> dict[str, object]:
    """Write a PEFT LoRA adapter for the Hugging Face checkpoint behind `model_id`.

    Raises `ValueError` when `model_id` has no known Hugging Face checkpoint.
    """
    from safetensors.numpy import save_file

    target = HF_TARGETS.get(model_id)
    if target is None:
        known = ", ".join(HF_TARGETS)
        raise ValueError(f"No Hugging Face checkpoint is known for {model_id}. Known models: {known}")

    with np.load(bundle_npz) as npz:
        params = {k: npz[k] for k in npz.files}
    slots = materialize_lora(params)
    num_layers = max(s[0] for s in slots) + 1
    first_layer = target.num_hidden_layers - num_layers
    rank = int(slots[0][2].shape[1])

    tensors: dict[str, np.ndarray] = {}
    for rel_layer, proj, a_mat, b_mat in slots:
        module = target.module_template.format(layer=first_layer + rel_layer, proj=proj)
        tensors[f"base_model.model.{module}.lora_A.weight"] = np.ascontiguousarray(a_mat.T, dtype=np.float32)
        tensors[f"base_model.model.{module}.lora_B.weight"] = np.ascontiguousarray(b_mat.T, dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": target.base_model_id,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "target_modules": list(PROJ_NAMES),
        "layers_to_transform": list(range(first_layer, target.num_hidden_layers)),
        "layers_pattern": "layers",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return {
        "base_model": target.base_model_id,
        "layers": [first_layer, target.num_hidden_layers - 1],
        "modules": len(slots),
        "rank": rank,
        "lora_alpha": alpha,
        "params": int(sum(t.size for t in tensors.values())),
    }
