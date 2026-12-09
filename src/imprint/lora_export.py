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

from imprint.config import PROJ_NAMES, SHORT_ALIGN_NAMES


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
    "mlx-community/Llama-3.2-3B-Instruct-4bit": HFTarget(
        base_model_id="meta-llama/Llama-3.2-3B-Instruct",
        num_hidden_layers=28,
        module_template="model.layers.{layer}.mlp.{proj}",
    ),
    "mlx-community/Qwen3-1.7B-4bit": HFTarget(
        base_model_id="Qwen/Qwen3-1.7B",
        num_hidden_layers=28,
        module_template="model.layers.{layer}.mlp.{proj}",
    ),
    "Qwen/Qwen3-1.7B": HFTarget(
        base_model_id="Qwen/Qwen3-1.7B",
        num_hidden_layers=28,
        module_template="model.layers.{layer}.mlp.{proj}",
    ),
    "Qwen/Qwen3-8B": HFTarget(
        base_model_id="Qwen/Qwen3-8B",
        num_hidden_layers=36,
        module_template="model.layers.{layer}.mlp.{proj}",
    ),
    "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit": HFTarget(
        base_model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        num_hidden_layers=48,
        module_template="model.layers.{layer}.self_attn.{proj}",
    ),
}


def _linear(params: dict[str, np.ndarray], name: str, x: np.ndarray) -> np.ndarray:
    return x @ params[f"{name}.weight"].T + params[f"{name}.bias"]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _layer_prefix(target: HFTarget) -> str:
    """Extract the `...layers.{layer}` prefix from `target.module_template`."""
    marker = ".{layer}."
    idx = target.module_template.find(marker)
    if idx != -1:
        return target.module_template[: idx + len(marker) - 1]
    return target.module_template.rsplit(".", 2)[0]


def materialize_lora(
    params: dict[str, np.ndarray],
    *,
    meta: dict[str, object] | None = None,
) -> list[tuple[int, str, np.ndarray, np.ndarray]]:
    """Return `(relative_layer, proj_name, A [in, r], B [r, out])` for every adapted projection.

    Mirrors `PorTALCore.generate_canonical` and `ModelAlignment.map_slot` in float64.
    """
    return [
        (rel, proj, a, b)
        for rel, _kind, proj, a, b in materialize_lora_slots(params, meta=meta)
    ]


def materialize_lora_slots(
    params: dict[str, np.ndarray],
    *,
    meta: dict[str, object] | None = None,
) -> list[tuple[int, str, str, np.ndarray, np.ndarray]]:
    """Return `(relative_layer, module_kind, proj_name, A [in, r], B [r, out])` for every slot."""
    p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    z = p["z_user"]
    layer_emb, proj_emb = p["core.layer_emb"], p["core.proj_emb"]
    num_layers, n_proj = layer_emb.shape[0], proj_emb.shape[0]
    p_in_key = next((k for k in p if k.startswith("alignment.p_in_")), None)
    if p_in_key is None:
        raise ValueError("Bundle is missing alignment.p_in_* tensors")
    canonical_dim = p[p_in_key].shape[1]

    raw_slots = meta.get("slots") if isinstance(meta, dict) else None
    raw_proj_names = meta.get("proj_names") if isinstance(meta, dict) else None
    if isinstance(raw_slots, list) and isinstance(raw_proj_names, list):
        proj_to_idx = {str(name): i for i, name in enumerate(raw_proj_names)}
        slot_entries = [
            (int(s[0]), str(s[1]), str(s[2]), str(s[3])) for s in raw_slots
        ]
        layer_idx = np.array([s[0] for s in slot_entries], dtype=np.int64)
        proj_idx = np.array([proj_to_idx[s[2]] for s in slot_entries], dtype=np.int64)
    else:
        if n_proj > len(PROJ_NAMES):
            raise ValueError(
                f"Bundle has {n_proj} projection types; metadata JSON with 'slots' and 'proj_names' is required"
            )
        slot_entries = [
            (rel, "mlp", PROJ_NAMES[pj], SHORT_ALIGN_NAMES[PROJ_NAMES[pj]])
            for rel in range(num_layers)
            for pj in range(n_proj)
        ]
        layer_idx = np.repeat(np.arange(num_layers), n_proj)
        proj_idx = np.tile(np.arange(n_proj), num_layers)

    gamma = _linear(p, "core.film_gamma", z)
    beta = _linear(p, "core.film_beta", z)
    h = (layer_emb[layer_idx] + proj_emb[proj_idx]) * (1.0 + gamma) + beta
    h = _silu(_linear(p, "core.trunk_fc1", h))
    h = _silu(_linear(p, "core.trunk_fc2", h))

    rank = p["core.head_a.weight"].shape[0] // canonical_dim
    num_slots = len(slot_entries)
    a_hat = _linear(p, "core.head_a", h).reshape(num_slots, canonical_dim, rank)
    b_hat = _linear(p, "core.head_b", h).reshape(num_slots, rank, canonical_dim)

    out: list[tuple[int, str, str, np.ndarray, np.ndarray]] = []
    for slot, (rel_layer, kind, name, align_key) in enumerate(slot_entries):
        p_in = p[f"alignment.p_in_{align_key}"]
        p_out = p[f"alignment.p_out_{align_key}"]
        out.append((rel_layer, kind, name, p_in @ a_hat[slot], b_hat[slot] @ p_out))
    return out


def export_peft_lora(
    bundle_npz: Path,
    out_dir: Path,
    *,
    model_id: str,
    alpha: float | None = None,
    allow_drop_router_bias: bool = False,
) -> dict[str, object]:
    """Write a PEFT LoRA adapter for the Hugging Face checkpoint behind `model_id`.

    Reads `alpha` from the sibling `.json` metadata when not explicitly passed, and refuses to
    silently drop non-zero trained `router_bias` unless `allow_drop_router_bias=True`.
    """
    from safetensors.numpy import save_file

    target = HF_TARGETS.get(model_id)
    if target is None:
        known = ", ".join(HF_TARGETS)
        raise ValueError(f"No Hugging Face checkpoint is known for {model_id}. Known models: {known}")

    with np.load(bundle_npz) as npz:
        params = {k: npz[k] for k in npz.files}
    meta_path = bundle_npz.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    resolved_alpha = (
        float(alpha)
        if alpha is not None
        else float(meta["alpha"])
        if isinstance(meta, dict) and "alpha" in meta
        else 8.0
    )
    router_bias = params.get("alignment.router_bias")
    dropped_router_bias = bool(router_bias is not None and np.any(np.asarray(router_bias) != 0))
    if dropped_router_bias and not allow_drop_router_bias:
        raise ValueError(
            "Bundle contains non-zero alignment.router_bias, which PEFT LoRA cannot represent. "
            "Pass allow_drop_router_bias=True (or --allow-drop-router-bias) to export the LoRA weights without router bias."
        )
    slots = materialize_lora_slots(params, meta=meta)
    num_layers = max(s[0] for s in slots) + 1
    first_layer = target.num_hidden_layers - num_layers
    rank = int(slots[0][3].shape[1])
    prefix_tmpl = _layer_prefix(target)

    tensors: dict[str, np.ndarray] = {}
    target_modules: list[str] = []
    is_shared_expert_moe = ".shared_expert." in target.module_template
    for rel_layer, kind, proj, a_mat, b_mat in slots:
        abs_layer = first_layer + rel_layer
        if kind == "mlp":
            module = target.module_template.format(layer=abs_layer, proj=proj)
            tm_entry = f"shared_expert.{proj}" if is_shared_expert_moe else f"mlp.{proj}"
        else:
            module = f"{prefix_tmpl.format(layer=abs_layer)}.{kind}.{proj}"
            tm_entry = f"{kind}.{proj}"
        tensors[f"base_model.model.{module}.lora_A.weight"] = np.ascontiguousarray(a_mat.T, dtype=np.float32)
        tensors[f"base_model.model.{module}.lora_B.weight"] = np.ascontiguousarray(b_mat.T, dtype=np.float32)
        if tm_entry not in target_modules:
            target_modules.append(tm_entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": target.base_model_id,
        "r": rank,
        "lora_alpha": resolved_alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "target_modules": target_modules,
        "layers_to_transform": list(range(first_layer, target.num_hidden_layers)),
        "layers_pattern": "layers",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return {
        "base_model": target.base_model_id,
        "layers": [first_layer, target.num_hidden_layers - 1],
        "modules": len(slots),
        "rank": rank,
        "lora_alpha": resolved_alpha,
        "dropped_router_bias": dropped_router_bias,
        "params": int(sum(t.size for t in tensors.values())),
    }


def export_cartridge_to_peft(
    cartridge_path: Path,
    out_dir: Path,
    *,
    allow_drop_router_bias: bool = False,
) -> dict[str, object]:
    """Export a v1 `.soul` cartridge directly to a PEFT LoRA directory (no MLX required)."""
    from safetensors.numpy import save_file

    from imprint.cartridge import inspect_cartridge, read_portal

    art = inspect_cartridge(cartridge_path)
    portal, weights = read_portal(cartridge_path)
    target = HF_TARGETS.get(art.base.model_id)
    if target is None:
        known = ", ".join(HF_TARGETS)
        raise ValueError(f"No Hugging Face checkpoint is known for {art.base.model_id}. Known models: {known}")

    rb = weights.get("alignment.router_bias")
    dropped_router_bias = bool(rb is not None and np.any(rb != 0.0))
    if dropped_router_bias and not allow_drop_router_bias:
        raise ValueError(
            "Cartridge contains non-zero alignment.router_bias, which PEFT LoRA cannot represent. "
            "Pass allow_drop_router_bias=True (or --allow-drop-router-bias) to export without router bias."
        )

    meta = {
        "proj_names": list(portal.proj_names),
        "slots": [
            [s.layer_idx - portal.first_layer, s.module_kind, s.proj_name, s.align_key]
            for s in portal.slots
        ],
    }
    slots = materialize_lora_slots(weights, meta=meta)
    prefix_tmpl = _layer_prefix(target)
    is_shared_expert_moe = ".shared_expert." in target.module_template
    tensors: dict[str, np.ndarray] = {}
    target_modules: list[str] = []
    abs_layers: list[int] = []
    for rel_layer, kind, proj, a_mat, b_mat in slots:
        abs_layer = portal.first_layer + rel_layer
        abs_layers.append(abs_layer)
        if kind == "mlp":
            module = target.module_template.format(layer=abs_layer, proj=proj)
            tm_entry = f"shared_expert.{proj}" if is_shared_expert_moe else f"mlp.{proj}"
        else:
            module = f"{prefix_tmpl.format(layer=abs_layer)}.{kind}.{proj}"
            tm_entry = f"{kind}.{proj}"
        tensors[f"base_model.model.{module}.lora_A.weight"] = np.ascontiguousarray(a_mat.T, dtype=np.float32)
        tensors[f"base_model.model.{module}.lora_B.weight"] = np.ascontiguousarray(b_mat.T, dtype=np.float32)
        if tm_entry not in target_modules:
            target_modules.append(tm_entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    layers_sorted = sorted(set(abs_layers))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": target.base_model_id,
        "r": portal.rank,
        "lora_alpha": portal.alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "target_modules": target_modules,
        "layers_to_transform": layers_sorted,
        "layers_pattern": "layers",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return {
        "base_model": target.base_model_id,
        "layers": [layers_sorted[0], layers_sorted[-1]],
        "modules": len(slots),
        "rank": portal.rank,
        "lora_alpha": portal.alpha,
        "dropped_router_bias": dropped_router_bias,
        "params": int(sum(t.size for t in tensors.values())),
    }
