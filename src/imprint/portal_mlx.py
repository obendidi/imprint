"""Native Apple Silicon MLX PorTAL Hypernetwork for MoE Shared-Expert & Router Personalization.

Design grounded in 2024-2026 literature:
- Shared-expert rank-8 LoRA in the last N layers leaves all 128-256 routed experts frozen.
- Optional per-user router bias (arXiv:2610.22127, arXiv:2508.19594) adds 4 KiB/user.
- PorTAL factorized hypernetwork (z_user 256-d -> FiLM trunk -> canonical LoRA -> per-model P_in/P_out)
  makes the 1 KB user imprint portable across model families (e.g. Qwen3.6-35B-A3B -> Gemma-4-26B-A4B).
- Exact zero-init (P_out=0, B_head=0, router_bias=0) guarantees ΔW=0 at step 0, and `enabled=False`
  bypasses all adapters for a bit-exact base model path.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class TargetSpec:
    """Describes one adapted linear projection inside a target MoE/dense model."""

    slot: int  # 0 .. (n_layers * 3 - 1)
    layer_idx: int
    rel_layer: int  # 0 .. (n_layers - 1)
    proj_name: str  # "gate_proj" | "up_proj" | "down_proj"
    in_features: int
    out_features: int


def _get_linear_dims(layer: Any) -> tuple[int, int]:
    """Extract (in_features, out_features) from either nn.Linear or nn.QuantizedLinear."""
    if isinstance(layer, nn.QuantizedLinear):
        out_features = int(layer.weight.shape[0])
        in_features = int(layer.weight.shape[1] * 32 // layer.bits)
        return in_features, out_features
    w = layer.weight
    return int(w.shape[1]), int(w.shape[0])


def unwrap_base_linear(layer: Any) -> Any:
    return layer.base if isinstance(layer, ImprintLinear) else layer


def unwrap_base_router(layer: Any) -> Any:
    return layer.base if isinstance(layer, BiasedRouterLinear) else layer


def get_model_layers(model: Any) -> list[Any]:
    """Resolve the decoder layers list across MLX Qwen3.5/3.6 MoE, Gemma4, and dense models."""
    if hasattr(model, "layers") and isinstance(model.layers, list):
        return model.layers
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "layers"):
            layers = lm.layers
            return list(layers) if not isinstance(layers, list) else layers
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(f"Could not locate decoder layers on model type {type(model).__name__}")


def _resolve_shared_mlp_and_router(layer: Any) -> tuple[Any, tuple[Any, str] | None]:
    """Return (shared_mlp_module, (router_parent, router_attr) | None) for one decoder layer."""
    # Qwen3.5 / Qwen3.6 MoE: layer.mlp.shared_expert + layer.mlp.gate
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "shared_expert"):
        router_ref = (mlp, "gate") if hasattr(mlp, "gate") else None
        return mlp.shared_expert, router_ref

    # Gemma-4 MoE: layer.mlp (shared dense FFN) + layer.router.proj
    if mlp is not None and hasattr(mlp, "gate_proj") and hasattr(mlp, "down_proj"):
        router = getattr(layer, "router", None)
        router_ref = (router, "proj") if (router is not None and hasattr(router, "proj")) else None
        return mlp, router_ref

    # Qwen3 MoE without shared expert: fall back to self_attn (q/k/v -> mapped as 3 slots)
    attn = getattr(layer, "self_attn", None)
    if attn is not None and hasattr(attn, "q_proj") and hasattr(attn, "v_proj"):
        router_ref = (mlp, "gate") if (mlp is not None and hasattr(mlp, "gate")) else None
        return attn, router_ref

    raise ValueError(f"Unsupported decoder layer layout: {type(layer).__name__}")


class StopGradLayerWrapper(nn.Module):
    """Detaches autograd before the first adapted layer so frozen prefix layers keep zero activations."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base(*args, **kwargs)
        if isinstance(out, mx.array):
            return mx.stop_gradient(out)
        return out

    def __getattr__(self, name: str) -> Any:
        if name == "base":
            return super().__getattr__(name)
        return getattr(self.base, name)


class ImprintLinear(nn.Module):
    """Wraps a frozen base linear (QuantizedLinear or Linear) with a dynamic PorTAL delta."""

    def __init__(self, base: nn.Module, handle: PorTALHandle, slot: int) -> None:
        super().__init__()
        self.base = base
        self._handle_ref = [handle]  # List avoids MLX registering PorTAL inside base tree
        self._slot = slot

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        handle = self._handle_ref[0]
        if not handle.enabled:
            return base_out
        a_mat, b_mat, prescaled = handle.get_slot_ab(self._slot)
        # x: [..., in_dim], a_mat: [in_dim, rank], b_mat: [rank, out_dim]
        x_in = x if x.dtype == a_mat.dtype else x.astype(a_mat.dtype)
        delta = (x_in @ a_mat) @ b_mat
        if not prescaled:
            delta = handle.scaling * delta
        return base_out + (delta if delta.dtype == base_out.dtype else delta.astype(base_out.dtype))


class BiasedRouterLinear(nn.Module):
    """Wraps a frozen MoE router linear with a tiny learnable per-user bias (4 KiB total)."""

    def __init__(self, base: nn.Module, handle: PorTALHandle, rel_layer: int) -> None:
        super().__init__()
        self.base = base
        self._handle_ref = [handle]
        self._rel_layer = rel_layer

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.base(x)
        handle = self._handle_ref[0]
        if not handle.enabled or not handle.use_router_bias:
            return logits
        bias = handle.get_router_bias(self._rel_layer)
        return logits + bias.astype(logits.dtype)


class PorTALCore(nn.Module):
    """Model-agnostic shared hypernetwork trunk: z_user (256-d) -> canonical rank-r LoRA."""

    def __init__(
        self,
        *,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        canonical_dim: int = 128,
        rank: int = 8,
        num_layers: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.canonical_dim = canonical_dim
        self.rank = rank
        self.num_layers = num_layers
        self.num_slots = num_layers * len(PROJ_NAMES)

        # Learned embeddings for relative depth (0..num_layers-1) and projection kind (gate/up/down)
        self.layer_emb = mx.random.normal((num_layers, hidden_dim)) * 0.02
        self.proj_emb = mx.random.normal((len(PROJ_NAMES), hidden_dim)) * 0.02

        # FiLM conditioning from z_user
        self.film_gamma = nn.Linear(latent_dim, hidden_dim)
        self.film_beta = nn.Linear(latent_dim, hidden_dim)
        self.trunk_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.trunk_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Canonical LoRA heads: A_hat [canonical_dim, rank], B_hat [rank, canonical_dim]
        # Keep head_b non-zero so ModelAlignment.p_out=0 gives exact ΔW=0 without a 0@0 saddle point.
        self.head_a = nn.Linear(hidden_dim, canonical_dim * rank)
        self.head_b = nn.Linear(hidden_dim, rank * canonical_dim)
        self.head_a.weight = mx.random.normal(self.head_a.weight.shape) * 0.02
        self.head_a.bias = mx.zeros_like(self.head_a.bias)
        self.head_b.weight = mx.random.normal(self.head_b.weight.shape) * 0.02
        self.head_b.bias = mx.zeros_like(self.head_b.bias)

    def generate_canonical(self, z_user: mx.array) -> tuple[mx.array, mx.array]:
        """Return (A_hat [num_slots, canonical_dim, rank], B_hat [num_slots, rank, canonical_dim])."""
        gamma = self.film_gamma(z_user)  # [hidden_dim]
        beta = self.film_beta(z_user)  # [hidden_dim]

        # Build slot conditioning vectors [num_slots, hidden_dim]
        layer_idx = mx.repeat(mx.arange(self.num_layers), len(PROJ_NAMES))
        proj_idx = mx.tile(mx.arange(len(PROJ_NAMES)), (self.num_layers,))
        slot_emb = self.layer_emb[layer_idx] + self.proj_emb[proj_idx]

        h = slot_emb * (1.0 + gamma) + beta
        h = nn.silu(self.trunk_fc1(h))
        h = nn.silu(self.trunk_fc2(h))

        a_hat = self.head_a(h).reshape(self.num_slots, self.canonical_dim, self.rank)
        b_hat = self.head_b(h).reshape(self.num_slots, self.rank, self.canonical_dim)
        return a_hat, b_hat


class ModelAlignment(nn.Module):
    """Thin model-specific projection lifting canonical (A_hat, B_hat) into target model dims.

    For a single base model, `P_in` and `P_out` share per-projection-kind linear maps across layers
    (e.g. gate_proj & up_proj map hidden->inter, down_proj maps inter->hidden), keeping alignment
    parameter count tiny and fast to refit when porting `z_user` to a new model family.
    """

    def __init__(
        self,
        specs: list[TargetSpec],
        canonical_dim: int = 128,
        num_experts: int = 0,
        num_layers: int = 8,
    ) -> None:
        super().__init__()
        self.canonical_dim = canonical_dim
        self.num_layers = num_layers
        self.num_experts = num_experts

        # Group unique (proj_name, in_features, out_features) shapes so alignment stays compact
        shape_by_proj: dict[str, tuple[int, int]] = {}
        for sp in specs:
            shape_by_proj.setdefault(sp.proj_name, (sp.in_features, sp.out_features))

        self.proj_shapes = shape_by_proj
        self.p_in_gate = mx.random.normal((shape_by_proj["gate_proj"][0], canonical_dim)) * (
            1.0 / math.sqrt(shape_by_proj["gate_proj"][0])
        )
        self.p_out_gate = mx.zeros((canonical_dim, shape_by_proj["gate_proj"][1]))

        self.p_in_up = mx.random.normal((shape_by_proj["up_proj"][0], canonical_dim)) * (
            1.0 / math.sqrt(shape_by_proj["up_proj"][0])
        )
        self.p_out_up = mx.zeros((canonical_dim, shape_by_proj["up_proj"][1]))

        self.p_in_down = mx.random.normal((shape_by_proj["down_proj"][0], canonical_dim)) * (
            1.0 / math.sqrt(shape_by_proj["down_proj"][0])
        )
        self.p_out_down = mx.zeros((canonical_dim, shape_by_proj["down_proj"][1]))

        # Optional per-user router bias [num_layers, num_experts] initialized to exact 0
        self.router_bias = (
            mx.zeros((num_layers, num_experts)) if num_experts > 0 else mx.zeros((num_layers, 1))
        )

    def map_slot(
        self, proj_name: str, a_hat: mx.array, b_hat: mx.array
    ) -> tuple[mx.array, mx.array]:
        if proj_name == "gate_proj":
            p_in, p_out = self.p_in_gate, self.p_out_gate
        elif proj_name == "up_proj":
            p_in, p_out = self.p_in_up, self.p_out_up
        else:
            p_in, p_out = self.p_in_down, self.p_out_down
        # p_in: [in_dim, canon], a_hat: [canon, r] -> [in_dim, r]
        # b_hat: [r, canon], p_out: [canon, out_dim] -> [r, out_dim]
        return p_in @ a_hat, b_hat @ p_out


class PorTALAdapter(nn.Module):
    """Complete trainable personalization module: 1 KB `z_user` + `PorTALCore` + `ModelAlignment`."""

    def __init__(
        self,
        specs: list[TargetSpec],
        *,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        canonical_dim: int = 128,
        rank: int = 8,
        num_layers: int = 8,
        num_experts: int = 0,
    ) -> None:
        super().__init__()
        self.specs = specs
        self.latent_dim = latent_dim
        self.rank = rank
        self.num_layers = num_layers
        self.num_experts = num_experts

        # The 1 KB portable user "soul" vector (256 float32 = 1,024 bytes)
        self.z_user = mx.random.normal((latent_dim,)) * 0.02
        self.core = PorTALCore(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            canonical_dim=canonical_dim,
            rank=rank,
            num_layers=num_layers,
        )
        self.alignment = ModelAlignment(
            specs,
            canonical_dim=canonical_dim,
            num_experts=num_experts,
            num_layers=num_layers,
        )

    def materialize_slots(self) -> list[tuple[mx.array, mx.array]]:
        a_hats, b_hats = self.core.generate_canonical(self.z_user)
        slots: list[tuple[mx.array, mx.array]] = []
        for sp in self.specs:
            slots.append(self.alignment.map_slot(sp.proj_name, a_hats[sp.slot], b_hats[sp.slot]))
        return slots

    def soul_bytes(self) -> int:
        return int(self.z_user.size * 4)

    def lora_bytes_bf16(self) -> int:
        total_elems = sum(
            (sp.in_features * self.rank) + (self.rank * sp.out_features) for sp in self.specs
        )
        return total_elems * 2

    def router_bias_bytes_bf16(self) -> int:
        return self.num_layers * self.num_experts * 2

    def freeze_for_user_update(self) -> None:
        """Nightly SDFT mode: update ONLY `z_user` to limit drift."""
        self.freeze()
        self.unfreeze(keys=["z_user"])

    def freeze_for_router_only(self) -> None:
        """Router-bias ablation: update ONLY per-user router bias (4 KiB)."""
        self.freeze()
        self.alignment.unfreeze(keys=["router_bias"])

    def freeze_for_cross_family_port(self) -> None:
        """Porting mode: freeze `z_user` + `core` bitwise; refit ONLY `alignment` on new base."""
        self.freeze()
        self.alignment.unfreeze()

    def unfreeze_all_for_source_fit(self) -> None:
        self.unfreeze()

    def save_bundle(self, path: Path, *, model_id: str, metadata: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, np.ndarray] = {}
        for k, v in nn.utils.tree_flatten(self.parameters()):
            flat[k] = np.array(v, copy=True)
        np.savez(path.with_suffix(".npz"), **flat)
        meta = {
            "model_id": model_id,
            "latent_dim": self.latent_dim,
            "rank": self.rank,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "soul_bytes": self.soul_bytes(),
            "lora_bytes_bf16": self.lora_bytes_bf16(),
            "router_bias_bytes_bf16": self.router_bias_bytes_bf16(),
            "metadata": metadata or {},
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    def load_bundle(self, path: Path, *, load_alignment: bool = True) -> dict[str, Any]:
        path = Path(path)
        npz = np.load(path.with_suffix(".npz"))
        updates: list[tuple[str, mx.array]] = []
        for k in npz.files:
            if not load_alignment and k.startswith("alignment."):
                continue
            updates.append((k, mx.array(npz[k])))
        self.load_weights(updates, strict=False)
        meta_path = path.with_suffix(".json")
        return json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def export_soul_only(self, path: Path, *, source_model_id: str) -> dict[str, Any]:
        """Export only the portable model-agnostic `z_user` + frozen `PorTALCore`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, np.ndarray] = {}
        for k, v in nn.utils.tree_flatten(self.parameters()):
            if k == "z_user" or k.startswith("core."):
                flat[k] = np.array(v, copy=True)
        np.savez(path.with_suffix(".npz"), **flat)
        meta = {
            "source_model_id": source_model_id,
            "latent_dim": self.latent_dim,
            "soul_bytes": self.soul_bytes(),
            "portable": True,
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return meta


class PorTALHandle:
    """Attaches a `PorTALAdapter` to a frozen MLX model with instant bit-exact gating."""

    def __init__(
        self,
        model: Any,
        adapter: PorTALAdapter,
        specs: list[TargetSpec],
        *,
        alpha: float = 8.0,
        use_router_bias: bool = False,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.specs = specs
        self.scaling = alpha / float(adapter.rank)
        self.enabled: bool = True
        self.use_router_bias: bool = use_router_bias
        self._cached_slots: list[tuple[mx.array, mx.array, bool]] | None = None

    def refresh_cache(self, *, inference_dtype: mx.Dtype | None = None) -> None:
        """Pre-materialize `(A, B)` once per forward/generation pass (zero overhead per token).

        When `inference_dtype` is passed (e.g. `mx.bfloat16`), pre-casts and folds `scaling`
        into `B` so autoregressive decoding avoids per-token float32 casts.
        """
        raw = self.adapter.materialize_slots()
        if inference_dtype is not None:
            self._cached_slots = [
                (
                    a.astype(inference_dtype),
                    (b * self.scaling).astype(inference_dtype),
                    True,
                )
                for a, b in raw
            ]
            mx.eval(*[arr for pair in self._cached_slots for arr in pair[:2]])
        else:
            self._cached_slots = [(a, b, False) for a, b in raw]

    def set_training_slots(self, raw_slots: list[tuple[mx.array, mx.array]]) -> None:
        self._cached_slots = [(a, b, False) for a, b in raw_slots]

    def clear_cache(self) -> None:
        self._cached_slots = None

    def get_slot_ab(self, slot: int) -> tuple[mx.array, mx.array, bool]:
        if self._cached_slots is None:
            self.refresh_cache()
        return self._cached_slots[slot]

    def get_router_bias(self, rel_layer: int) -> mx.array:
        return self.adapter.alignment.router_bias[rel_layer]

    def gate(self, enabled: bool) -> None:
        self.enabled = enabled


def attach_portal_to_mlx_model(
    model: Any,
    *,
    last_n_layers: int = 8,
    rank: int = 8,
    latent_dim: int = 256,
    hidden_dim: int = 256,
    canonical_dim: int = 128,
    alpha: float = 8.0,
    use_router_bias: bool = False,
) -> PorTALHandle:
    """Attach PorTAL to the shared expert (or shared MLP) of the last N layers of an MLX model.

    All base model weights—including all 128-256 routed experts—stay frozen.
    """
    layers = get_model_layers(model)
    n_total = len(layers)
    n_adapt = min(last_n_layers, n_total)
    start_idx = n_total - n_adapt

    specs: list[TargetSpec] = []
    router_refs: list[tuple[int, Any, str]] = []
    num_experts = 0

    for rel_i, layer_idx in enumerate(range(start_idx, n_total)):
        layer = layers[layer_idx]
        target_mod, router_ref = _resolve_shared_mlp_and_router(layer)
        # Support either MLP (gate/up/down) or attention fallback (q/k/v)
        attr_map = (
            ("gate_proj", "up_proj", "down_proj")
            if hasattr(target_mod, "gate_proj")
            else ("q_proj", "k_proj", "v_proj")
        )
        for proj_idx, (canon_name, attr_name) in enumerate(zip(PROJ_NAMES, attr_map)):
            base_lin = unwrap_base_linear(getattr(target_mod, attr_name))
            in_dim, out_dim = _get_linear_dims(base_lin)
            slot = rel_i * len(PROJ_NAMES) + proj_idx
            specs.append(
                TargetSpec(
                    slot=slot,
                    layer_idx=layer_idx,
                    rel_layer=rel_i,
                    proj_name=canon_name,
                    in_features=in_dim,
                    out_features=out_dim,
                )
            )
        if router_ref is not None:
            r_parent, r_attr = router_ref
            base_r = unwrap_base_router(getattr(r_parent, r_attr))
            _, out_exp = _get_linear_dims(base_r)
            num_experts = max(num_experts, out_exp)
            router_refs.append((rel_i, r_parent, r_attr))

    adapter = PorTALAdapter(
        specs,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        canonical_dim=canonical_dim,
        rank=rank,
        num_layers=n_adapt,
        num_experts=num_experts,
    )
    handle = PorTALHandle(
        model,
        adapter,
        specs,
        alpha=alpha,
        use_router_bias=use_router_bias and num_experts > 0,
    )

    # Freeze base model completely before installing wrappers
    model.freeze()

    # Detach autograd at the boundary right before the first adapted layer to cut training RAM ~5x
    if start_idx > 0 and not isinstance(layers[start_idx - 1], StopGradLayerWrapper):
        layers[start_idx - 1] = StopGradLayerWrapper(layers[start_idx - 1])

    for rel_i, layer_idx in enumerate(range(start_idx, n_total)):
        layer = layers[layer_idx]
        target_mod, _ = _resolve_shared_mlp_and_router(layer)
        attr_map = (
            ("gate_proj", "up_proj", "down_proj")
            if hasattr(target_mod, "gate_proj")
            else ("q_proj", "k_proj", "v_proj")
        )
        for proj_idx, attr_name in enumerate(attr_map):
            base_lin = unwrap_base_linear(getattr(target_mod, attr_name))
            slot = rel_i * len(PROJ_NAMES) + proj_idx
            setattr(target_mod, attr_name, ImprintLinear(base_lin, handle, slot))

    for rel_i, r_parent, r_attr in router_refs:
        base_r = unwrap_base_router(getattr(r_parent, r_attr))
        setattr(r_parent, r_attr, BiasedRouterLinear(base_r, handle, rel_i))

    handle.refresh_cache()
    return handle
