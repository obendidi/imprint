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
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from imprint.config import (
    BUNDLE_SCHEMA_VERSION,
    CANONICAL_PROJ_NAMES,
    LINEAR_ATTN_PROJS,
    PROJ_NAMES,
    SELF_ATTN_PROJS,
    SHORT_ALIGN_NAMES,
)

_SHORT_ALIGN_NAMES = SHORT_ALIGN_NAMES


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    target = path.with_suffix(".npz")
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    target = path.with_suffix(".json")
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.json")
    try:
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def resolve_align_keys(specs: list[TargetSpec]) -> list[TargetSpec]:
    """Assign each spec a unique `align_key`, disambiguating projections whose shape varies by layer."""
    shapes_per_proj: dict[str, set[tuple[int, int]]] = {}
    for sp in specs:
        shapes_per_proj.setdefault(sp.proj_name, set()).add((sp.in_features, sp.out_features))
    resolved: list[TargetSpec] = []
    for sp in specs:
        if sp.align_key:
            resolved.append(sp)
            continue
        base = _SHORT_ALIGN_NAMES.get(sp.proj_name, sp.proj_name)
        key = base if len(shapes_per_proj[sp.proj_name]) == 1 else f"{base}_{sp.in_features}x{sp.out_features}"
        resolved.append(
            TargetSpec(
                slot=sp.slot,
                layer_idx=sp.layer_idx,
                rel_layer=sp.rel_layer,
                proj_name=sp.proj_name,
                in_features=sp.in_features,
                out_features=sp.out_features,
                module_kind=sp.module_kind,
                align_key=key,
            )
        )
    return resolved


@dataclass(frozen=True)
class TargetSpec:
    """Describes one adapted linear projection inside a target MoE/dense model."""

    slot: int
    layer_idx: int
    rel_layer: int  # 0 .. (n_layers - 1)
    proj_name: str  # "gate_proj" | "up_proj" | "down_proj" | attention/linear_attn projections
    in_features: int
    out_features: int
    module_kind: str = "mlp"  # "mlp" | "self_attn" | "linear_attn"
    align_key: str = ""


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
    """Resolve the real mutable decoder layers list across MLX Qwen3.5/3.6 MoE, Gemma4, and Llama/dense."""
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
        if hasattr(lm, "layers") and isinstance(lm.layers, list):
            return lm.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers") and isinstance(model.layers, list):
        return model.layers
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


def _detach_tree(obj: Any) -> Any:
    """Recursively detach `mx.array` leaves (handles tensor and Gemma-4 tuple outputs)."""
    if isinstance(obj, mx.array):
        return mx.stop_gradient(obj)
    if isinstance(obj, tuple):
        return tuple(_detach_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_tree(x) for x in obj]
    return obj


class StopGradLayerWrapper(nn.Module):
    """Detaches autograd before the first adapted layer so frozen prefix layers keep zero activations."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _detach_tree(self.base(*args, **kwargs))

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
        specs: list[TargetSpec] | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.canonical_dim = canonical_dim
        self.rank = rank
        self.num_layers = num_layers
        if specs is None:
            self.proj_names: tuple[str, ...] = PROJ_NAMES
            self.num_slots = num_layers * len(PROJ_NAMES)
            self._slot_layer_ids: tuple[int, ...] = tuple(
                rel for rel in range(num_layers) for _ in range(len(PROJ_NAMES))
            )
            self._slot_proj_ids: tuple[int, ...] = tuple(
                p for _ in range(num_layers) for p in range(len(PROJ_NAMES))
            )
        else:
            seen_projs = {sp.proj_name for sp in specs}
            if seen_projs <= set(PROJ_NAMES):
                self.proj_names = PROJ_NAMES
            else:
                extras = tuple(
                    dict.fromkeys(
                        sp.proj_name for sp in specs if sp.proj_name not in CANONICAL_PROJ_NAMES
                    )
                )
                self.proj_names = (*CANONICAL_PROJ_NAMES, *extras)
            proj_to_idx = {name: i for i, name in enumerate(self.proj_names)}
            self.num_slots = len(specs)
            self._slot_layer_ids = tuple(sp.rel_layer for sp in specs)
            self._slot_proj_ids = tuple(proj_to_idx[sp.proj_name] for sp in specs)

        # Learned embeddings for relative depth (0..num_layers-1) and projection kind
        self.layer_emb = mx.random.normal((num_layers, hidden_dim)) * 0.02
        self.proj_emb = mx.random.normal((len(self.proj_names), hidden_dim)) * 0.02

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
        layer_idx = mx.array(self._slot_layer_ids, dtype=mx.int32)
        proj_idx = mx.array(self._slot_proj_ids, dtype=mx.int32)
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
    (disambiguated by shape when needed, e.g. Gemma-4 sliding vs global attention), keeping
    alignment parameter count compact and fast to refit when porting `z_user` to a new model family.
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

        resolved = resolve_align_keys(specs)
        shape_by_key: dict[str, tuple[int, int]] = {}
        shape_by_proj: dict[str, tuple[int, int]] = {}
        for sp in resolved:
            shape_by_key.setdefault(sp.align_key, (sp.in_features, sp.out_features))
            shape_by_proj.setdefault(sp.proj_name, (sp.in_features, sp.out_features))

        self.align_shapes = shape_by_key
        self.proj_shapes = shape_by_proj
        for key, (in_dim, out_dim) in shape_by_key.items():
            setattr(
                self,
                f"p_in_{key}",
                mx.random.normal((in_dim, canonical_dim)) * (1.0 / math.sqrt(in_dim)),
            )
            setattr(self, f"p_out_{key}", mx.zeros((canonical_dim, out_dim)))

        # Optional per-user router bias [num_layers, num_experts] initialized to exact 0
        self.router_bias = (
            mx.zeros((num_layers, num_experts)) if num_experts > 0 else mx.zeros((num_layers, 1))
        )

    def map_slot(
        self,
        proj_name: str,
        a_hat: mx.array,
        b_hat: mx.array,
        align_key: str | None = None,
    ) -> tuple[mx.array, mx.array]:
        key = align_key or _SHORT_ALIGN_NAMES.get(proj_name, proj_name)
        p_in = getattr(self, f"p_in_{key}")
        p_out = getattr(self, f"p_out_{key}")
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
        alpha: float = 8.0,
        use_router_bias: bool = False,
    ) -> None:
        super().__init__()
        resolved = resolve_align_keys(specs)
        self.specs = resolved
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.canonical_dim = canonical_dim
        self.rank = rank
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.alpha = float(alpha)
        self.use_router_bias = bool(use_router_bias and num_experts > 0)

        # The 1 KB portable user "soul" vector (256 float32 = 1,024 bytes)
        self.z_user = mx.random.normal((latent_dim,)) * 0.02
        self.core = PorTALCore(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            canonical_dim=canonical_dim,
            rank=rank,
            num_layers=num_layers,
            specs=resolved,
        )
        self.alignment = ModelAlignment(
            resolved,
            canonical_dim=canonical_dim,
            num_experts=num_experts,
            num_layers=num_layers,
        )
        align_groups: dict[str, list[int]] = {}
        for sp in resolved:
            align_groups.setdefault(sp.align_key, []).append(sp.slot)
        self._align_groups: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
            (k, tuple(v)) for k, v in align_groups.items()
        )

    def materialize_slots(self, *, dtype: mx.Dtype | None = None) -> list[tuple[mx.array, mx.array]]:
        """Materialize `(A, B)` for every adapted slot using one batched matmul per `align_key`."""
        a_hats, b_hats = self.core.generate_canonical(self.z_user)
        slots: list[tuple[mx.array, mx.array] | None] = [None] * len(self.specs)
        for key, slot_idxs in self._align_groups:
            p_in = getattr(self.alignment, f"p_in_{key}")
            p_out = getattr(self.alignment, f"p_out_{key}")
            if len(slot_idxs) == 1:
                sl = slot_idxs[0]
                a_m = p_in @ a_hats[sl]
                b_m = b_hats[sl] @ p_out
                if dtype is not None:
                    a_m = a_m.astype(dtype)
                    b_m = b_m.astype(dtype)
                slots[sl] = (a_m, b_m)
            else:
                idx_arr = mx.array(slot_idxs, dtype=mx.int32)
                a_g = p_in[None, :, :] @ a_hats[idx_arr]
                b_g = b_hats[idx_arr] @ p_out[None, :, :]
                if dtype is not None:
                    a_g = a_g.astype(dtype)
                    b_g = b_g.astype(dtype)
                for j, sl in enumerate(slot_idxs):
                    slots[sl] = (a_g[j], b_g[j])
        return slots  # type: ignore[return-value]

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
        _atomic_savez(path, flat)
        meta = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "model_id": model_id,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "canonical_dim": self.canonical_dim,
            "rank": self.rank,
            "alpha": self.alpha,
            "use_router_bias": self.use_router_bias,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "proj_names": list(self.core.proj_names),
            "slots": [
                [sp.rel_layer, sp.module_kind, sp.proj_name, sp.align_key] for sp in self.specs
            ],
            "soul_bytes": self.soul_bytes(),
            "lora_bytes_bf16": self.lora_bytes_bf16(),
            "router_bias_bytes_bf16": self.router_bias_bytes_bf16(),
            "metadata": metadata or {},
        }
        _atomic_write_json(path, meta)

    def _remap_proj_emb(
        self,
        saved_emb: np.ndarray,
        saved_proj_names: list[str] | None,
        expected_shape: tuple[int, ...],
    ) -> np.ndarray:
        if saved_proj_names is None:
            if tuple(saved_emb.shape) == expected_shape:
                return saved_emb
            raise ValueError(
                f"Bundle tensor 'core.proj_emb' shape {tuple(saved_emb.shape)} does not match "
                f"adapter shape {expected_shape} and bundle metadata lacks 'proj_names'"
            )
        if list(saved_proj_names) == list(self.core.proj_names) and tuple(saved_emb.shape) == expected_shape:
            return saved_emb
        if saved_emb.ndim != 2 or saved_emb.shape[0] != len(saved_proj_names) or saved_emb.shape[1] != expected_shape[1]:
            raise ValueError(
                f"Bundle tensor 'core.proj_emb' shape {tuple(saved_emb.shape)} is incompatible "
                f"with metadata proj_names ({len(saved_proj_names)}) and hidden_dim ({expected_shape[1]})"
            )
        src_index = {str(name): i for i, name in enumerate(saved_proj_names)}
        used_projs = {sp.proj_name for sp in self.specs}
        missing_projs = sorted(used_projs - set(src_index))
        if missing_projs:
            raise ValueError(
                f"Bundle 'core.proj_emb' is missing embeddings for adapted projections: {missing_projs}"
            )
        remapped = np.array(self.core.proj_emb, copy=True)
        for dst_i, name in enumerate(self.core.proj_names):
            if name in src_index:
                remapped[dst_i] = saved_emb[src_index[name]]
        return remapped

    def load_bundle(self, path: Path, *, load_alignment: bool = True) -> dict[str, Any]:
        path = Path(path)
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        saved_proj_names = meta.get("proj_names") if isinstance(meta.get("proj_names"), list) else None
        expected = dict(nn.utils.tree_flatten(self.parameters()))
        expected_subset = {
            k: v for k, v in expected.items() if load_alignment or not k.startswith("alignment.")
        }
        updates: list[tuple[str, mx.array]] = []
        loaded_keys: set[str] = set()
        with np.load(path.with_suffix(".npz")) as npz:
            for k in npz.files:
                if not load_alignment and k.startswith("alignment."):
                    continue
                if k not in expected_subset:
                    raise ValueError(f"Unexpected bundle tensor {k!r} in {path.with_suffix('.npz')}")
                arr = npz[k]
                exp_shape = tuple(expected_subset[k].shape)
                if k == "core.proj_emb":
                    arr = self._remap_proj_emb(arr, saved_proj_names, exp_shape)
                elif tuple(arr.shape) != exp_shape:
                    raise ValueError(
                        f"Bundle tensor {k!r} shape {tuple(arr.shape)} does not match "
                        f"adapter shape {exp_shape}"
                    )
                updates.append((k, mx.array(arr)))
                loaded_keys.add(k)
        missing = sorted(set(expected_subset) - loaded_keys)
        if missing:
            raise ValueError(
                f"Bundle {path.with_suffix('.npz')} is missing adapter tensors: {missing}"
            )
        self.load_weights(updates, strict=False)
        if "alpha" in meta:
            self.alpha = float(meta["alpha"])
        if load_alignment and "use_router_bias" in meta:
            self.use_router_bias = bool(meta["use_router_bias"]) and self.num_experts > 0
        return meta

    def export_soul_only(self, path: Path, *, source_model_id: str) -> dict[str, Any]:
        """Export only the portable model-agnostic `z_user` + frozen `PorTALCore`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, np.ndarray] = {}
        for k, v in nn.utils.tree_flatten(self.parameters()):
            if k == "z_user" or k.startswith("core."):
                flat[k] = np.array(v, copy=True)
        _atomic_savez(path, flat)
        meta = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "source_model_id": source_model_id,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "canonical_dim": self.canonical_dim,
            "rank": self.rank,
            "alpha": self.alpha,
            "num_layers": self.num_layers,
            "proj_names": list(self.core.proj_names),
            "soul_bytes": self.soul_bytes(),
            "portable": True,
        }
        _atomic_write_json(path, meta)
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
        self.adapter.alpha = float(alpha)
        self.adapter.use_router_bias = bool(use_router_bias and adapter.num_experts > 0)
        self.enabled: bool = True
        self._cached_slots: list[tuple[mx.array, mx.array, bool]] | None = None

    @property
    def scaling(self) -> float:
        return self.adapter.alpha / float(self.adapter.rank)

    @property
    def use_router_bias(self) -> bool:
        return self.adapter.use_router_bias

    @use_router_bias.setter
    def use_router_bias(self, value: bool) -> None:
        self.adapter.use_router_bias = bool(value and self.adapter.num_experts > 0)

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


def unwrap_portal_from_mlx_model(model: Any) -> None:
    """Restore base linear/router/layer modules wrapped by a prior `attach_portal_to_mlx_model` call."""
    layers = get_model_layers(model)
    for i, layer in enumerate(layers):
        if isinstance(layer, StopGradLayerWrapper):
            layers[i] = layer.base
            layer = layers[i]
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            target = getattr(mlp, "shared_expert", mlp)
            for attr in PROJ_NAMES:
                if hasattr(target, attr):
                    setattr(target, attr, unwrap_base_linear(getattr(target, attr)))
            if hasattr(mlp, "gate"):
                mlp.gate = unwrap_base_router(mlp.gate)
        router = getattr(layer, "router", None)
        if router is not None and hasattr(router, "proj"):
            router.proj = unwrap_base_router(router.proj)
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is not None:
            for attr in SELF_ATTN_PROJS:
                if hasattr(self_attn, attr):
                    setattr(self_attn, attr, unwrap_base_linear(getattr(self_attn, attr)))
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is not None:
            for attr in LINEAR_ATTN_PROJS:
                if hasattr(linear_attn, attr):
                    setattr(linear_attn, attr, unwrap_base_linear(getattr(linear_attn, attr)))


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
    include_attn: bool = False,
) -> PorTALHandle:
    """Attach PorTAL to the shared expert (or shared MLP) — and optionally attention / linear-attention
    projections — of the last N layers of an MLX model.

    All base model weights—including all 128-256 routed experts—stay frozen.
    """
    unwrap_portal_from_mlx_model(model)
    layers = get_model_layers(model)
    n_total = len(layers)
    n_adapt = min(last_n_layers, n_total)
    start_idx = n_total - n_adapt

    specs: list[TargetSpec] = []
    targets: list[tuple[Any, str, Any, int]] = []
    router_refs: list[tuple[int, Any, str]] = []
    num_experts = 0

    for rel_i, layer_idx in enumerate(range(start_idx, n_total)):
        layer = layers[layer_idx]
        target_mod, router_ref = _resolve_shared_mlp_and_router(layer)
        # Support either MLP (gate/up/down) or attention fallback (q/k/v)
        has_mlp = hasattr(target_mod, "gate_proj")
        attr_names = PROJ_NAMES if has_mlp else ("q_proj", "k_proj", "v_proj")
        for attr_name in attr_names:
            base_lin = unwrap_base_linear(getattr(target_mod, attr_name))
            in_dim, out_dim = _get_linear_dims(base_lin)
            slot = len(specs)
            specs.append(
                TargetSpec(
                    slot=slot,
                    layer_idx=layer_idx,
                    rel_layer=rel_i,
                    proj_name=attr_name,
                    in_features=in_dim,
                    out_features=out_dim,
                    module_kind="mlp" if has_mlp else "self_attn",
                )
            )
            targets.append((target_mod, attr_name, base_lin, slot))

        if include_attn:
            for mod_kind, proj_list in (
                ("self_attn", SELF_ATTN_PROJS),
                ("linear_attn", LINEAR_ATTN_PROJS),
            ):
                attn_mod = getattr(layer, mod_kind, None)
                if attn_mod is None or attn_mod is target_mod:
                    continue
                for attr_name in proj_list:
                    if hasattr(attn_mod, attr_name):
                        base_lin = unwrap_base_linear(getattr(attn_mod, attr_name))
                        in_dim, out_dim = _get_linear_dims(base_lin)
                        slot = len(specs)
                        specs.append(
                            TargetSpec(
                                slot=slot,
                                layer_idx=layer_idx,
                                rel_layer=rel_i,
                                proj_name=attr_name,
                                in_features=in_dim,
                                out_features=out_dim,
                                module_kind=mod_kind,
                            )
                        )
                        targets.append((attn_mod, attr_name, base_lin, slot))

        if router_ref is not None:
            r_parent, r_attr = router_ref
            base_r = unwrap_base_router(getattr(r_parent, r_attr))
            _, out_exp = _get_linear_dims(base_r)
            num_experts = max(num_experts, out_exp)
            router_refs.append((rel_i, r_parent, r_attr))

    specs = resolve_align_keys(specs)
    adapter = PorTALAdapter(
        specs,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        canonical_dim=canonical_dim,
        rank=rank,
        num_layers=n_adapt,
        num_experts=num_experts,
        alpha=alpha,
        use_router_bias=use_router_bias,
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

    for parent_mod, attr_name, base_lin, slot in targets:
        setattr(parent_mod, attr_name, ImprintLinear(base_lin, handle, slot))

    for rel_i, r_parent, r_attr in router_refs:
        base_r = unwrap_base_router(getattr(r_parent, r_attr))
        setattr(r_parent, r_attr, BiasedRouterLinear(base_r, handle, rel_i))

    handle.refresh_cache()
    return handle
