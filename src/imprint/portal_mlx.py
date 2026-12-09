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

import contextlib
import json
import math
import os
from collections.abc import Iterator, Mapping, Sequence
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
from imprint.contracts import MAX_BLEND_RANK, PortalMeta, make_error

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
        entry = handle.get_slot_ab(self._slot)
        if entry is None:
            return base_out
        a_mat, b_mat, prescaled = entry
        # x: [..., in_dim], a_mat: [in_dim, rank], b_mat: [rank, out_dim]
        x_in = x if x.dtype == a_mat.dtype else x.astype(a_mat.dtype)
        delta = (x_in @ a_mat) @ b_mat
        if not prescaled:
            delta = handle.scaling * delta
        return base_out + (delta if delta.dtype == base_out.dtype else delta.astype(base_out.dtype))


class BiasedRouterLinear(nn.Module):
    """Wraps a frozen MoE router linear with a tiny learnable per-user bias (4 KiB total)."""

    def __init__(
        self, base: nn.Module, handle: PorTALHandle, rel_layer: int, layer_idx: int = -1
    ) -> None:
        super().__init__()
        self.base = base
        self._handle_ref = [handle]
        self._rel_layer = rel_layer
        self._layer_idx = layer_idx

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.base(x)
        handle = self._handle_ref[0]
        if not handle.enabled:
            return logits
        bias = handle.get_router_bias(self._rel_layer, layer_idx=self._layer_idx)
        if bias is None:
            return logits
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


@dataclass(frozen=True)
class MaterializedCartridge:
    """Pre-materialized PorTAL slot matrices aligned to a `PorTALHandle`'s wrapped slots.

    Each non-None slot stores `(A [in, r], B_scaled [r, out])` with `(alpha / rank)` already
    folded into `B_scaled`. Router bias is stored unscaled per physical `layer_idx`.
    """

    slots: tuple[tuple[mx.array, mx.array] | None, ...]
    router_bias: dict[int, mx.array] | None
    rank: int
    alpha: float


class PorTALHandle:
    """Attaches a `PorTALAdapter` to a frozen MLX model with instant bit-exact gating & multi-soul slots."""

    def __init__(
        self,
        model: Any,
        adapter: PorTALAdapter,
        specs: list[TargetSpec],
        *,
        alpha: float = 8.0,
        use_router_bias: bool = False,
        router_layers: dict[int, int] | None = None,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.specs = specs
        self._extra_specs: list[TargetSpec] = []
        self._router_layers: dict[int, int] = dict(router_layers or {})
        self.adapter.alpha = float(alpha)
        self.adapter.use_router_bias = bool(use_router_bias and adapter.num_experts > 0)
        self.enabled: bool = True
        self._cached_slots: list[tuple[mx.array, mx.array, bool]] | None = None
        self._has_override: bool = False
        self._override_slots: list[tuple[mx.array, mx.array, bool] | None] | None = None
        self._override_router_bias: mx.array | Mapping[int, mx.array] | None = None

    @property
    def all_specs(self) -> list[TargetSpec]:
        """All physically wrapped linear slots (trained `specs` followed by lazy serving slots)."""
        if not self._extra_specs:
            return self.specs
        return [*self.specs, *self._extra_specs]

    @property
    def all_specs_signature(self) -> tuple[tuple[int, str, str, int, int], ...]:
        return tuple(
            (sp.layer_idx, sp.module_kind, sp.proj_name, sp.in_features, sp.out_features)
            for sp in self.all_specs
        )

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

    @contextlib.contextmanager
    def use_slots(
        self,
        slots: Sequence[tuple[mx.array, mx.array, bool] | None] | None,
        *,
        router_bias: mx.array | Mapping[int, mx.array] | None = None,
    ) -> Iterator[None]:
        """Temporarily bind pre-materialized or blended slots without mutating `self.adapter`.

        - Passing `slots=None` disables all LoRA and router overrides for a bit-exact base pass.
        - A `None` entry at slot `i` skips the matmul at that projection (zero lazy fallback).
        - `router_bias=None` explicitly suppresses router bias even if `self.use_router_bias` is True.
        """
        n_total = len(self.all_specs)
        if slots is not None and len(slots) != n_total:
            raise make_error(
                "incompatible_layout",
                f"Override slot count ({len(slots)}) does not match wrapped handle slots ({n_total}).",
            )
        prev = (self.enabled, self._has_override, self._override_slots, self._override_router_bias)
        self._has_override = True
        if slots is None:
            self.enabled = False
            self._override_slots = None
            self._override_router_bias = None
        else:
            self.enabled = True
            self._override_slots = list(slots)
            self._override_router_bias = router_bias
        try:
            yield
        finally:
            self.enabled, self._has_override, self._override_slots, self._override_router_bias = prev

    def get_slot_ab(self, slot: int) -> tuple[mx.array, mx.array, bool] | None:
        if self._has_override:
            if self._override_slots is None:
                return None
            return self._override_slots[slot]
        if slot >= len(self.specs):
            return None
        if self._cached_slots is None:
            self.refresh_cache()
        assert self._cached_slots is not None
        return self._cached_slots[slot]

    def get_router_bias(self, rel_layer: int, *, layer_idx: int = -1) -> mx.array | None:
        if self._has_override:
            rb = self._override_router_bias
            if rb is None:
                return None
            if isinstance(rb, Mapping):
                return rb.get(layer_idx)
            if 0 <= rel_layer < int(rb.shape[0]):
                return rb[rel_layer]
            return None
        if not self.use_router_bias or rel_layer < 0:
            return None
        return self.adapter.alignment.router_bias[rel_layer]

    def gate(self, enabled: bool) -> None:
        self.enabled = enabled


def ensure_serving_slots(handle: PorTALHandle, portal: PortalMeta) -> None:
    """Lazily wrap any model projections required by `portal` that `handle` has not wrapped yet.

    Verifies exact `(in_features, out_features)` and router expert width against `handle.model`,
    raising `ImprintError('incompatible_layout')` on any mismatch without touching `handle.adapter`.
    """
    layers = get_model_layers(handle.model)
    existing: dict[tuple[int, str, str], TargetSpec] = {
        (sp.layer_idx, sp.module_kind, sp.proj_name): sp for sp in handle.all_specs
    }
    to_wrap: list[tuple[Any, str, Any, TargetSpec]] = []
    routers_to_wrap: list[tuple[int, Any, str, Any]] = []

    for ps in portal.slots:
        if ps.layer_idx < 0 or ps.layer_idx >= len(layers):
            raise make_error(
                "incompatible_layout",
                f"Cartridge slot layer {ps.layer_idx} out of range for model with {len(layers)} layers.",
            )
        loc = (ps.layer_idx, ps.module_kind, ps.proj_name)
        if loc in existing:
            sp = existing[loc]
            if (sp.in_features, sp.out_features) != (ps.in_features, ps.out_features):
                raise make_error(
                    "incompatible_layout",
                    f"Slot {loc} dimension mismatch: cartridge ({ps.in_features}, {ps.out_features}) "
                    f"!= model ({sp.in_features}, {sp.out_features}).",
                )
            continue
        layer = layers[ps.layer_idx]
        if ps.module_kind == "mlp":
            target_mod, _ = _resolve_shared_mlp_and_router(layer)
        else:
            target_mod = getattr(layer, ps.module_kind, None)
        if target_mod is None or not hasattr(target_mod, ps.proj_name):
            raise make_error(
                "incompatible_layout",
                f"Model layer {ps.layer_idx} lacks projection {ps.module_kind}.{ps.proj_name}.",
            )
        base_lin = unwrap_base_linear(getattr(target_mod, ps.proj_name))
        in_dim, out_dim = _get_linear_dims(base_lin)
        if (in_dim, out_dim) != (ps.in_features, ps.out_features):
            raise make_error(
                "incompatible_layout",
                f"Slot {loc} dimension mismatch: cartridge ({ps.in_features}, {ps.out_features}) "
                f"!= model ({in_dim}, {out_dim}).",
            )
        slot_id = len(handle.all_specs) + len(to_wrap)
        new_sp = TargetSpec(
            slot=slot_id,
            layer_idx=ps.layer_idx,
            rel_layer=-1,
            proj_name=ps.proj_name,
            in_features=in_dim,
            out_features=out_dim,
            module_kind=ps.module_kind,
            align_key=ps.align_key,
        )
        to_wrap.append((target_mod, ps.proj_name, base_lin, new_sp))
        existing[loc] = new_sp

    if portal.router_enabled:
        for rel in range(portal.num_layers):
            layer_idx = portal.first_layer + rel
            if layer_idx < 0 or layer_idx >= len(layers):
                raise make_error(
                    "incompatible_layout",
                    f"Cartridge router layer {layer_idx} out of range for model.",
                )
            layer = layers[layer_idx]
            _, router_ref = _resolve_shared_mlp_and_router(layer)
            if router_ref is None:
                raise make_error(
                    "incompatible_layout",
                    f"Model layer {layer_idx} has no MoE router for router-enabled cartridge.",
                )
            r_parent, r_attr = router_ref
            base_r = unwrap_base_router(getattr(r_parent, r_attr))
            _, out_exp = _get_linear_dims(base_r)
            if out_exp != portal.num_experts:
                raise make_error(
                    "incompatible_layout",
                    f"Router expert count mismatch at layer {layer_idx}: cartridge {portal.num_experts} != model {out_exp}.",
                )
            if layer_idx not in handle._router_layers:
                routers_to_wrap.append((layer_idx, r_parent, r_attr, base_r))

    for target_mod, attr_name, base_lin, new_sp in to_wrap:
        setattr(target_mod, attr_name, ImprintLinear(base_lin, handle, new_sp.slot))
        handle._extra_specs.append(new_sp)
    for layer_idx, r_parent, r_attr, base_r in routers_to_wrap:
        setattr(r_parent, r_attr, BiasedRouterLinear(base_r, handle, rel_layer=-1, layer_idx=layer_idx))
        handle._router_layers[layer_idx] = -1


def materialize_cartridge_for_handle(
    handle: PorTALHandle,
    portal: PortalMeta,
    weights: Mapping[str, np.ndarray],
    *,
    dtype: mx.Dtype = mx.bfloat16,
) -> MaterializedCartridge:
    """Materialize a validated v1 `portal_full` cartridge into handle-aligned `(A, B_scaled)` tensors."""
    ensure_serving_slots(handle, portal)
    loc_to_slot = {
        (sp.layer_idx, sp.module_kind, sp.proj_name): sp.slot for sp in handle.all_specs
    }

    z = mx.array(weights["z_user"], dtype=mx.float32)
    layer_emb = mx.array(weights["core.layer_emb"], dtype=mx.float32)
    proj_emb = mx.array(weights["core.proj_emb"], dtype=mx.float32)

    def _lin(name: str, x: mx.array) -> mx.array:
        w = mx.array(weights[f"{name}.weight"], dtype=mx.float32)
        b = mx.array(weights[f"{name}.bias"], dtype=mx.float32)
        return x @ w.T + b

    proj_to_idx = {name: i for i, name in enumerate(portal.proj_names)}
    layer_ids = mx.array([s.layer_idx - portal.first_layer for s in portal.slots], dtype=mx.int32)
    proj_ids = mx.array([proj_to_idx[s.proj_name] for s in portal.slots], dtype=mx.int32)

    gamma = _lin("core.film_gamma", z)
    beta = _lin("core.film_beta", z)
    h = (layer_emb[layer_ids] + proj_emb[proj_ids]) * (1.0 + gamma) + beta
    h = nn.silu(_lin("core.trunk_fc1", h))
    h = nn.silu(_lin("core.trunk_fc2", h))

    num_slots = len(portal.slots)
    a_hats = _lin("core.head_a", h).reshape(num_slots, portal.canonical_dim, portal.rank)
    b_hats = _lin("core.head_b", h).reshape(num_slots, portal.rank, portal.canonical_dim)

    scale = portal.alpha / float(portal.rank)
    aligned: list[tuple[mx.array, mx.array] | None] = [None] * len(handle.all_specs)
    align_groups: dict[str, list[tuple[int, int]]] = {}
    for ps_idx, ps in enumerate(portal.slots):
        h_slot = loc_to_slot[(ps.layer_idx, ps.module_kind, ps.proj_name)]
        align_groups.setdefault(ps.align_key, []).append((ps_idx, h_slot))

    to_eval: list[mx.array] = []
    for akey, group in align_groups.items():
        p_in = mx.array(weights[f"alignment.p_in_{akey}"], dtype=mx.float32)
        p_out = mx.array(weights[f"alignment.p_out_{akey}"], dtype=mx.float32)
        ps_idxs = mx.array([g[0] for g in group], dtype=mx.int32)
        a_g = (p_in[None, :, :] @ a_hats[ps_idxs]).astype(dtype)
        b_g = ((b_hats[ps_idxs] @ p_out[None, :, :]) * scale).astype(dtype)
        to_eval.extend((a_g, b_g))
        for j, (_, h_slot) in enumerate(group):
            aligned[h_slot] = (a_g[j], b_g[j])

    router_bias: dict[int, mx.array] | None = None
    if portal.router_enabled:
        rb_np = weights["alignment.router_bias"]
        if np.any(rb_np != 0.0):
            router_bias = {}
            for rel in range(portal.num_layers):
                row = rb_np[rel]
                if np.any(row != 0.0):
                    arr = mx.array(row, dtype=mx.float32)
                    router_bias[portal.first_layer + rel] = arr
                    to_eval.append(arr)
            if not router_bias:
                router_bias = None

    if to_eval:
        mx.eval(*to_eval)
    return MaterializedCartridge(
        slots=tuple(aligned),
        router_bias=router_bias,
        rank=portal.rank,
        alpha=portal.alpha,
    )


def blend_materialized_terms(
    terms: Sequence[tuple[MaterializedCartridge, float]],
    *,
    num_slots: int,
    dtype: mx.Dtype = mx.bfloat16,
    max_rank: int = MAX_BLEND_RANK,
) -> tuple[list[tuple[mx.array, mx.array, bool] | None] | None, dict[int, mx.array] | None]:
    """Combine weighted materialized cartridges via exact rank concatenation.

    - Zero-weight terms are omitted; if no active terms remain, returns `(None, None)` for a
      bit-exact base forward pass.
    - Single active term with `weight == 1.0` returns its cached `(A, B_scaled, True)` pointers
      directly (zero copy, sub-microsecond hot-swap).
    - Multi-term blends accumulate `A = [A_1 | A_2 | ...]` and `B = [w_1 * B_1; w_2 * B_2; ...]`
      in float32 and cast once to `dtype`, enforcing `total_rank <= max_rank`.
    - Router biases sum linearly as `sum(w_i * bias_i)` with NO `alpha / rank` multiplier.
    """
    active = [(mat, float(w)) for mat, w in terms if float(w) != 0.0]
    if not active:
        return None, None

    for mat, _ in active:
        if len(mat.slots) != num_slots:
            raise make_error(
                "incompatible_layout",
                f"Materialized cartridge has {len(mat.slots)} slots, expected {num_slots}.",
            )

    # Zero-copy fast path for a single unscaled cartridge (w == 1.0)
    if len(active) == 1 and active[0][1] == 1.0:
        mat = active[0][0]
        fast_slots: list[tuple[mx.array, mx.array, bool] | None] = [
            None if pair is None else (pair[0], pair[1], True) for pair in mat.slots
        ]
        return fast_slots, mat.router_bias

    blended_slots: list[tuple[mx.array, mx.array, bool] | None] = [None] * num_slots
    to_eval: list[mx.array] = []
    for s_idx in range(num_slots):
        a_parts: list[mx.array] = []
        b_parts: list[mx.array] = []
        total_r = 0
        for mat, w in active:
            pair = mat.slots[s_idx]
            if pair is None:
                continue
            a_m, b_m = pair
            total_r += int(a_m.shape[1])
            a_parts.append(a_m.astype(mx.float32))
            b_parts.append(b_m.astype(mx.float32) * w)
        if total_r > max_rank:
            raise make_error(
                "limit_exceeded",
                f"Blended rank {total_r} at slot {s_idx} exceeds MAX_BLEND_RANK ({max_rank}).",
            )
        if not a_parts:
            continue
        if len(a_parts) == 1:
            a_cat = a_parts[0].astype(dtype)
            b_cat = b_parts[0].astype(dtype)
        else:
            a_cat = mx.concatenate(a_parts, axis=1).astype(dtype)
            b_cat = mx.concatenate(b_parts, axis=0).astype(dtype)
        blended_slots[s_idx] = (a_cat, b_cat, True)
        to_eval.extend((a_cat, b_cat))

    rb_accum: dict[int, mx.array] = {}
    for mat, w in active:
        if not mat.router_bias:
            continue
        for layer_idx, rb_vec in mat.router_bias.items():
            term_rb = rb_vec.astype(mx.float32) * w
            rb_accum[layer_idx] = term_rb if layer_idx not in rb_accum else rb_accum[layer_idx] + term_rb

    blended_rb: dict[int, mx.array] | None = None
    if rb_accum:
        to_eval.extend(rb_accum.values())
        mx.eval(*to_eval)
        blended_rb = {
            li: vec for li, vec in rb_accum.items() if bool(mx.any(vec != 0.0).item())
        } or None
    elif to_eval:
        mx.eval(*to_eval)

    return blended_slots, blended_rb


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
    router_refs: list[tuple[int, int, Any, str]] = []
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
            router_refs.append((layer_idx, rel_i, r_parent, r_attr))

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
        router_layers={layer_idx: rel_i for layer_idx, rel_i, _, _ in router_refs},
    )

    # Freeze base model completely before installing wrappers
    model.freeze()

    # Detach autograd at the boundary right before the first adapted layer to cut training RAM ~5x
    if start_idx > 0 and not isinstance(layers[start_idx - 1], StopGradLayerWrapper):
        layers[start_idx - 1] = StopGradLayerWrapper(layers[start_idx - 1])

    for parent_mod, attr_name, base_lin, slot in targets:
        setattr(parent_mod, attr_name, ImprintLinear(base_lin, handle, slot))

    for layer_idx, rel_i, r_parent, r_attr in router_refs:
        base_r = unwrap_base_router(getattr(r_parent, r_attr))
        setattr(r_parent, r_attr, BiasedRouterLinear(base_r, handle, rel_i, layer_idx=layer_idx))

    handle.refresh_cache()
    return handle


def reattach_portal_handle(handle: PorTALHandle) -> None:
    """Re-install `handle`'s wrappers onto `handle.model` after a temporary candidate unwrap."""
    unwrap_portal_from_mlx_model(handle.model)
    layers = get_model_layers(handle.model)
    handle.model.freeze()

    adapted_layers = sorted({sp.layer_idx for sp in handle.specs})
    if adapted_layers:
        start_idx = adapted_layers[0]
        if start_idx > 0 and not isinstance(layers[start_idx - 1], StopGradLayerWrapper):
            layers[start_idx - 1] = StopGradLayerWrapper(layers[start_idx - 1])

    for sp in handle.all_specs:
        layer = layers[sp.layer_idx]
        if sp.module_kind == "mlp":
            target_mod, _ = _resolve_shared_mlp_and_router(layer)
        else:
            target_mod = getattr(layer, sp.module_kind)
        base_lin = unwrap_base_linear(getattr(target_mod, sp.proj_name))
        setattr(target_mod, sp.proj_name, ImprintLinear(base_lin, handle, sp.slot))

    for layer_idx, rel_i in handle._router_layers.items():
        layer = layers[layer_idx]
        _, router_ref = _resolve_shared_mlp_and_router(layer)
        if router_ref is not None:
            r_parent, r_attr = router_ref
            base_r = unwrap_base_router(getattr(r_parent, r_attr))
            setattr(r_parent, r_attr, BiasedRouterLinear(base_r, handle, rel_i, layer_idx=layer_idx))

    handle.refresh_cache()


def export_adapter_to_portal_payload(
    adapter: PorTALAdapter,
) -> tuple[PortalMeta, dict[str, np.ndarray]]:
    """Convert a trained `PorTALAdapter` into `(PortalMeta, f32_weights)` for v1 `.soul` writing."""
    from imprint.contracts import PortalSlot

    first_layer = min(sp.layer_idx for sp in adapter.specs)
    portal = PortalMeta(
        first_layer=first_layer,
        num_layers=adapter.num_layers,
        num_experts=adapter.num_experts,
        latent_dim=adapter.latent_dim,
        hidden_dim=adapter.hidden_dim,
        canonical_dim=adapter.canonical_dim,
        rank=adapter.rank,
        alpha=float(adapter.alpha),
        router_enabled=bool(adapter.use_router_bias and adapter.num_experts > 0),
        proj_names=tuple(adapter.core.proj_names),
        slots=tuple(
            PortalSlot(
                layer_idx=sp.layer_idx,
                module_kind=sp.module_kind,
                proj_name=sp.proj_name,
                align_key=sp.align_key,
                in_features=sp.in_features,
                out_features=sp.out_features,
            )
            for sp in adapter.specs
        ),
    )
    weights: dict[str, np.ndarray] = {}
    for k, v in nn.utils.tree_flatten(adapter.parameters()):
        weights[k] = np.array(v, dtype=np.float32, copy=True)
    if not portal.router_enabled and "alignment.router_bias" in weights:
        weights["alignment.router_bias"] = np.zeros_like(weights["alignment.router_bias"], dtype=np.float32)
    return portal, weights
