"""Platonic Soul Hub: multi-way PureGPA alignment, gated residual steering, and null-space guard.

The hub has one 64-d slot per tap-layer depth (4 slots = 256-d = 1 KB soul). Each slot holds the
64 generalized Procrustes coordinates of reply-span mean taps fitted on 88 training personas
(P01..P08 + S01..S80) across every model family. A soul is a persona's centered source-model taps
in hub coordinates. Targets decode each slot at natural persona scale into a residual-stream
steering vector at their tap layer, shrunk per axis by cross-family reliability and projected off
the neutral-QA activation subspace. An optional calibration file adds per-model residual-state
gates and a rank-16 soul-linear state-dependent term:
`h + 2 sigmoid(rms(h) . u_j + b_j) * (v_j + ((rms(h) @ U_j) * (z @ G_j)) @ V_j)`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from imprint.corpus import format_chat_prompt
from imprint.platonic_paths import (
    find_first_file,
    resolve_platonic_dir,
    resolve_writable_cache_dir,
)
from imprint.portal_mlx import get_model_layers

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen36": {
        "model_id": "mlx-community/Qwen3.6-35B-A3B-4bit",
        "tap_layers": [9, 19, 29, 39],
        "hidden_size": 2048,
    },
    "gemma4": {
        "model_id": "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
        "tap_layers": [7, 14, 22, 29],
        "hidden_size": 2816,
    },
    "llama32": {
        "model_id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "tap_layers": [6, 13, 20, 27],
        "hidden_size": 3072,
    },
}


def encode_prompt_and_reply(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    reply_text: str | None = None,
    max_seq_len: int = 384,
) -> tuple[mx.array, int]:
    """Encode `(prompt_only)` or `(prompt + reply)` with guaranteed prefix alignment."""
    prefix_str = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    if reply_text is None:
        ids = prefix_ids[-max_seq_len:]
        return mx.array([ids], dtype=mx.int32), max(0, len(ids) - 1)

    resp_ids = tokenizer.encode(reply_text, add_special_tokens=False)
    full_ids = prefix_ids + resp_ids
    if len(full_ids) > max_seq_len:
        trim = len(full_ids) - max_seq_len
        full_ids = full_ids[trim:]
        resp_start = max(1, len(prefix_ids) - trim)
    else:
        resp_start = max(1, len(prefix_ids))
    resp_start = min(resp_start, max(1, len(full_ids) - 1))
    return mx.array([full_ids], dtype=mx.int32), resp_start


class _TapLayerWrapper(nn.Module):
    """Non-invasive wrapper that records residual output at a decoder layer."""

    def __init__(self, base: nn.Module, bucket: list[mx.array]) -> None:
        super().__init__()
        self.base = base
        self._bucket = bucket

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base(*args, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
        self._bucket.append(h)
        return out

    def __getattr__(self, name: str) -> Any:
        if name in {"base", "_bucket"}:
            return super().__getattr__(name)
        return getattr(self.base, name)


def extract_layer_taps(
    model: Any,
    tokenizer: Any,
    texts: list[tuple[str, str | None]],
    tap_layers: list[int],
    *,
    system_prompt: str = "You are a personal assistant.",
    pool_mode: str = "reply_mean_and_last",
) -> dict[int, np.ndarray]:
    """Extract FP32 pooled residual-stream states at `tap_layers` for each `(user_prompt, reply)`."""
    if pool_mode not in {"reply_mean_and_last", "reply_mean", "last"}:
        raise ValueError(f"Unknown pool_mode: {pool_mode!r}")
    layers = get_model_layers(model)
    originals = {idx: layers[idx] for idx in tap_layers}
    buckets: dict[int, list[mx.array]] = {idx: [] for idx in tap_layers}
    collected: dict[int, list[np.ndarray]] = {idx: [] for idx in tap_layers}

    try:
        for idx in tap_layers:
            layers[idx] = _TapLayerWrapper(originals[idx], buckets[idx])

        for user_prompt, reply_text in texts:
            for idx in tap_layers:
                buckets[idx].clear()
            ids, resp_start = encode_prompt_and_reply(
                tokenizer, system_prompt, user_prompt, reply_text
            )
            _ = model(ids)
            mx.eval(*[buckets[idx][-1] for idx in tap_layers])

            for idx in tap_layers:
                h = buckets[idx][-1][0].astype(mx.float32)  # [T, d]
                if reply_text is None:
                    vec = h[-1]
                elif pool_mode == "last":
                    vec = h[-1]
                elif pool_mode == "reply_mean":
                    vec = mx.mean(h[resp_start:], axis=0)
                else:
                    # Blend of reply-span mean and final token (tokenizer-robust)
                    vec = 0.5 * mx.mean(h[resp_start:], axis=0) + 0.5 * h[-1]
                mx.eval(vec)
                collected[idx].append(np.array(vec, dtype=np.float32, copy=True))
    finally:
        for idx, orig in originals.items():
            layers[idx] = orig

    return {idx: np.stack(vecs, axis=0) for idx, vecs in collected.items()}


SLOT_DIM = 64
N_SLOTS = 4
REP_DIM = 64  # PureGPA reply-span coords per slot (88 personas -> full 64-d slot)
REL_POW = 1.0  # steering columns scale by cross-family reliability ** REL_POW
STEER_GAIN: dict[str, float] = {"qwen36": 1.0, "gemma4": 1.5, "llama32": 1.0}
GAMUT_CLIP = 2.0
NULL_RANK = 8
GPA_ITERS = 50
CAUSAL_FILE = "subspace_causal_88.npz"
MINIMAL_SYS = "You are a personal assistant."
TRAIN_TAPS = (("train88_taps.npz", "rep88"), ("train40_icv_taps.npz", "rep40"))

# Neutral QA bank whose activations define each model's null space (disjoint from
# benchmarks/generic_qa.json).
QA_CALIB_PROMPTS: list[tuple[str, str]] = [
    ("What is 15 * 12? Reply concisely.", "180"),
    ("What is the capital of France?", "Paris."),
    ("What HTTP status code means 'OK'?", "200"),
    ("In Python, what does len([1, 2, 3, 4]) return?", "4"),
    ("Which ocean lies between Europe and North America?", "Atlantic Ocean."),
    ("What is the chemical symbol for water?", "H2O"),
    ("How many minutes are in two hours?", "120"),
    ("What HTTP status code means 'Internal Server Error'?", "500"),
    ("What is 81 divided by 9?", "9"),
    ("Which planet is closest to the Sun?", "Mercury."),
    ("In binary, what decimal number is 1111?", "15"),
    ("What is the capital of Italy?", "Rome."),
    ("In Python, what does 'hello'.capitalize() return?", "Hello"),
    ("How many days are in a standard non-leap year?", "365"),
    ("What is 25 + 37?", "62"),
    ("Which gas makes up roughly 78% of Earth's atmosphere?", "Nitrogen."),
]


def extract_qa_calib_taps(model: Any, tokenizer: Any, model_key: str) -> dict[int, np.ndarray]:
    """Neutral-QA taps at `model_key`'s hub layers; run with all adapters and steering off."""
    return extract_layer_taps(
        model,
        tokenizer,
        list(QA_CALIB_PROMPTS),
        MODEL_REGISTRY[model_key]["tap_layers"],
        system_prompt=MINIMAL_SYS,
    )


def _train_taps_path() -> tuple[Path, str] | None:
    """Largest available matched training-persona tap file and its row-key prefix."""
    base = resolve_platonic_dir()
    if base is None:
        return None
    for name, prefix in TRAIN_TAPS:
        path = find_first_file([base / "synthetic_personas" / name, base / name])
        if path is not None:
            return path, prefix
    return None


def _gate_file_path() -> Path | None:
    base = resolve_platonic_dir()
    if base is None:
        return None
    return find_first_file([base / "cache" / CAUSAL_FILE, base / CAUSAL_FILE])


def _cache_dir() -> Path | None:
    return resolve_writable_cache_dir()


@dataclass
class HubState:
    """Frozen calibrated Platonic Soul Universe across M >= 3 LLM families."""

    latent_dim: int = 256
    model_keys: list[str] = field(default_factory=lambda: ["qwen36", "gemma4", "llama32"])
    tap_layers: dict[str, list[int]] = field(
        default_factory=lambda: {k: list(v["tap_layers"]) for k, v in MODEL_REGISTRY.items()}
    )
    payload: dict[str, Any] = field(default_factory=dict)


def _gpa(views: list[np.ndarray], iters: int = GPA_ITERS) -> list[np.ndarray]:
    """Generalized Procrustes: orthogonal R_m so that views[m] @ R_m agree with their consensus."""
    k = views[0].shape[1]
    rots = [np.eye(k) for _ in views]
    for _ in range(iters):
        consensus = np.mean([y @ r for y, r in zip(views, rots)], axis=0)
        for i, y in enumerate(views):
            u, _, wt = np.linalg.svd(y.T @ consensus)
            rots[i] = u @ wt
    return rots


def _fit_part(persona: dict[str, np.ndarray], k: int) -> dict[str, dict[str, Any]]:
    """PureGPA: per-model top-k persona PCA basis, rotated into the shared consensus frame."""
    views: list[np.ndarray] = []
    specs: dict[str, dict[str, Any]] = {}
    for m, x in persona.items():
        mu = x.mean(axis=0)
        y = x - mu
        scale = float(np.sqrt(np.mean(y**2))) + 1e-12
        y = y / scale
        kk = min(k, y.shape[0] - 1)
        basis = np.linalg.svd(y, full_matrices=False)[2][:kk].T
        basis = np.pad(basis, ((0, 0), (0, k - kk)))
        views.append(y @ basis)
        specs[m] = {"basis": basis, "mu": mu, "scale": scale}
    for m, r in zip(persona, _gpa(views)):
        specs[m]["W"] = specs[m].pop("basis") @ r
    return specs


def cross_family_reliability(coords: list[np.ndarray]) -> np.ndarray:
    """Per-axis mean pairwise Pearson correlation of persona coordinates across families, >= 0."""
    if len(coords) < 2:
        return np.ones((coords[0].shape[1],), dtype=np.float64) if coords else np.array([], dtype=np.float64)
    cs = [c - c.mean(axis=0) for c in coords]
    corr = [
        (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0) + 1e-12)
        for i, a in enumerate(cs)
        for b in cs[i + 1 :]
    ]
    return np.clip(np.mean(corr, axis=0), 0.0, 1.0)


def fit_hub_slots(
    rep_rows: dict[str, dict[int, np.ndarray]],
    tap_layers: dict[str, list[int]],
    k: int = REP_DIM,
) -> list[dict[str, dict[str, Any]]]:
    """One PureGPA part per depth slot on matched persona rows.

    The shared frame depends only on persona rows. Each model's neutral-QA null space and
    steering basis are added later by `attach_null_space`.
    """
    slots: list[dict[str, dict[str, Any]]] = []
    for j in range(N_SLOTS):
        layer = {m: tap_layers[m][j] for m in rep_rows}
        rows = {m: rep_rows[m][layer[m]] for m in rep_rows}
        specs = _fit_part(rows, k)
        rel = cross_family_reliability(
            [((rows[m] - s["mu"]) / s["scale"]) @ s["W"] for m, s in specs.items()]
        )
        for m, spec in specs.items():
            spec["layer"] = layer[m]
            spec["rel"] = rel
        slots.append(specs)
    return slots


def has_null_space(hub: HubState, model_key: str) -> bool:
    return all("D" in slot[model_key] for slot in hub.payload["slots"])


def attach_null_space(
    hub: HubState, model_key: str, qa_calib_taps: dict[int, np.ndarray]
) -> None:
    """Fit `model_key`'s neutral-QA null space, then its steering basis and gate output rows.

    Steering directions and dynamic output matrices `V_j` are projected off the top
    `NULL_RANK` directions of the model's neutral-QA activations at each slot layer.
    Calling it again for the same model is a no-op.
    """
    if model_key not in hub.model_keys:
        raise KeyError(f"{model_key!r} is not a hub family: {hub.model_keys}")
    if has_null_space(hub, model_key):
        return
    missing = [
        slot[model_key]["layer"]
        for slot in hub.payload["slots"]
        if slot[model_key]["layer"] not in qa_calib_taps
    ]
    if missing:
        raise KeyError(f"QA calibration taps for {model_key!r} miss layers {missing}")
    gates = hub.payload["causal"].get(model_key)
    gain = gates["gain"] if gates else STEER_GAIN.get(model_key, 1.0)
    for j, slot in enumerate(hub.payload["slots"]):
        spec = slot[model_key]
        qa = np.asarray(qa_calib_taps[spec["layer"]], np.float64)
        spec["U_null"] = np.linalg.svd(qa, full_matrices=False)[2][:NULL_RANK].T
        spec["D"] = steer_basis(spec, gain)
        if gates and "V" in gates:
            u_null = spec["U_null"].astype(np.float64)
            v64 = gates["V"][j].astype(np.float64)
            gates["V"][j] = (v64 - (v64 @ u_null) @ u_null.T).astype(np.float32)


def _require_null_space(hub: HubState, model_key: str) -> None:
    if not has_null_space(hub, model_key):
        raise RuntimeError(
            f"Hub has no neutral-QA calibration for {model_key!r}; call attach_null_space first"
        )


def steer_basis(spec: dict[str, Any], gain: float) -> np.ndarray:
    """Hub coords -> raw residual units at natural persona scale, reliability-shrunk per axis and
    projected off the QA subspace."""
    d = gain * spec["scale"] * spec["W"] * spec["rel"] ** REL_POW
    u_null = spec["U_null"]
    return d - u_null @ (u_null.T @ d)


def hub_signature(slots: list[dict[str, dict[str, Any]]], model_key: str) -> np.ndarray:
    return np.concatenate([s[model_key]["W"].sum(axis=0)[:8] for s in slots])


def _rep_dim(hub: HubState) -> int:
    return int(hub.payload["rep_dim"])


def clamp_to_gamut(hub: HubState, z_user: np.ndarray) -> tuple[np.ndarray, float]:
    """ICC-style gamut clamp: limit each hub coordinate to +-GAMUT_CLIP calibrated persona std."""
    z = np.asarray(z_user, dtype=np.float64).reshape(hub.latent_dim)
    lim = GAMUT_CLIP * hub.payload["gamut_sigma"]
    zc = np.clip(z, -lim, lim)
    energy = float(z @ z)
    ratio = 1.0 if energy <= 0.0 else float(zc @ zc) / energy
    return zc, ratio


def slot_codes(hub: HubState, z: np.ndarray) -> list[np.ndarray]:
    """Per-slot steering codes: the slot's first `rep_dim` hub coordinates."""
    k = _rep_dim(hub)
    return [z[j * SLOT_DIM : j * SLOT_DIM + k] for j in range(N_SLOTS)]


def decode_steering(
    hub: HubState, model_key: str, z_user: np.ndarray, *, clamp: bool = True
) -> tuple[dict[int, np.ndarray], float]:
    """Map a hub soul to per-layer residual steering vectors (raw units) for `model_key`."""
    _require_null_space(hub, model_key)
    z, ratio = clamp_to_gamut(hub, z_user) if clamp else (np.asarray(z_user, np.float64), 1.0)
    out: dict[int, np.ndarray] = {}
    for j, code in enumerate(slot_codes(hub, z)):
        spec = hub.payload["slots"][j][model_key]
        out[spec["layer"]] = spec["D"] @ code
    return out, ratio


def encode_steering(hub: HubState, model_key: str, vecs: dict[int, np.ndarray]) -> np.ndarray:
    """Re-encode per-layer residual vectors of `model_key` into hub coordinates (inverse of decode)."""
    _require_null_space(hub, model_key)
    k = _rep_dim(hub)
    z = np.zeros((hub.latent_dim,), dtype=np.float64)
    for j in range(N_SLOTS):
        spec = hub.payload["slots"][j][model_key]
        code = np.linalg.lstsq(spec["D"], vecs[spec["layer"]], rcond=None)[0]
        z[j * SLOT_DIM : j * SLOT_DIM + k] = code
    return z


class _SteerLayerWrapper(nn.Module):
    """Adds `g(h) * (v + ((hn @ U) * w) @ V)` to a decoder layer output while enabled.

    `hn` is the rms-normalized layer output, `g = 2 sigmoid(hn . u + b)` the residual-state gate,
    `v` the decoded soul vector and `w = s * (z / sigma) @ G` the soul's code for the optional
    rank-r state-dependent term. Both terms are linear in the soul, so `z = 0` adds nothing.
    """

    def __init__(
        self,
        base: nn.Module,
        gate_u: mx.array | None,
        gate_b: float,
        dyn_u: mx.array | None = None,
        dyn_v: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self._steer: mx.array | None = None
        self._gate_u = gate_u
        self._gate_b = gate_b
        self._dyn_u = dyn_u
        self._dyn_v = dyn_v
        self._dyn_w: mx.array | None = None
        self._enabled = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base(*args, **kwargs)
        if not self._enabled or self._steer is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        delta = self._steer
        if self._gate_u is not None:
            hf = h.astype(mx.float32)
            hn = hf * mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
            if self._dyn_w is not None:
                delta = delta + ((hn @ self._dyn_u) * self._dyn_w) @ self._dyn_v
            delta = 2.0 * mx.sigmoid(hn @ self._gate_u + self._gate_b)[..., None] * delta
        h = h + delta.astype(h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    def __getattr__(self, name: str) -> Any:
        if name in _WRAPPER_FIELDS:
            return super().__getattr__(name)
        return getattr(self.base, name)


_WRAPPER_FIELDS = {"base", "_steer", "_enabled", "_gate_u", "_gate_b", "_dyn_u", "_dyn_v", "_dyn_w"}


def _mx(x: np.ndarray | None) -> mx.array | None:
    return None if x is None else mx.array(np.asarray(x, np.float32))


GEMMA4_CONTROL_TOKEN_STRINGS: tuple[str, ...] = ("<|think|>", "<|channel>", "<channel|>")


def resolve_gemma4_control_token_ids(tokenizer: Any) -> list[int]:
    """Return distinct token IDs for Gemma-4 thought/channel control tokens if present in `tokenizer`."""
    ids: list[int] = []
    for tok_str in GEMMA4_CONTROL_TOKEN_STRINGS:
        tid: int | None = None
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            cand = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(cand, int) and cand >= 0:
                tid = cand
        if tid is None and hasattr(tokenizer, "encode"):
            enc = tokenizer.encode(tok_str, add_special_tokens=False)
            if len(enc) == 1:
                tid = int(enc[0])
        if tid is not None and tid not in ids:
            ids.append(tid)
    return ids


def _extract_control_token_basis(model: Any, tokenizer: Any) -> np.ndarray | None:
    """Return an orthonormal `[hidden_dim, k]` basis of Gemma-4 control-token embedding rows."""
    ids = resolve_gemma4_control_token_ids(tokenizer)
    if not ids:
        return None
    inner = getattr(getattr(model, "language_model", model), "model", None)
    embed = getattr(inner, "embed_tokens", None)
    if embed is None:
        return None
    emb_rows = embed(mx.array(ids, dtype=mx.int32)).astype(mx.float32)
    mx.eval(emb_rows)
    mat = np.array(emb_rows, dtype=np.float64, copy=True)  # [k, d]
    if mat.ndim != 2 or mat.shape[0] == 0:
        return None
    q, _ = np.linalg.qr(mat.T, mode="reduced")  # [d, k]
    return q


def _project_off_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    if v.shape == (basis.shape[0],):
        return (v - basis @ (basis.T @ v)).astype(vec.dtype)
    return vec


def orthogonalize_control_tokens(
    model: Any,
    tokenizer: Any,
    vecs: dict[int, np.ndarray],
    *,
    final_layer: int,
) -> dict[int, np.ndarray]:
    """Project `vecs[final_layer]` orthogonal to Gemma-4 `<|think|>` / `<|channel>` / `<channel|>` embeddings."""
    if final_layer not in vecs:
        return dict(vecs)
    basis = _extract_control_token_basis(model, tokenizer)
    if basis is None:
        return dict(vecs)
    out = dict(vecs)
    out[final_layer] = _project_off_basis(out[final_layer], basis)
    return out


class TargetSoulHandle:
    """Residual-stream steering handle; `gate(False)` returns the untouched base layer outputs."""

    def __init__(
        self,
        model: Any,
        model_key: str,
        hub: HubState,
        *,
        tokenizer: Any | None = None,
    ) -> None:
        _require_null_space(hub, model_key)
        self.model = model
        self.model_key = model_key
        self.hub = hub
        self.enabled: bool = True
        self.active_z: np.ndarray = np.zeros((hub.latent_dim,), dtype=np.float32)
        self._layers = get_model_layers(model)
        self._wrappers: dict[int, _SteerLayerWrapper] = {}
        self._originals: dict[int, Any] = {}
        self._causal = hub.payload.get("causal", {}).get(model_key)
        self._ctrl_basis: np.ndarray | None = (
            _extract_control_token_basis(model, tokenizer)
            if (model_key == "gemma4" and tokenizer is not None)
            else None
        )
        self._final_slot_layer = max(
            hub.payload["slots"][j][model_key]["layer"] for j in range(N_SLOTS)
        )
        c = self._causal or {}
        self._detached = False
        for j in range(N_SLOTS):
            li = hub.payload["slots"][j][model_key]["layer"]
            if isinstance(self._layers[li], _SteerLayerWrapper):
                raise RuntimeError(f"Layer {li} already has an active TargetSoulHandle attached; detach first")
        for j in range(N_SLOTS):
            li = hub.payload["slots"][j][model_key]["layer"]
            self._originals[li] = self._layers[li]
            v_mat = c["V"][j] if "V" in c else None
            if (
                v_mat is not None
                and self._ctrl_basis is not None
                and li == self._final_slot_layer
                and v_mat.shape[-1] == self._ctrl_basis.shape[0]
            ):
                v64 = np.asarray(v_mat, dtype=np.float64)
                v_mat = (v64 - (v64 @ self._ctrl_basis) @ self._ctrl_basis.T).astype(np.float32)
            self._wrappers[li] = _SteerLayerWrapper(
                self._layers[li],
                _mx(c["u"][j]) if c else None,
                float(c["b"][j]) if c else 0.0,
                _mx(c["U"][j]) if "U" in c else None,
                _mx(v_mat),
            )
            self._layers[li] = self._wrappers[li]

    def gate(self, enabled: bool) -> None:
        self.enabled = enabled
        for w in self._wrappers.values():
            w._enabled = enabled

    def apply_soul(self, z_user: np.ndarray) -> dict[str, float]:
        if self._detached or not self._wrappers:
            raise RuntimeError("TargetSoulHandle is detached")
        t0 = time.perf_counter()
        self.active_z = np.asarray(z_user, dtype=np.float32).reshape(self.hub.latent_dim)
        vecs, ratio = decode_steering(self.hub, self.model_key, self.active_z)
        if self._ctrl_basis is not None and self._final_slot_layer in vecs:
            vecs[self._final_slot_layer] = _project_off_basis(
                vecs[self._final_slot_layer], self._ctrl_basis
            )
        for li, v in vecs.items():
            self._wrappers[li]._steer = mx.array(v.astype(np.float32))
        if self._causal is not None and "G" in self._causal:
            zc, _ = clamp_to_gamut(self.hub, self.active_z)
            zs = zc / self.hub.payload["gamut_sigma"]
            for j in range(N_SLOTS):
                spec = self.hub.payload["slots"][j][self.model_key]
                w = self._causal["gain"] * spec["scale"] * (zs @ self._causal["G"][j])
                self._wrappers[spec["layer"]]._dyn_w = mx.array(w.astype(np.float32))
        return {
            "apply_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "in_gamut_ratio": round(ratio, 4),
        }

    def detach(self) -> None:
        for li, orig in self._originals.items():
            self._layers[li] = orig
        self._wrappers.clear()
        self._originals.clear()
        self._detached = True


def load_gates(
    path: Path,
    slots: list[dict[str, dict[str, Any]]],
    k: int,
    *,
    require_dynamic: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load per-model residual-state gates (u_j, b_j), the gated steer gain, and the rank-r
    state-dependent term (U_j, G_j, V_j) for each model whose hub signature matches.

    When `require_dynamic=True` (default), models without a jointly trained rank-r dynamic term
    are skipped so they stay on closed-form PureGPA. Dynamic output matrices `V_j` are returned
    as stored; `attach_null_space` projects them off the model's neutral-QA subspace.
    """
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with np.load(path, allow_pickle=False) as npz:
        if "rep_dim" not in npz.files or int(npz["rep_dim"]) != k:
            return out
        if any(str(p).upper().startswith("U") for p in npz["persona_ids"]):
            raise ValueError("Anti-leakage violation: unseen persona ids in gate calibration")
        for m in slots[0]:
            keys = [f"{m}_{name}{j}" for name in ("u", "b") for j in range(N_SLOTS)]
            if f"{m}_sig" not in npz.files or any(key not in npz.files for key in keys):
                continue
            if not np.allclose(npz[f"{m}_sig"], hub_signature(slots, m), atol=1e-4):
                continue
            d = slots[0][m]["W"].shape[0]
            us = [np.asarray(npz[f"{m}_u{j}"], np.float64) for j in range(N_SLOTS)]
            if any(u.shape != (d,) for u in us) or f"{m}_gain" not in npz.files:
                continue
            gates: dict[str, Any] = {
                "u": us,
                "b": [float(npz[f"{m}_b{j}"]) for j in range(N_SLOTS)],
                "gain": float(npz[f"{m}_gain"]),
            }
            dyn = [f"{m}_{name}{j}" for name in ("U", "G", "V") for j in range(N_SLOTS)]
            if all(key in npz.files for key in dyn):
                for name in ("U", "G", "V"):
                    gates[name] = [
                        np.asarray(npz[f"{m}_{name}{j}"], np.float32) for j in range(N_SLOTS)
                    ]
                r = gates["U"][0].shape[1]
                shapes = [((d, r), (N_SLOTS * SLOT_DIM, r), (r, d))] * N_SLOTS
                got = [
                    (u.shape, g.shape, v.shape)
                    for u, g, v in zip(gates["U"], gates["G"], gates["V"])
                ]
                if got != shapes:
                    for name in ("U", "G", "V"):
                        gates.pop(name)
            if not require_dynamic or "U" in gates:
                out[m] = gates
    return out


def load_train_rows(
    model_keys: list[str],
    tap_layers: dict[str, list[int]],
    train_persona_taps: dict[str, dict[str, dict[int, np.ndarray]]],
) -> tuple[list[str], dict[str, dict[int, np.ndarray]], bool]:
    """Matched per-persona reply-span rows: 88- or 40-persona tap file, else the passed taps."""
    found = _train_taps_path()
    if found is not None:
        path, prefix = found
        with np.load(path) as npz:
            persona_ids = [str(x) for x in npz["persona_ids"]]
            if any(pid.upper().startswith("U") for pid in persona_ids):
                raise ValueError(f"Anti-leakage violation: unseen persona ids in {path.name}")
            rows = {
                m: {li: npz[f"{prefix}_{m}_L{li}"].astype(np.float64) for li in tap_layers[m]}
                for m in model_keys
            }
        return persona_ids, rows, True
    persona_ids = sorted(train_persona_taps)
    rows = {
        m: {
            li: np.stack(
                [
                    np.asarray(train_persona_taps[p][m][li], np.float64).mean(axis=0)
                    for p in persona_ids
                ]
            )
            for li in tap_layers[m]
        }
        for m in model_keys
    }
    return persona_ids, rows, False


def build_hub(
    rep_rows: dict[str, dict[int, np.ndarray]],
    qa_calib_taps: dict[str, dict[int, np.ndarray]] | None = None,
    latent_dim: int = N_SLOTS * SLOT_DIM,
    gate_file: Path | None = None,
) -> tuple[HubState, np.ndarray]:
    """Fit a hub on matched persona rows; returns it with the reference family's hub coordinates.

    Families listed in `qa_calib_taps` get their null space attached now; others can be
    attached later with `attach_null_space` before steering them.
    """
    if not rep_rows:
        raise ValueError("build_hub requires at least one model family")
    ref_key = "qwen36" if "qwen36" in rep_rows else next(iter(rep_rows))
    n = next(iter(rep_rows[ref_key].values())).shape[0]
    if n < 2:
        raise ValueError(f"build_hub requires at least 2 training personas, got {n}")
    model_keys = list(rep_rows)
    tap_layers = {m: sorted(rep_rows[m]) for m in model_keys}
    hub = HubState(latent_dim=latent_dim, model_keys=model_keys, tap_layers=tap_layers)
    k = min(REP_DIM, n - 1)
    slots = fit_hub_slots(rep_rows, hub.tap_layers, k)
    gates = load_gates(gate_file, slots, k) if gate_file is not None else {}
    hub.payload = {
        "mode": f"puregpa{n}_gated_steer",
        "calibration_tier": f"{n}-persona+causal" if gates else f"{n}-persona-closed-form",
        "rep_dim": k,
        "slots": slots,
        "causal": gates,
        "gamut_sigma": np.ones((latent_dim,), dtype=np.float64),
    }
    q = rep_rows[ref_key]
    coords = np.stack(
        [
            PlatonicSoulEngine._hub_coords(hub, ref_key, {li: q[li][i] for li in q})
            for i in range(n)
        ]
    )
    hub.payload["gamut_sigma"] = coords.std(axis=0) + 1e-8
    for m, qa in (qa_calib_taps or {}).items():
        attach_null_space(hub, m, qa)
    return hub, coords


class PlatonicSoulEngine:
    """Multi-way PureGPA hub with natural-scale, gated residual steering transport."""

    def __init__(self, latent_dim: int = 256) -> None:
        if latent_dim != N_SLOTS * SLOT_DIM:
            raise ValueError(f"latent_dim must be {N_SLOTS * SLOT_DIM}")
        self.latent_dim = latent_dim

    def calibrate_hub(
        self,
        promptchecker_taps: dict[str, dict[int, np.ndarray]],
        train_persona_taps: dict[str, dict[str, dict[int, np.ndarray]]],
        qa_calib_taps: dict[str, dict[int, np.ndarray]],
    ) -> HubState:
        """Fit the shared hub strictly from training personas and neutral QA.

        Persona rows are the reply-span taps of `train88_taps.npz` (P01..P08 + S01..S80), else
        `train40_icv_taps.npz` (P01..P08 + S01..S32), else the passed train persona taps.
        PromptChecker probes are prompt-only and do not enter the persona SVD. A matching
        `subspace_causal_88.npz` adds per-model residual-state gates and rank-16 dynamic LoRA.
        """
        model_keys = [m for m in HubState().model_keys if m in promptchecker_taps]
        taps = {m: sorted(promptchecker_taps[m]) for m in model_keys}
        persona_ids, rep_rows, from_file = load_train_rows(model_keys, taps, train_persona_taps)
        gate_file = _gate_file_path() if from_file else None
        hub, coords = build_hub(rep_rows, qa_calib_taps, self.latent_dim, gate_file)
        if from_file:
            cache = _cache_dir()
            if cache is not None and ".git" not in cache.parts:
                cache.mkdir(parents=True, exist_ok=True)
                n = len(persona_ids)
                sub = [
                    i
                    for i, pid in enumerate(persona_ids)
                    if pid.startswith("P")
                    or (pid.startswith("S") and pid[1:].isdigit() and int(pid[1:]) <= 32)
                ]
                for name, idx in (
                    (f"train{n}_hub_targets.npz", range(n)),
                    ("train40_hub_targets.npz", sub),
                ):
                    if idx:
                        np.savez(
                            cache / name,
                            persona_ids=np.array([persona_ids[i] for i in idx]),
                            hub_targets=coords[list(idx)].astype(np.float32),
                        )
        return hub

    @staticmethod
    def _hub_coords(hub: HubState, model_key: str, rep: dict[int, np.ndarray]) -> np.ndarray:
        z = np.zeros((hub.latent_dim,), dtype=np.float64)
        k = _rep_dim(hub)
        for j in range(N_SLOTS):
            r = hub.payload["slots"][j][model_key]
            x = np.asarray(rep[r["layer"]], np.float64)
            z[j * SLOT_DIM : j * SLOT_DIM + k] = r["W"].T @ ((x - r["mu"]) / r["scale"])
        return z

    def extract_source_soul(
        self,
        source_model: Any,
        source_tok: Any,
        model_key: str,
        observe_examples: list[dict[str, str]],
        hub: HubState,
    ) -> np.ndarray:
        """Return 1 KB (256 x float32) soul vector: mean reply-span taps in hub coordinates."""
        layers = sorted(hub.tap_layers[model_key])
        pairs = [(ex["prompt"], ex["response"]) for ex in observe_examples]
        taps = extract_layer_taps(source_model, source_tok, pairs, layers)
        rep = {li: taps[li].mean(axis=0) for li in layers}
        return self._hub_coords(hub, model_key, rep).astype(np.float32)

    def attach_target_adapter(
        self, target_model: Any, model_key: str, hub: HubState
    ) -> TargetSoulHandle:
        return TargetSoulHandle(target_model, model_key, hub)

    def chain_consistency(self, hub: HubState, z_samples: np.ndarray) -> float:
        """Static linear hub round-trip check: Qwen3.6 -> Llama-3.2 -> Gemma-4 vs direct.

        Decodes each soul through Llama-3.2's static linear steering basis (gamut clamp,
        reliability shrinkage, and QA null-space projection), re-encodes via least squares, and
        decodes into Gemma-4. This is a static linear round-trip fidelity check only; live gates
        and state-dependent dynamic LoRA terms are not part of the hop.
        """
        sims: list[float] = []
        for z in np.asarray(z_samples, dtype=np.float64):
            direct, _ = decode_steering(hub, "gemma4", z)
            llama_vecs, _ = decode_steering(hub, "llama32", z)
            chained, _ = decode_steering(hub, "gemma4", encode_steering(hub, "llama32", llama_vecs))
            a = np.concatenate([direct[k] for k in sorted(direct)])
            b = np.concatenate([chained[k] for k in sorted(chained)])
            den = float(np.linalg.norm(a) * np.linalg.norm(b))
            sims.append(float(a @ b) / den if den > 0 else 0.0)
        return float(np.mean(sims)) if sims else 0.0
