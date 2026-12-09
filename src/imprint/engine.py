"""Resident MLX model engine and fast preview engine for Imprint.

Keeps one quantized base model resident in unified memory. Base vs imprinted A/B toggles
either the PorTAL shared-expert adapter or the hub soul's residual steering, both bit-exact
when off.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from imprint.config import MODEL_PRESETS, Settings
from imprint.contracts import (
    PAYLOAD_PORTAL_FULL,
    SPECIMEN_PROMPTS,
    Artifact,
    BaseRef,
    ChatSpec,
    CompileSpec,
    Delta,
    PortalMeta,
    PortalSlot,
    Term,
    make_error,
)
from imprint.corpus import format_chat_prompt
from imprint.platonic import MODEL_REGISTRY, TargetSoulHandle
from imprint.soul_hub import HubRuntime, HubUnavailable, Soul, hub_family, load_soul, save_soul
from imprint.storage import ConsolidationRun, FactItem, ImprintStore

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SLOT_CACHE_MAX = 16


def resolve_base_revision(model_id: str, *, allow_fallback: bool = True) -> str | None:
    """Resolve a 40-hex revision SHA from local Hugging Face hub cache.

    For local filesystem paths or when `allow_fallback=True` (preview/mock mode), returns a
    deterministic 40-hex hash. When `allow_fallback=False` on an uncached remote HF repo id,
    returns `None` so live MLX mode loads the model before pinning its revision.
    """
    if not model_id or "/" not in model_id or Path(model_id).exists():
        return hashlib.sha1(f"local:{model_id}".encode()).hexdigest()

    hf_cache = os.environ.get("HF_HUB_CACHE")
    if hf_cache:
        hub_root = Path(hf_cache)
    else:
        hf_home = os.environ.get("HF_HOME")
        hub_root = (Path(hf_home) / "hub") if hf_home else (Path.home() / ".cache" / "huggingface" / "hub")

    repo_dir = hub_root / f"models--{model_id.replace('/', '--')}"
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if _HEX40_RE.match(rev):
            return rev
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir():
        for child in sorted(snapshots.iterdir()):
            if child.is_dir() and _HEX40_RE.match(child.name):
                return child.name
    if allow_fallback:
        return hashlib.sha1(f"local:{model_id}".encode()).hexdigest()
    return None


def _finite_round(val: float, digits: int = 4) -> float:
    return round(val, digits) if math.isfinite(val) else -1.0


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    tok_per_sec: float


def build_prompt_with_ledger(
    user_message: str,
    facts: list[FactItem],
    *,
    system_prompt: str,
    profile_summary: str = "",
    include_profile_in_prompt: bool = False,
) -> tuple[str, str]:
    """Return `(system_prompt, augmented_user_message)`.

    By default `include_profile_in_prompt=False`: voice and formatting live inside the
    model's PorTAL weights, while ONLY relevant exact facts from the Ledger enter text.
    """
    sys_parts = [system_prompt]
    if include_profile_in_prompt and profile_summary.strip():
        sys_parts.append(f"User profile summary:\n{profile_summary.strip()}")
    if facts:
        ledger_lines = [f"- [{f.category}] {f.title}: {f.content}" for f in facts]
        sys_parts.append("Verified facts from local Fact Ledger:\n" + "\n".join(ledger_lines))
    return "\n\n".join(sys_parts), user_message


class BaseImprintEngine:
    """Common interface for the real MLX engine and the zero-download preview engine."""

    mode: str = "mock"

    def status(self) -> dict[str, Any]:
        raise NotImplementedError

    def generate(
        self,
        user_message: str,
        facts: list[FactItem],
        *,
        use_imprint: bool,
        max_tokens: int = 256,
        temperature: float = 0.0,
        include_profile_in_prompt: bool = False,
        history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        raise NotImplementedError

    def consolidate(
        self,
        *,
        mode: str = "source",
        steps: int = 32,
        lr: float = 4e-4,
        kl_weight: float = 0.3,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        raise NotImplementedError

    def cold_start(self, messages: list[str]) -> dict[str, Any]:
        raise NotImplementedError

    def soul_json(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        raise NotImplementedError

    # --- EngineProtocol (multi-soul cartridges & OpenAI streaming) ---
    def base_ref(self) -> BaseRef:
        raise NotImplementedError

    def stream_chat(
        self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
    ) -> Iterator[Delta]:
        raise NotImplementedError

    def compile_cartridge(
        self, req: CompileSpec, dest: Path, cancel: threading.Event
    ) -> Artifact:
        raise NotImplementedError

    def generate_card(self, terms: tuple[Term, ...], cancel: threading.Event) -> str:
        raise NotImplementedError


class MLXImprintEngine(BaseImprintEngine):
    """Real Apple Silicon MLX engine.

    The active imprint is either the trained PorTAL adapter (sleep consolidation, tied to one
    model) or a 1 KB hub soul (zero-training steering on hub families with learned gates). The
    profile's `imprint_kind` records which one the last successful action produced.
    """

    mode = "mlx"

    def __init__(self, settings: Settings, store: ImprintStore) -> None:
        self.settings = settings
        self.store = store
        self._lock = threading.Lock()
        saved_model = store.get_profile().get("active_model_id", "")
        self.model_id = (
            settings.model_id
            if (settings.model_id_explicit or not saved_model)
            else saved_model
        )
        self.model: Any = None
        self.tokenizer: Any = None
        self.handle: Any = None
        self.hub_handle: Any = None
        self.hub_runtime = HubRuntime()
        self.hub_error: str | None = None
        self.loaded = False
        self.load_error: str | None = None
        self.imprint_dir = settings.data_dir / "imprints"
        self.imprint_dir.mkdir(parents=True, exist_ok=True)
        self.transfer_path = self.imprint_dir / "portal_transfer"
        self.active_bundle_path = self.imprint_dir / "active_imprint"
        self.soul_file = self.imprint_dir / "soul.json"
        self._slot_cache: OrderedDict[tuple[str, tuple[tuple[int, str, str, int, int], ...]], Any] = OrderedDict()

    # --- Model lifecycle (callers hold self._lock) ---
    def _load_model(self, model_id: str) -> None:
        import mlx_lm

        from imprint.portal_mlx import attach_portal_to_mlx_model

        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.handle = attach_portal_to_mlx_model(
            self.model,
            last_n_layers=self.settings.adapted_last_n_layers,
            rank=self.settings.lora_rank,
            latent_dim=self.settings.latent_dim,
            use_router_bias=self.settings.enable_router_bias,
        )
        self.hub_handle = None
        self.model_id = model_id
        self.loaded = True
        self.load_error = None

    def _unload_model(self) -> None:
        import gc

        import mlx.core as mx

        self.model = None
        self.tokenizer = None
        self.handle = None
        self.hub_handle = None
        self.loaded = False
        self._slot_cache.clear()
        gc.collect()
        mx.clear_cache()

    def _load_active_bundle(self) -> None:
        if not self.active_bundle_path.with_suffix(".npz").exists():
            return
        meta_path = self.active_bundle_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        same_model = meta.get("model_id") == self.model_id
        self.handle.adapter.load_bundle(self.active_bundle_path, load_alignment=same_model)
        self.handle.refresh_cache()

    def _restore_source_model(self, source_model_id: str) -> None:
        self._unload_model()
        self.model_id = source_model_id
        try:
            self._load_model(source_model_id)
            self._load_active_bundle()
            if self.store.get_profile()["imprint_kind"] == "hub":
                self._reattach_hub_soul()
        except Exception as exc:
            self._unload_model()
            self.model_id = source_model_id
            self.load_error = str(exc)

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            try:
                self._load_model(self.model_id)
                self._load_active_bundle()
            except Exception as exc:
                self._unload_model()
                self.load_error = str(exc)
                raise
            self.store.update_profile(active_model_id=self.model_id)
            if self.store.get_profile()["imprint_kind"] == "hub":
                self._reattach_hub_soul()

    # --- Hub soul (callers hold self._lock) ---
    @contextlib.contextmanager
    def _base_model(self) -> Iterator[None]:
        """Run the untouched base model: PorTAL adapter and hub steering both off."""
        portal_on = self.handle.enabled
        hub_on = self.hub_handle is not None and self.hub_handle.enabled
        self.handle.gate(False)
        if self.hub_handle is not None:
            self.hub_handle.gate(False)
        try:
            yield
        finally:
            self.handle.gate(portal_on)
            if self.hub_handle is not None:
                self.hub_handle.gate(hub_on)

    def _require_steerable(self, model_id: str) -> str:
        key = hub_family(model_id)
        steerable = self.hub_runtime.steerable_families()
        if key in steerable:
            return key
        targets = ", ".join(MODEL_REGISTRY[k]["model_id"] for k in steerable) or "none"
        reason = (
            "is not calibrated for the hub"
            if key is None
            else "can be read from but not steered: the hub has no learned gate for it"
        )
        raise HubUnavailable(f"{model_id} {reason}. Hub souls steer: {targets}.")

    def _attach_hub_soul(self, soul: Soul) -> dict[str, float]:
        key = self._require_steerable(self.model_id)
        with self._base_model():
            self.hub_runtime.ensure_null_space(self.model, self.tokenizer, key)
        if self.hub_handle is None:
            self.hub_handle = TargetSoulHandle(
                self.model, key, self.hub_runtime.hub(), tokenizer=self.tokenizer
            )
        info = self.hub_handle.apply_soul(soul.z)
        self.hub_handle.gate(False)
        self.hub_error = None
        return info

    def _reattach_hub_soul(self) -> None:
        try:
            soul = load_soul(self.soul_file)
            if soul is None:
                raise HubUnavailable(f"The active imprint is a hub soul, but {self.soul_file} is missing")
            self._attach_hub_soul(soul)
        except HubUnavailable as exc:
            self.hub_error = str(exc)

    def _extract_soul(self) -> Soul:
        examples = [
            {"prompt": c.prompt, "response": c.preferred_response}
            for c in self.store.list_corrections()
        ]
        with self._base_model():
            soul = self.hub_runtime.extract_soul(
                self.model, self.tokenizer, self.model_id, examples
            )
        save_soul(self.soul_file, soul)
        return soul

    def soul_json(self) -> dict[str, Any] | None:
        soul = load_soul(self.soul_file)
        return soul.to_json() if soul is not None else None

    def status(self) -> dict[str, Any]:
        profile = self.store.get_profile()
        soul_bytes = self.handle.adapter.soul_bytes() if self.handle else self.settings.latent_dim * 4
        lora_bytes = self.handle.adapter.lora_bytes_bf16() if self.handle else 983040
        router_bytes = self.handle.adapter.router_bias_bytes_bf16() if self.handle else 4096
        soul = load_soul(self.soul_file)
        return {
            "engine_mode": self.mode,
            "loaded": self.loaded,
            "load_error": self.load_error,
            "model_id": self.model_id,
            "port_target_model_id": self.settings.port_target_model_id,
            "adapted_layers": self.settings.adapted_last_n_layers,
            "lora_rank": self.settings.lora_rank,
            "latent_dim": self.settings.latent_dim,
            "router_bias_enabled": bool(self.handle.use_router_bias) if self.handle else self.settings.enable_router_bias,
            "soul_bytes": soul_bytes,
            "lora_bytes_bf16": lora_bytes,
            "router_bias_bytes_bf16": router_bytes,
            "imprint_kind": profile["imprint_kind"],
            "hub_family": hub_family(self.model_id),
            "hub_error": self.hub_error,
            "soul": soul.summary() if soul is not None else None,
            "profile": profile,
            "fact_count": len(self.store.list_facts()),
            "pending_corrections": len(self.store.list_corrections(only_pending=True)),
            "total_corrections": len(self.store.list_corrections()),
            "presets": [asdict(p) for p in MODEL_PRESETS],
        }

    def generate(
        self,
        user_message: str,
        facts: list[FactItem],
        *,
        use_imprint: bool,
        max_tokens: int = 256,
        temperature: float = 0.0,
        include_profile_in_prompt: bool = False,
        history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        self.ensure_loaded()
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        profile = self.store.get_profile()
        sys_prompt, u_msg = build_prompt_with_ledger(
            user_message,
            facts,
            system_prompt=profile["system_prompt"],
            profile_summary=profile.get("summary", ""),
            include_profile_in_prompt=include_profile_in_prompt,
        )
        prompt_str = format_chat_prompt(self.tokenizer, sys_prompt, u_msg, history=history)
        prompt_ids = self.tokenizer.encode(prompt_str)
        sampler = make_sampler(temp=temperature)

        with self._lock:
            import mlx.core as mx

            from imprint.compiler import make_control_token_logits_processor

            hub_on = use_imprint and profile["imprint_kind"] == "hub"
            portal_on = use_imprint and profile["imprint_kind"] == "trained"
            if hub_on and self.hub_handle is None:
                raise HubUnavailable(self.hub_error or "No hub soul is attached to this model")
            self.handle.gate(portal_on)
            if portal_on:
                self.handle.refresh_cache(inference_dtype=mx.bfloat16)
            if self.hub_handle is not None:
                self.hub_handle.gate(hub_on)
            ctrl_proc = make_control_token_logits_processor(self.tokenizer)
            t0 = time.perf_counter()
            text = mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt_str,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=[ctrl_proc] if ctrl_proc is not None else None,
                verbose=False,
            )
            wall = max(time.perf_counter() - t0, 1e-6)

        comp_ids = self.tokenizer.encode(text)
        return GenerationResult(
            text=text.strip(),
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(comp_ids),
            wall_seconds=round(wall, 3),
            tok_per_sec=round(len(comp_ids) / wall, 2),
        )

    def consolidate(
        self,
        *,
        mode: str = "source",
        steps: int = 32,
        lr: float = 4e-4,
        kl_weight: float = 0.3,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        from imprint.sdft import TrainingExample, run_sdft_consolidation

        corrections = sorted(
            self.store.list_corrections(), key=lambda c: (c.consumed, c.id)
        )
        profile = self.store.get_profile()
        style_hint = profile.get("summary", "")
        examples = [
            TrainingExample(
                prompt=c.prompt,
                preferred_response=c.preferred_response,
                style_hint=c.note or style_hint,
            )
            for c in corrections
        ]
        if not examples:
            raise ValueError("Add at least one preferred reply or correction before consolidating.")

        soul: Soul | None = None
        soul_error: str | None = None
        with self._lock:
            if self.hub_handle is not None:
                self.hub_handle.gate(False)
            metrics = run_sdft_consolidation(
                self.handle,
                self.tokenizer,
                examples,
                minimal_system_prompt=profile["system_prompt"],
                mode=mode,
                steps=steps,
                lr=lr,
                kl_weight=kl_weight,
            )
            if metrics.promoted:
                self.handle.adapter.save_bundle(
                    self.active_bundle_path,
                    model_id=self.model_id,
                    metadata={"mode": mode, "nll_after": metrics.nll_after},
                )
                self.handle.adapter.export_soul_only(
                    self.transfer_path, source_model_id=self.model_id
                )
                try:
                    soul = self._extract_soul()
                except HubUnavailable as exc:
                    soul_error = str(exc)

        run = self.store.record_consolidation(
            ConsolidationRun(
                id=0,
                model_id=self.model_id,
                steps=metrics.steps,
                nll_before=_finite_round(metrics.nll_before),
                nll_after=_finite_round(metrics.nll_after),
                kl_drift=_finite_round(metrics.kl_drift),
                eval_gate_passed=metrics.eval_gate_passed,
                promoted=metrics.promoted,
                num_examples=len(examples),
                wall_seconds=round(metrics.wall_seconds, 2),
                artifact_path=str(self.active_bundle_path.with_suffix(".npz")),
                created_at=time.time(),
            )
        )
        if metrics.promoted:
            visited = (
                set(metrics.visited_indices)
                if metrics.visited_indices
                else set(range(len(corrections)))
            )
            self.store.mark_corrections_consumed(
                [corrections[i].id for i in visited if not corrections[i].consumed]
            )
            self.store.update_profile(
                active_imprint_version=profile["active_imprint_version"] + 1,
                active_model_id=self.model_id,
                imprint_kind="trained",
            )
        return {
            "run": asdict(run),
            "loss_curve": [_finite_round(x) for x in metrics.loss_curve],
            "soul_bytes": self.handle.adapter.soul_bytes(),
            "soul": soul.summary() if soul is not None else None,
            "soul_error": soul_error,
        }

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        """Move to another base model: `steps=0` steers it with the hub soul (no training);
        `steps>0` freezes `z_user` + `PorTALCore` and refits only the alignment layer."""
        self.ensure_loaded()
        if steps == 0:
            return self._port_with_hub(target_model_id)

        from imprint.sdft import TrainingExample, run_sdft_consolidation

        source_model_id = self.model_id
        profile = self.store.get_profile()
        style_hint = profile.get("summary", "")
        corrections = sorted(
            self.store.list_corrections(), key=lambda c: (c.consumed, c.id)
        )
        examples = [
            TrainingExample(
                prompt=c.prompt,
                preferred_response=c.preferred_response,
                style_hint=c.note or style_hint,
            )
            for c in corrections
        ]
        if not examples:
            raise ValueError(
                "Add at least one preferred reply or correction before switching models with alignment steps."
            )

        with self._lock:
            self.handle.adapter.export_soul_only(self.transfer_path, source_model_id=source_model_id)
            try:
                self._unload_model()
                self._load_model(target_model_id)
                # Load ONLY frozen z_user + PorTALCore (alignment stays exact zero-init)
                self.handle.adapter.load_bundle(self.transfer_path, load_alignment=False)
                self.handle.refresh_cache()
                metrics = run_sdft_consolidation(
                    self.handle,
                    self.tokenizer,
                    examples,
                    minimal_system_prompt=profile["system_prompt"],
                    mode="port",
                    steps=steps,
                    lr=1.5e-3,
                    kl_weight=0.3,
                )
            except Exception as exc:
                self.load_error = str(exc)
                self._restore_source_model(source_model_id)
                raise
            if metrics.promoted:
                self.handle.adapter.save_bundle(
                    self.active_bundle_path,
                    model_id=target_model_id,
                    metadata={"ported_from": source_model_id},
                )
                soul_bytes = self.handle.adapter.soul_bytes()
                self.store.update_profile(active_model_id=target_model_id, imprint_kind="trained")
            else:
                soul_bytes = self.handle.adapter.soul_bytes()
                self._restore_source_model(source_model_id)

        return {
            "source_model_id": source_model_id,
            "target_model_id": target_model_id,
            "method": "alignment",
            "steps": steps,
            "z_user_frozen_bytes": soul_bytes,
            "nll_before": _finite_round(metrics.nll_before),
            "nll_after": _finite_round(metrics.nll_after),
            "kl_drift": _finite_round(metrics.kl_drift),
            "promoted": metrics.promoted,
            "wall_seconds": round(metrics.wall_seconds, 2),
        }

    def _port_with_hub(self, target_model_id: str) -> dict[str, Any]:
        # Fail before unloading anything: missing calibration or a target the hub can't steer
        try:
            self._require_steerable(target_model_id)
        except HubUnavailable as exc:
            raise HubUnavailable(
                f"{exc} Use align steps above 0 to retrain its alignment layer instead."
            ) from exc
        t0 = time.perf_counter()
        source_model_id = self.model_id
        with self._lock:
            soul = load_soul(self.soul_file)
            if soul is None:
                soul = self._extract_soul()
            self.handle.adapter.export_soul_only(self.transfer_path, source_model_id=source_model_id)
            try:
                self._unload_model()
                self._load_model(target_model_id)
                self.handle.adapter.load_bundle(self.transfer_path, load_alignment=False)
                self.handle.refresh_cache()
                info = self._attach_hub_soul(soul)
            except Exception as exc:
                self.load_error = str(exc)
                self._restore_source_model(source_model_id)
                raise
        self.store.update_profile(active_model_id=target_model_id, imprint_kind="hub")
        return {
            "source_model_id": source_model_id,
            "target_model_id": target_model_id,
            "method": "hub",
            "steps": 0,
            "soul": soul.summary(),
            "calibration_tier": self.hub_runtime.calibration_tier(),
            "in_gamut_ratio": info["in_gamut_ratio"],
            "promoted": True,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }

    def cold_start(self, messages: list[str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        soul, latency_ms = self.hub_runtime.predict_soul(messages)
        save_soul(self.soul_file, soul)
        self.ensure_loaded()
        applied_to: str | None = None
        ratio: float | None = None
        note: str | None = None
        with self._lock:
            try:
                ratio = self._attach_hub_soul(soul)["in_gamut_ratio"]
                applied_to = self.model_id
            except HubUnavailable as exc:
                note = str(exc)
        if applied_to is not None:
            self.store.update_profile(imprint_kind="hub")
        return {
            "soul": soul.summary(),
            "messages_used": min(len([m for m in messages if m.strip()]), 4),
            "gradient_steps": 0,
            "latency_ms": round(latency_ms, 2),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "applied_to_model": applied_to,
            "in_gamut_ratio": ratio,
            "note": note,
        }

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self.settings.enable_router_bias = enabled
            if self.handle is not None:
                self.handle.use_router_bias = enabled and self.handle.adapter.num_experts > 0
            return {"router_bias_enabled": enabled}

    # --- EngineProtocol (multi-soul cartridges & OpenAI streaming) ---
    def base_ref(self) -> BaseRef:
        rev = resolve_base_revision(self.model_id, allow_fallback=False)
        if rev is None:
            self.ensure_loaded()
            rev = resolve_base_revision(self.model_id, allow_fallback=False)
        if rev is None:
            raise make_error(
                "engine_unavailable",
                f"Could not determine a 40-hex Hugging Face snapshot revision for {self.model_id!r}.",
            )
        return BaseRef(model_id=self.model_id, revision=rev)

    def _materialize_terms_locked(
        self, terms: tuple[Term, ...]
    ) -> tuple[list[tuple[Any, Any, bool] | None] | None, dict[int, Any] | None]:
        import mlx.core as mx

        from imprint.cartridge import read_portal
        from imprint.portal_mlx import (
            blend_materialized_terms,
            ensure_serving_slots,
            materialize_cartridge_for_handle,
        )
        from imprint.sdft import _infer_model_dtype

        if not terms:
            return None, None

        active_base = self.base_ref()
        # Pass 1: validate base & ensure serving wrappers using already-validated Artifact.portal
        # metadata (zero disk I/O on cache hits).
        for term in terms:
            if term.artifact.base != active_base:
                raise make_error(
                    "incompatible_base",
                    f"Cartridge targets {term.artifact.base.model_id}@{term.artifact.base.revision[:8]}, "
                    f"but active base is {active_base.model_id}@{active_base.revision[:8]}.",
                )
            if term.artifact.payload_kind != PAYLOAD_PORTAL_FULL:
                raise make_error(
                    "decoder_unavailable",
                    f"Payload kind {term.artifact.payload_kind!r} has no installed decoder.",
                )
            if term.artifact.portal is not None:
                ensure_serving_slots(self.handle, term.artifact.portal)

        # Pass 2: lookup cached materialized slots; read_portal() runs ONLY on a cache miss.
        layout_sig = self.handle.all_specs_signature
        infer_dtype = _infer_model_dtype(self.model) or mx.float32
        mat_terms: list[tuple[Any, float]] = []
        for term in terms:
            cache_key = (term.artifact.digest, layout_sig)
            mat = self._slot_cache.get(cache_key)
            if mat is None:
                portal, weights = read_portal(term.artifact.path)
                ensure_serving_slots(self.handle, portal)
                layout_sig = self.handle.all_specs_signature
                cache_key = (term.artifact.digest, layout_sig)
                mat = materialize_cartridge_for_handle(
                    self.handle, portal, weights, dtype=infer_dtype
                )
                self._slot_cache[cache_key] = mat
                while len(self._slot_cache) > _SLOT_CACHE_MAX:
                    self._slot_cache.popitem(last=False)
            else:
                self._slot_cache.move_to_end(cache_key)
            mat_terms.append((mat, term.weight))

        return blend_materialized_terms(
            mat_terms,
            num_slots=len(self.handle.all_specs),
            dtype=infer_dtype,
        )

    def stream_chat(
        self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
    ) -> Iterator[Delta]:
        self.ensure_loaded()
        import mlx_lm
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        from imprint.compiler import (
            OnlineLoopBreaker,
            format_chat_messages,
            make_control_token_logits_processor,
        )

        sampler = make_sampler(temp=req.temperature)
        base_processors: list[Any] = []
        if req.repetition_penalty and req.repetition_penalty != 1.0:
            base_processors.extend(make_logits_processors(repetition_penalty=req.repetition_penalty))

        with self._lock:
            prompt_str = format_chat_messages(self.tokenizer, req.messages)
            processors = list(base_processors)
            ctrl_proc = make_control_token_logits_processor(self.tokenizer)
            if ctrl_proc is not None:
                processors.append(ctrl_proc)
            blended_slots, blended_rb = self._materialize_terms_locked(terms)
            hub_was_on = self.hub_handle is not None and self.hub_handle.enabled
            if self.hub_handle is not None:
                self.hub_handle.gate(False)
            breaker = OnlineLoopBreaker()
            try:
                with self.handle.use_slots(blended_slots, router_bias=blended_rb):
                    last_prompt_toks = 0
                    last_comp_toks = 0
                    emitted_finish = False
                    for resp in mlx_lm.stream_generate(
                        self.model,
                        self.tokenizer,
                        prompt=prompt_str,
                        max_tokens=req.max_tokens,
                        sampler=sampler,
                        logits_processors=processors or None,
                    ):
                        if cancel.is_set():
                            break
                        last_prompt_toks = int(getattr(resp, "prompt_tokens", last_prompt_toks))
                        last_comp_toks = int(getattr(resp, "generation_tokens", last_comp_toks + 1))
                        finish = getattr(resp, "finish_reason", None)
                        looped = breaker.push(int(resp.token))
                        if looped:
                            finish = "stop"
                        yield Delta(
                            text=resp.text,
                            prompt_tokens=last_prompt_toks,
                            completion_tokens=last_comp_toks,
                            finish_reason=finish,
                        )
                        if finish is not None:
                            emitted_finish = True
                            break
                    if not emitted_finish and not cancel.is_set():
                        yield Delta(
                            text="",
                            prompt_tokens=last_prompt_toks,
                            completion_tokens=last_comp_toks,
                            finish_reason="stop",
                        )
            finally:
                if self.hub_handle is not None:
                    self.hub_handle.gate(hub_was_on)

    def compile_cartridge(
        self, req: CompileSpec, dest: Path, cancel: threading.Event
    ) -> Artifact:
        self.ensure_loaded()
        from imprint.compiler import compile_portal_cartridge

        active_base = self.base_ref()
        if req.base != active_base:
            raise make_error(
                "incompatible_base",
                f"CompileSpec targets {req.base.model_id}@{req.base.revision[:8]}, "
                f"but active base is {active_base.model_id}@{active_base.revision[:8]}.",
            )
        with self._lock:
            hub_was_on = self.hub_handle is not None and self.hub_handle.enabled
            if self.hub_handle is not None:
                self.hub_handle.gate(False)
            try:
                return compile_portal_cartridge(
                    self.model,
                    self.tokenizer,
                    self.handle,
                    req,
                    dest,
                    cancel,
                )
            finally:
                self._slot_cache.clear()
                if self.hub_handle is not None:
                    self.hub_handle.gate(hub_was_on)

    def generate_card(self, terms: tuple[Term, ...], cancel: threading.Event) -> str:
        from imprint.compiler import DEFAULT_MINIMAL_SYSTEM, render_specimen_card

        soul_label = "+".join(
            f"{t.artifact.path.stem}" + ("" if t.weight == 1.0 else f"@{t.weight:g}")
            for t in terms
        ) or "base"
        pairs: list[tuple[str, str, str]] = []
        for prompt in SPECIMEN_PROMPTS:
            if cancel.is_set():
                raise InterruptedError("Specimen card generation cancelled.")
            req = ChatSpec(
                model="base",
                messages=(("system", DEFAULT_MINIMAL_SYSTEM), ("user", prompt)),
                max_tokens=96,
                temperature=0.0,
            )
            base_r = "".join(d.text for d in self.stream_chat(req, (), cancel)).strip()
            soul_r = (
                base_r
                if not terms
                else "".join(d.text for d in self.stream_chat(req, terms, cancel)).strip()
            )
            pairs.append((prompt, base_r, soul_r))
        return render_specimen_card(base_model=self.model_id, soul_label=soul_label, pairs=pairs)


class MockImprintEngine(BaseImprintEngine):
    """Deterministic zero-download preview engine for inspecting the UI without 20 GB weights."""

    mode = "mock"
    # Families with learned gates in the v0.2.0 calibration bundle; the real engine reads
    # them from the hub.
    preview_steerable = ("gemma4", "llama32")

    def __init__(self, settings: Settings, store: ImprintStore) -> None:
        self.settings = settings
        self.store = store
        self.model_id = settings.model_id
        self.router_bias_enabled = settings.enable_router_bias
        self.soul_file = settings.data_dir / "imprints" / "soul_preview.json"

    def soul_json(self) -> dict[str, Any] | None:
        soul = load_soul(self.soul_file)
        return soul.to_json() if soul is not None else None

    def status(self) -> dict[str, Any]:
        profile = self.store.get_profile()
        soul = load_soul(self.soul_file)
        return {
            "engine_mode": "mock",
            "loaded": True,
            "load_error": None,
            "model_id": self.model_id,
            "port_target_model_id": self.settings.port_target_model_id,
            "adapted_layers": self.settings.adapted_last_n_layers,
            "lora_rank": self.settings.lora_rank,
            "latent_dim": self.settings.latent_dim,
            "router_bias_enabled": self.router_bias_enabled,
            "soul_bytes": self.settings.latent_dim * 4,
            "lora_bytes_bf16": 983040,
            "router_bias_bytes_bf16": 4096,
            "imprint_kind": profile["imprint_kind"],
            "hub_family": hub_family(self.model_id),
            "hub_error": None,
            "soul": soul.summary() if soul is not None else None,
            "profile": profile,
            "fact_count": len(self.store.list_facts()),
            "pending_corrections": len(self.store.list_corrections(only_pending=True)),
            "total_corrections": len(self.store.list_corrections()),
            "presets": [asdict(p) for p in MODEL_PRESETS],
        }

    def generate(
        self,
        user_message: str,
        facts: list[FactItem],
        *,
        use_imprint: bool,
        max_tokens: int = 256,
        temperature: float = 0.0,
        include_profile_in_prompt: bool = False,
        history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        fact_snip = (
            " ".join(f"[{f.title}: {f.content}]" for f in facts)
            if facts
            else "no ledger facts matched"
        )
        history_words = sum(len(t.get("content", "").split()) for t in (history or []))
        version = self.store.get_profile()["active_imprint_version"]
        if not use_imprint:
            text = (
                "Certainly! Here is a comprehensive overview of your question. "
                "There are several important factors to consider before making a decision. "
                f"Regarding '{user_message}', you should weigh the pros and cons carefully "
                f"and verify the details ({fact_snip}). Please let me know if you would like "
                "me to elaborate further!"
            )
            prompt_toks = (
                28
                + history_words
                + len(user_message.split())
                + sum(len(f.content.split()) for f in facts)
            )
        else:
            text = (
                f"Recommendation: act on '{user_message}' directly.\n"
                f"- Context from ledger: {fact_snip}.\n"
                f"- Next step: ship the smallest testable slice first and confirm numbers before expanding.\n"
                f"[Preview mode — Imprint v{version}; launch with IMPRINT_ENGINE=mlx for live weights]"
            )
            prompt_toks = (
                14
                + history_words
                + len(user_message.split())
                + sum(len(f.content.split()) for f in facts)
            )
        wall = max(time.perf_counter() - t0, 0.015)
        comp = len(text.split())
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_toks,
            completion_tokens=comp,
            wall_seconds=round(wall, 3),
            tok_per_sec=round(comp / wall, 2),
        )

    def consolidate(
        self,
        *,
        mode: str = "source",
        steps: int = 32,
        lr: float = 4e-4,
        kl_weight: float = 0.3,
    ) -> dict[str, Any]:
        corrections = self.store.list_corrections()
        if not corrections:
            raise ValueError("Add at least one preferred reply or correction before consolidating.")
        profile = self.store.get_profile()
        nll_before = 3.42
        nll_after = 1.84
        kl_drift = 0.21
        run = self.store.record_consolidation(
            ConsolidationRun(
                id=0,
                model_id=self.model_id,
                steps=steps,
                nll_before=nll_before,
                nll_after=nll_after,
                kl_drift=kl_drift,
                eval_gate_passed=True,
                promoted=True,
                num_examples=len(corrections),
                wall_seconds=0.12,
                artifact_path="preview://mock_imprint.npz",
                created_at=time.time(),
            )
        )
        self.store.mark_corrections_consumed([c.id for c in corrections if not c.consumed])
        self.store.update_profile(
            active_imprint_version=profile["active_imprint_version"] + 1,
            active_model_id=self.model_id,
            imprint_kind="trained",
        )
        curve = [round(nll_before - (nll_before - nll_after) * (i / max(steps - 1, 1)), 4) for i in range(steps)]
        return {
            "run": asdict(run),
            "loss_curve": curve,
            "soul_bytes": self.settings.latent_dim * 4,
            "soul": None,
            "soul_error": None,
        }

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        src = self.model_id
        if steps == 0 and hub_family(target_model_id) not in self.preview_steerable:
            raise HubUnavailable(
                f"{target_model_id} cannot be steered by the hub. "
                "Use align steps above 0 to retrain its alignment layer instead."
            )
        self.model_id = target_model_id
        kind = "hub" if steps == 0 else "trained"
        self.store.update_profile(active_model_id=target_model_id, imprint_kind=kind)
        base = {
            "source_model_id": src,
            "target_model_id": target_model_id,
            "steps": steps,
            "promoted": True,
            "wall_seconds": 0.08,
            "preview_mode": True,
        }
        if steps == 0:
            return {**base, "method": "hub", "calibration_tier": "preview", "in_gamut_ratio": 1.0}
        return {
            **base,
            "method": "alignment",
            "z_user_frozen_bytes": self.settings.latent_dim * 4,
            "nll_before": 3.58,
            "nll_after": 1.97,
            "kl_drift": 0.19,
        }

    def cold_start(self, messages: list[str]) -> dict[str, Any]:
        """Preview: a 256-number style fingerprint stands in for the trained predictor."""
        import numpy as np

        from imprint.user_jepa import _extract_hashed_subwords, _extract_stylometric

        t0 = time.perf_counter()
        msgs = [m.strip() for m in messages[:4] if m.strip()]
        if not msgs:
            raise ValueError("Provide at least one non-empty message.")
        z = np.concatenate(
            [_extract_stylometric(msgs), _extract_hashed_subwords(msgs, dim=192)]
        ).astype(np.float32)[:256]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        soul = Soul(
            z=z,
            origin="cold_start",
            source_model_id="",
            calibration_tier="preview",
            created_at=time.time(),
        )
        save_soul(self.soul_file, soul)
        applied = hub_family(self.model_id) in self.preview_steerable
        if applied:
            self.store.update_profile(imprint_kind="hub")
        return {
            "soul": soul.summary(),
            "messages_used": len(msgs),
            "gradient_steps": 0,
            "latency_ms": round(latency_ms, 2),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "applied_to_model": self.model_id if applied else None,
            "in_gamut_ratio": 1.0 if applied else None,
            "note": (
                "Preview mode: a style fingerprint, not the trained predictor."
                if applied
                else f"Preview mode: soul saved; the hub cannot steer {self.model_id}."
            ),
            "preview_mode": True,
        }

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        self.router_bias_enabled = enabled
        return {"router_bias_enabled": enabled}

    # --- EngineProtocol (deterministic preview mode) ---
    def base_ref(self) -> BaseRef:
        rev = resolve_base_revision(self.model_id, allow_fallback=True)
        assert rev is not None
        return BaseRef(model_id=self.model_id, revision=rev)

    def stream_chat(
        self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
    ) -> Iterator[Delta]:
        active_base = self.base_ref()
        for term in terms:
            if term.artifact.base != active_base:
                raise make_error(
                    "incompatible_base",
                    f"Cartridge targets {term.artifact.base.model_id}@{term.artifact.base.revision[:8]}, "
                    f"but active base is {active_base.model_id}@{active_base.revision[:8]}.",
                )
            if term.artifact.payload_kind != PAYLOAD_PORTAL_FULL:
                raise make_error(
                    "decoder_unavailable",
                    f"Payload kind {term.artifact.payload_kind!r} has no installed decoder.",
                )
        last_user = next((c for r, c in reversed(req.messages) if r == "user"), "")
        prompt_tokens = sum(max(1, len(c.split())) for _, c in req.messages)
        if not terms or all(t.weight == 0.0 for t in terms):
            text = (
                f"Base preview reply for '{last_user}': here is a balanced overview weighing "
                "tradeoffs carefully before deciding."
            )
        else:
            label = "+".join(f"{t.artifact.path.stem}:{t.weight:g}" for t in terms if t.weight != 0.0)
            text = (
                f"Direct call [{label}]: act on '{last_user}' now.\n"
                "- Cut fluff and verify measurements.\n"
                "Next step: ship the minimal slice."
            )
        words = text.split(" ")
        cap = max(1, min(len(words), req.max_tokens))
        finish = "length" if cap < len(words) else "stop"
        for i, word in enumerate(words[:cap]):
            if cancel.is_set():
                return
            piece = word if i == 0 else " " + word
            is_last = i == cap - 1
            yield Delta(
                text=piece,
                prompt_tokens=prompt_tokens,
                completion_tokens=i + 1,
                finish_reason=finish if is_last else None,
            )

    def compile_cartridge(
        self, req: CompileSpec, dest: Path, cancel: threading.Event
    ) -> Artifact:
        import numpy as np

        from imprint.cartridge import write_portal_cartridge

        if cancel.is_set():
            raise InterruptedError("Preview compilation cancelled.")
        if req.base != self.base_ref():
            raise make_error("incompatible_base", "CompileSpec base_ref does not match preview engine.")
        if not req.examples and not req.teacher_prompt.strip():
            raise make_error("invalid_request", "CompileSpec requires examples or teacher_prompt.")

        rng = np.random.default_rng(abs(hash(req.name)) % (2**32))
        L, H, Z, C, R = 1, 8, 8, 4, 2
        slots = (
            PortalSlot(0, "mlp", "gate_proj", "gate", 8, 4),
            PortalSlot(0, "mlp", "up_proj", "up", 8, 4),
            PortalSlot(0, "mlp", "down_proj", "down", 4, 8),
        )
        portal = PortalMeta(
            first_layer=0,
            num_layers=L,
            num_experts=0,
            latent_dim=Z,
            hidden_dim=H,
            canonical_dim=C,
            rank=R,
            alpha=8.0,
            router_enabled=False,
            proj_names=("gate_proj", "up_proj", "down_proj"),
            slots=slots,
        )
        weights: dict[str, np.ndarray] = {
            "z_user": rng.normal(size=(Z,)).astype(np.float32),
            "core.layer_emb": rng.normal(size=(L, H)).astype(np.float32) * 0.02,
            "core.proj_emb": rng.normal(size=(3, H)).astype(np.float32) * 0.02,
            "core.film_gamma.weight": np.zeros((H, Z), dtype=np.float32),
            "core.film_gamma.bias": np.zeros((H,), dtype=np.float32),
            "core.film_beta.weight": np.zeros((H, Z), dtype=np.float32),
            "core.film_beta.bias": np.zeros((H,), dtype=np.float32),
            "core.trunk_fc1.weight": np.eye(H, dtype=np.float32) * 0.1,
            "core.trunk_fc1.bias": np.zeros((H,), dtype=np.float32),
            "core.trunk_fc2.weight": np.eye(H, dtype=np.float32) * 0.1,
            "core.trunk_fc2.bias": np.zeros((H,), dtype=np.float32),
            "core.head_a.weight": np.zeros((C * R, H), dtype=np.float32),
            "core.head_a.bias": np.zeros((C * R,), dtype=np.float32),
            "core.head_b.weight": np.zeros((C * R, H), dtype=np.float32),
            "core.head_b.bias": np.zeros((C * R,), dtype=np.float32),
            "alignment.router_bias": np.zeros((L, 1), dtype=np.float32),
            "alignment.p_in_gate": np.zeros((8, C), dtype=np.float32),
            "alignment.p_out_gate": np.zeros((C, 4), dtype=np.float32),
            "alignment.p_in_up": np.zeros((8, C), dtype=np.float32),
            "alignment.p_out_up": np.zeros((C, 4), dtype=np.float32),
            "alignment.p_in_down": np.zeros((4, C), dtype=np.float32),
            "alignment.p_out_down": np.zeros((C, 8), dtype=np.float32),
        }
        card_md = self.generate_card((), cancel) if req.include_card else None
        return write_portal_cartridge(dest, base=req.base, portal=portal, weights=weights, card_md=card_md)

    def generate_card(self, terms: tuple[Term, ...], cancel: threading.Event) -> str:
        lines = [f"# Specimen Card (Preview): {self.model_id}", ""]
        for i, prompt in enumerate(SPECIMEN_PROMPTS, start=1):
            if cancel.is_set():
                raise InterruptedError("Specimen card cancelled.")
            req = ChatSpec(model="base", messages=(("user", prompt),), max_tokens=48, temperature=0.0)
            base_r = "".join(d.text for d in self.stream_chat(req, (), cancel))
            soul_r = "".join(d.text for d in self.stream_chat(req, terms, cancel)) if terms else base_r
            lines.extend([f"## {i}. {prompt}", "", f"- **base:** {base_r}", f"- **soul:** {soul_r}", ""])
        return "\n".join(lines)


def has_real_imprint_data(data_dir: Path) -> bool:
    """Read-only check: True when `data_dir` holds mutable real MLX workbench data.

    Immutable `.soul` objects and registry tables are intentionally excluded so preview mode
    (`IMPRINT_ENGINE=mock imprint serve x.soul`) can serve installed cartridges safely.
    """
    imprints = data_dir / "imprints"
    if (imprints / "active_imprint.npz").is_file() or (imprints / "soul.json").is_file():
        return True
    db_path = data_dir / "imprint.db"
    if db_path.is_file():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                cur = conn.cursor()
                tables = {
                    row[0]
                    for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "consolidations" in tables:
                    for (art_path,) in cur.execute(
                        "SELECT artifact_path FROM consolidations ORDER BY id DESC LIMIT 50"
                    ):
                        if not str(art_path or "").startswith("preview://"):
                            return True
            finally:
                conn.close()
        except sqlite3.Error:
            return False
    return False


def load_benchmark_report(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "docs" / "moe_benchmarks.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"status": "not_run_yet", "runs": []}


def load_platonic_benchmark_report(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "docs" / "platonic_benchmarks.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"status": "not_run_yet"}
