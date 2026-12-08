"""Resident MLX model engine and fast preview engine for Imprint.

Keeps one quantized base model resident in unified memory. Base vs imprinted A/B toggles
either the PorTAL shared-expert adapter or the hub soul's residual steering, both bit-exact
when off.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from imprint.config import MODEL_PRESETS, Settings
from imprint.platonic import MODEL_REGISTRY, TargetSoulHandle
from imprint.soul_hub import HubRuntime, HubUnavailable, Soul, hub_family, load_soul, save_soul
from imprint.storage import ConsolidationRun, FactItem, ImprintStore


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
            self.hub_handle = TargetSoulHandle(self.model, key, self.hub_runtime.hub())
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
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": u_msg},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt_str = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        else:
            prompt_str = f"System: {sys_prompt}\nUser: {u_msg}\nAssistant:"

        prompt_ids = self.tokenizer.encode(prompt_str)
        sampler = make_sampler(temp=temperature)

        with self._lock:
            import mlx.core as mx

            hub_on = use_imprint and profile["imprint_kind"] == "hub"
            portal_on = use_imprint and profile["imprint_kind"] == "trained"
            if hub_on and self.hub_handle is None:
                raise HubUnavailable(self.hub_error or "No hub soul is attached to this model")
            self.handle.gate(portal_on)
            if portal_on:
                self.handle.refresh_cache(inference_dtype=mx.bfloat16)
            if self.hub_handle is not None:
                self.hub_handle.gate(hub_on)
            t0 = time.perf_counter()
            text = mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt_str,
                max_tokens=max_tokens,
                sampler=sampler,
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
        self.settings.enable_router_bias = enabled
        if self.handle is not None:
            self.handle.use_router_bias = enabled and self.handle.adapter.num_experts > 0
        return {"router_bias_enabled": enabled}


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
    ) -> GenerationResult:
        t0 = time.perf_counter()
        fact_snip = (
            " ".join(f"[{f.title}: {f.content}]" for f in facts)
            if facts
            else "no ledger facts matched"
        )
        version = self.store.get_profile()["active_imprint_version"]
        if not use_imprint:
            text = (
                "Certainly! Here is a comprehensive overview of your question. "
                "There are several important factors to consider before making a decision. "
                f"Regarding '{user_message}', you should weigh the pros and cons carefully "
                f"and verify the details ({fact_snip}). Please let me know if you would like "
                "me to elaborate further!"
            )
            prompt_toks = 28 + len(user_message.split()) + sum(len(f.content.split()) for f in facts)
        else:
            text = (
                f"Recommendation: act on '{user_message}' directly.\n"
                f"- Context from ledger: {fact_snip}.\n"
                f"- Next step: ship the smallest testable slice first and confirm numbers before expanding.\n"
                f"[Preview mode — Imprint v{version}; launch with IMPRINT_ENGINE=mlx for live weights]"
            )
            prompt_toks = 14 + len(user_message.split()) + sum(len(f.content.split()) for f in facts)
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


def has_real_imprint_data(data_dir: Path) -> bool:
    """True when `data_dir` holds real MLX imprint artifacts that preview mode must not mutate."""
    imprints = data_dir / "imprints"
    if (imprints / "active_imprint.npz").is_file() or (imprints / "soul.json").is_file():
        return True
    db_path = data_dir / "imprint.db"
    if db_path.is_file():
        store = ImprintStore(db_path)
        for run in store.list_consolidations(limit=50):
            if not str(run.get("artifact_path", "")).startswith("preview://"):
                return True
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
