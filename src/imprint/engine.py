"""Resident MLX model engine and fast preview engine for Imprint.

Keeps one quantized MoE base model resident in unified memory, toggling PorTAL
shared-expert weights OFF vs ON between calls in <1 ms for bit-exact Base vs Imprinted A/B.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from imprint.config import MODEL_PRESETS, Settings
from imprint.storage import ConsolidationRun, FactItem, ImprintStore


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
        kl_weight: float = 0.04,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        raise NotImplementedError

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        raise NotImplementedError


class MLXImprintEngine(BaseImprintEngine):
    """Real Apple Silicon MLX engine with Shared-Expert PorTAL + SDFT consolidation."""

    mode = "mlx"

    def __init__(self, settings: Settings, store: ImprintStore) -> None:
        self.settings = settings
        self.store = store
        self._lock = threading.Lock()
        self.model_id = settings.model_id
        self.model: Any = None
        self.tokenizer: Any = None
        self.handle: Any = None
        self.loaded = False
        self.load_error: str | None = None
        self.imprint_dir = settings.data_dir / "imprints"
        self.imprint_dir.mkdir(parents=True, exist_ok=True)
        self.soul_path = self.imprint_dir / "soul_portable"
        self.active_bundle_path = self.imprint_dir / "active_imprint"

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            import mlx_lm

            from imprint.portal_mlx import attach_portal_to_mlx_model

            self.model, self.tokenizer = mlx_lm.load(self.model_id)
            self.handle = attach_portal_to_mlx_model(
                self.model,
                last_n_layers=self.settings.adapted_last_n_layers,
                rank=self.settings.lora_rank,
                latent_dim=self.settings.latent_dim,
                use_router_bias=self.settings.enable_router_bias,
            )
            if self.active_bundle_path.with_suffix(".npz").exists():
                meta = self.handle.adapter.load_bundle(
                    self.active_bundle_path, load_alignment=True
                )
                if meta.get("model_id") != self.model_id:
                    # Different base model: keep frozen soul/core, reset alignment to zero-init
                    self.handle.adapter.load_bundle(self.active_bundle_path, load_alignment=False)
                self.handle.refresh_cache()
            self.loaded = True
            self.store.update_profile(active_model_id=self.model_id)

    def status(self) -> dict[str, Any]:
        profile = self.store.get_profile()
        soul_bytes = self.handle.adapter.soul_bytes() if self.handle else self.settings.latent_dim * 4
        lora_bytes = self.handle.adapter.lora_bytes_bf16() if self.handle else 983040
        router_bytes = self.handle.adapter.router_bias_bytes_bf16() if self.handle else 4096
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

            self.handle.gate(use_imprint)
            if use_imprint:
                self.handle.refresh_cache(inference_dtype=mx.bfloat16)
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
        kl_weight: float = 0.04,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        from imprint.sdft import TrainingExample, run_sdft_consolidation

        corrections = self.store.list_corrections()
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

        with self._lock:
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
                    self.soul_path, source_model_id=self.model_id
                )

        run = self.store.record_consolidation(
            ConsolidationRun(
                id=0,
                model_id=self.model_id,
                steps=metrics.steps,
                nll_before=round(metrics.nll_before, 4),
                nll_after=round(metrics.nll_after, 4),
                kl_drift=round(metrics.kl_drift, 4),
                eval_gate_passed=metrics.eval_gate_passed,
                promoted=metrics.promoted,
                num_examples=len(examples),
                wall_seconds=round(metrics.wall_seconds, 2),
                artifact_path=str(self.active_bundle_path.with_suffix(".npz")),
                created_at=time.time(),
            )
        )
        if metrics.promoted:
            self.store.mark_corrections_consumed([c.id for c in corrections if not c.consumed])
            self.store.update_profile(
                active_imprint_version=profile["active_imprint_version"] + 1,
                active_model_id=self.model_id,
            )
        return {
            "run": asdict(run),
            "loss_curve": [round(x, 4) for x in metrics.loss_curve],
            "soul_bytes": self.handle.adapter.soul_bytes(),
        }

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        """Freeze 1 KB `z_user` + `PorTALCore`, switch to target base model, and refit alignment."""
        self.ensure_loaded()
        import gc

        import mlx.core as mx
        import mlx_lm

        from imprint.portal_mlx import attach_portal_to_mlx_model
        from imprint.sdft import TrainingExample, run_sdft_consolidation

        source_model_id = self.model_id
        self.handle.adapter.export_soul_only(self.soul_path, source_model_id=source_model_id)

        corrections = self.store.list_corrections()
        examples = [
            TrainingExample(prompt=c.prompt, preferred_response=c.preferred_response)
            for c in corrections
        ]

        with self._lock:
            # Release source model cleanly before loading the new MoE family
            self.model = None
            self.tokenizer = None
            self.handle = None
            gc.collect()
            mx.clear_cache()

            self.model_id = target_model_id
            self.model, self.tokenizer = mlx_lm.load(target_model_id)
            self.handle = attach_portal_to_mlx_model(
                self.model,
                last_n_layers=self.settings.adapted_last_n_layers,
                rank=self.settings.lora_rank,
                latent_dim=self.settings.latent_dim,
                use_router_bias=self.settings.enable_router_bias,
            )
            # Load ONLY frozen z_user + PorTALCore (alignment stays exact zero-init)
            self.handle.adapter.load_bundle(self.soul_path, load_alignment=False)
            self.handle.refresh_cache()

            if steps == 0:
                self.handle.adapter.save_bundle(
                    self.active_bundle_path,
                    model_id=target_model_id,
                    metadata={"ported_from": source_model_id, "steps": 0},
                )
                self.store.update_profile(active_model_id=target_model_id)
                return {
                    "source_model_id": source_model_id,
                    "target_model_id": target_model_id,
                    "z_user_frozen_bytes": self.handle.adapter.soul_bytes(),
                    "steps": 0,
                    "promoted": True,
                    "wall_seconds": 0.0,
                }

            metrics = run_sdft_consolidation(
                self.handle,
                self.tokenizer,
                examples,
                minimal_system_prompt=self.store.get_profile()["system_prompt"],
                mode="port",
                steps=steps,
                lr=1.5e-3,
                kl_weight=0.05,
            )
            if metrics.promoted:
                self.handle.adapter.save_bundle(
                    self.active_bundle_path,
                    model_id=target_model_id,
                    metadata={"ported_from": source_model_id},
                )

        self.store.update_profile(active_model_id=target_model_id)
        return {
            "source_model_id": source_model_id,
            "target_model_id": target_model_id,
            "z_user_frozen_bytes": self.handle.adapter.soul_bytes(),
            "nll_before": round(metrics.nll_before, 4),
            "nll_after": round(metrics.nll_after, 4),
            "kl_drift": round(metrics.kl_drift, 4),
            "promoted": metrics.promoted,
            "wall_seconds": round(metrics.wall_seconds, 2),
        }

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        self.settings.enable_router_bias = enabled
        if self.handle is not None:
            self.handle.use_router_bias = enabled and self.handle.adapter.num_experts > 0
        return {"router_bias_enabled": enabled}


class MockImprintEngine(BaseImprintEngine):
    """Deterministic zero-download preview engine for inspecting the UI without 20 GB weights."""

    mode = "mock"

    def __init__(self, settings: Settings, store: ImprintStore) -> None:
        self.settings = settings
        self.store = store
        self.model_id = settings.model_id
        self.router_bias_enabled = settings.enable_router_bias

    def status(self) -> dict[str, Any]:
        profile = self.store.get_profile()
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
        kl_weight: float = 0.04,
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
        )
        curve = [round(nll_before - (nll_before - nll_after) * (i / max(steps - 1, 1)), 4) for i in range(steps)]
        return {"run": asdict(run), "loss_curve": curve, "soul_bytes": self.settings.latent_dim * 4}

    def port_to_model(self, target_model_id: str, *, steps: int = 12) -> dict[str, Any]:
        src = self.model_id
        self.model_id = target_model_id
        self.store.update_profile(active_model_id=target_model_id)
        return {
            "source_model_id": src,
            "target_model_id": target_model_id,
            "z_user_frozen_bytes": self.settings.latent_dim * 4,
            "nll_before": 3.58,
            "nll_after": 1.97,
            "kl_drift": 0.19,
            "promoted": True,
            "wall_seconds": 0.08,
            "preview_mode": True,
        }

    def set_router_bias(self, enabled: bool) -> dict[str, Any]:
        self.router_bias_enabled = enabled
        return {"router_bias_enabled": enabled}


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
