"""Platonic hub runtime for the app: the calibrated hub, the 1 KB soul file and cold start.

A hub soul is 256 float32 hub coordinates (1,024 bytes). It is extracted from example replies
on any calibrated model, or predicted from 1-4 raw messages, and steers any calibrated model
with zero training. Everything here assumes the caller runs the model with all adapters and
steering turned off while extracting taps.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from imprint.platonic import (
    MODEL_REGISTRY,
    QA_CALIB_PROMPTS,
    HubState,
    PlatonicSoulEngine,
    _gate_file_path,
    _train_taps_path,
    attach_null_space,
    build_hub,
    extract_qa_calib_taps,
    has_null_space,
    load_train_rows,
)
from imprint.platonic_paths import find_first_file, resolve_platonic_dir, resolve_writable_cache_dir

SOUL_FORMAT = "imprint-hub-soul/v1"
SOUL_DIM = 256
PERSONAS_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "personas.json"


def _resolve_personas_path() -> Path:
    candidates: list[Path] = []
    platonic_dir = resolve_platonic_dir()
    if platonic_dir is not None:
        candidates.extend([platonic_dir / "personas.json", platonic_dir / "benchmarks" / "personas.json"])
    candidates.append(PERSONAS_PATH)
    found = find_first_file(candidates)
    if found is None:
        raise HubUnavailable(
            "Cold-start persona bank (personas.json) not found in IMPRINT_PLATONIC_DIR or repo benchmarks/. "
            f"{CALIBRATION_HELP}"
        )
    return found
CALIBRATION_HELP = (
    "Download the calibration bundle: mkdir -p ~/.cache/imprint/platonic && curl -fsSL "
    "https://github.com/obendidi/imprint/releases/download/v0.2.0-platonic/platonic-calibration-v0.2.0.tar.gz "
    "| tar -xz -C ~/.cache/imprint/platonic"
)


class HubUnavailable(RuntimeError):
    """The hub cannot serve this request (missing calibration, unsupported model, no soul)."""


def hub_family(model_id: str) -> str | None:
    """Hub family key for a model id, or None when the model is not calibrated."""
    for key, spec in MODEL_REGISTRY.items():
        if spec["model_id"] == model_id:
            return key
    return None


@dataclass
class Soul:
    z: np.ndarray
    origin: str  # "examples" | "cold_start"
    source_model_id: str
    calibration_tier: str
    created_at: float

    def to_json(self) -> dict[str, Any]:
        z = np.asarray(self.z, dtype="<f4").reshape(SOUL_DIM)
        return {
            "format": SOUL_FORMAT,
            "dim": SOUL_DIM,
            "dtype": "float32",
            "bytes": int(z.nbytes),
            "data_b64": base64.b64encode(z.tobytes()).decode("ascii"),
            "origin": self.origin,
            "source_model_id": self.source_model_id,
            "calibration_tier": self.calibration_tier,
            "created_at": self.created_at,
        }

    def summary(self) -> dict[str, Any]:
        """The soul file's metadata without the numbers."""
        return {k: v for k, v in self.to_json().items() if k != "data_b64"}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Soul:
        if data.get("format") != SOUL_FORMAT:
            raise ValueError(f"Unknown soul format: {data.get('format')!r}")
        z = np.frombuffer(base64.b64decode(data["data_b64"]), dtype="<f4")
        if z.shape != (SOUL_DIM,) or not np.isfinite(z).all():
            raise ValueError(f"Soul must hold {SOUL_DIM} finite float32 values")
        return cls(
            z=z.astype(np.float32),
            origin=str(data["origin"]),
            source_model_id=str(data["source_model_id"]),
            calibration_tier=str(data["calibration_tier"]),
            created_at=float(data["created_at"]),
        )


def save_soul(path: Path, soul: Soul) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(soul.to_json(), indent=2))


def load_soul(path: Path) -> Soul | None:
    if not path.is_file():
        return None
    return Soul.from_json(json.loads(path.read_text()))


def _prompts_digest() -> str:
    return hashlib.sha256(json.dumps(QA_CALIB_PROMPTS).encode()).hexdigest()[:16]


class HubRuntime:
    """Lazily built hub, per-model QA null spaces (cached on disk) and the cold-start predictor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hub: HubState | None = None
        self._persona_coords: dict[str, np.ndarray] = {}
        self._jepa: Any = None
        self._siglip: Any = None

    def hub(self) -> HubState:
        with self._lock:
            if self._hub is None:
                self._hub = self._build()
            return self._hub

    def _build(self) -> HubState:
        try:
            found = _train_taps_path()
        except FileNotFoundError as exc:
            raise HubUnavailable(str(exc)) from exc
        if found is None:
            raise HubUnavailable(f"Platonic calibration data not found. {CALIBRATION_HELP}")
        keys = list(MODEL_REGISTRY)
        taps = {k: MODEL_REGISTRY[k]["tap_layers"] for k in keys}
        persona_ids, rows, _ = load_train_rows(keys, taps, {})
        hub, coords = build_hub(rows, None, SOUL_DIM, _gate_file_path())
        self._persona_coords = {pid: coords[i] for i, pid in enumerate(persona_ids)}
        return hub

    def calibration_tier(self) -> str:
        return str(self.hub().payload["calibration_tier"])

    def steerable_families(self) -> list[str]:
        """Families with learned residual-state gates; only these are steered.

        Souls can be read on every hub family, but steering a family without a learned gate
        lowered held-out persona likelihood in local tests (Qwen3.6: 8 of 8 souls at or below
        +0.05 nats), so those families are read-only sources.
        """
        return sorted(self.hub().payload["causal"])

    def ensure_null_space(self, model: Any, tokenizer: Any, model_key: str) -> None:
        """Attach `model_key`'s QA null space, from the disk cache or by running 16 QA prompts."""
        hub = self.hub()
        if has_null_space(hub, model_key):
            return
        layers = list(MODEL_REGISTRY[model_key]["tap_layers"])
        digest = _prompts_digest()
        cache_dir = resolve_writable_cache_dir()
        path = cache_dir / f"qa_calib_{model_key}.npz" if cache_dir is not None else None
        qa: dict[int, np.ndarray] | None = None
        if path is not None and path.is_file():
            with np.load(path) as npz:
                if str(npz["prompts_digest"]) == digest and list(npz["layers"]) == layers:
                    qa = {li: np.asarray(npz[f"L{li}"]) for li in layers}
        if qa is None:
            qa = extract_qa_calib_taps(model, tokenizer, model_key)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    path,
                    prompts_digest=np.array(digest),
                    layers=np.array(layers),
                    **{f"L{li}": qa[li] for li in layers},
                )
        with self._lock:
            attach_null_space(hub, model_key, qa)

    def extract_soul(
        self,
        model: Any,
        tokenizer: Any,
        model_id: str,
        examples: list[dict[str, str]],
    ) -> Soul:
        """Soul from example `{prompt, response}` replies, read on a calibrated model."""
        key = hub_family(model_id)
        if key is None:
            raise HubUnavailable(f"{model_id} is not a calibrated hub model")
        if not examples:
            raise HubUnavailable("Add example replies or run a cold start before using the hub")
        hub = self.hub()
        z = PlatonicSoulEngine(SOUL_DIM).extract_source_soul(model, tokenizer, key, examples, hub)
        return Soul(
            z=np.asarray(z, dtype=np.float32),
            origin="examples",
            source_model_id=model_id,
            calibration_tier=self.calibration_tier(),
            created_at=time.time(),
        )

    def predict_soul(self, messages: list[str]) -> tuple[Soul, float]:
        """Soul predicted from 1-4 raw messages with no model and no gradient steps."""
        jepa, siglip = self._cold_start_models()
        z, latency_ms = jepa.predict_soul(messages, siglip.encode_texts)
        if not np.any(z):
            raise HubUnavailable("Cold start produced an empty soul; check the messages")
        soul = Soul(
            z=np.asarray(z, dtype=np.float32),
            origin="cold_start",
            source_model_id="",
            calibration_tier=self.calibration_tier(),
            created_at=time.time(),
        )
        return soul, latency_ms

    def _cold_start_models(self) -> tuple[Any, Any]:
        hub = self.hub()
        with self._lock:
            if self._jepa is None:
                from imprint.gcpa_ledger import SigLIP2Encoder
                from imprint.user_jepa import GoodViewUserJEPA

                try:
                    siglip = SigLIP2Encoder()
                except FileNotFoundError as exc:
                    raise HubUnavailable(
                        f"{exc}. Download it with: hf download "
                        "onnx-community/siglip2-so400m-patch16-256-ONNX "
                        "onnx/text_model_int8.onnx tokenizer.json"
                    ) from exc
                personas_path = _resolve_personas_path()
                personas_raw = personas_path.read_bytes()
                personas = json.loads(personas_raw)["train_personas"]
                targets = {p["id"]: self._persona_coords[p["id"]] for p in personas}
                fp_hash = hashlib.sha256()
                fp_hash.update(f"v1:{hub.latent_dim}:{hub.payload['calibration_tier']}".encode())
                fp_hash.update(personas_raw)
                for p in personas:
                    fp_hash.update(np.ascontiguousarray(targets[p["id"]], dtype="<f4").tobytes())
                fp_hash.update(str(siglip.snapshot_dir).encode())
                jepa_fp = fp_hash.hexdigest()[:16]

                cache_dir = resolve_writable_cache_dir()
                cache_path = cache_dir / "user_jepa_state" if cache_dir is not None else None
                jepa = (
                    GoodViewUserJEPA.load_state(cache_path, fingerprint=jepa_fp)
                    if cache_path is not None
                    else None
                )
                if jepa is None:
                    jepa = GoodViewUserJEPA(latent_dim=hub.latent_dim)
                    jepa.train(personas, targets, siglip.encode_texts)
                    if cache_path is not None:
                        jepa.save_state(cache_path, fingerprint=jepa_fp)
                self._jepa, self._siglip = jepa, siglip
            return self._jepa, self._siglip
