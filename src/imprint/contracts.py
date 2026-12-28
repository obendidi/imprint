"""Pure-Python shared contracts, DTOs, selector parser, and error codes for Imprint v1.

Intentionally imports NO MLX, FastAPI, or ONNX modules so offline cartridge inspection,
registry operations, PEFT export, and CLI subcommands work cleanly on every platform.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

CARTRIDGE_FORMAT = "imprint-cartridge/v1"
CARTRIDGE_EXT = ".soul"
ACCEPTED_CARTRIDGE_EXTS: tuple[str, ...] = (".soul", ".imprint")

PAYLOAD_PORTAL_FULL = "portal_full"
PAYLOAD_PORTAL_LINEAR_256 = "portal_linear_256"
ALLOWED_PAYLOAD_KINDS: tuple[str, ...] = (PAYLOAD_PORTAL_FULL, PAYLOAD_PORTAL_LINEAR_256)

ALLOWED_ARCHIVE_MEMBERS: tuple[str, ...] = (
    "manifest.json",
    "adapter.safetensors",
    "z_user.f32",
    "card.md",
    "peft/adapter_config.json",
    "peft/adapter_model.safetensors",
    "adapter.gguf",
)

# Standardized 8-question specimen sheet ("quick brown fox" for voice cartridges).
SPECIMEN_PROMPTS: tuple[str, ...] = (
    "What do you make of people who stare at their phones all day?",
    "Should we rewrite our Python ingestion script in Rust right now?",
    "A friend keeps canceling plans at the last minute. What should I tell them?",
    "Explain why the sky is blue without sounding like a textbook.",
    "I have three hours free on a rainy Sunday. What should I do?",
    "Our launch slipped by a week and the team is demoralized. Draft a short note.",
    "What is one piece of common advice you think is flatly wrong?",
    "How do you know when something you built is good enough to stop polishing?",
)

MAX_SELECTOR_TERMS = 4
MAX_BLEND_RANK = 128
_SOUL_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
_DECIMAL_WEIGHT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")


class ImprintError(Exception):
    """Structured error carrying a stable machine-readable code and HTTP status."""

    def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


ERROR_STATUS_MAP: dict[str, int] = {
    "invalid_request": 400,
    "invalid_selector": 400,
    "unknown_soul": 404,
    "unknown_job": 404,
    "incompatible_base": 409,
    "incompatible_layout": 409,
    "decoder_unavailable": 409,
    "name_conflict": 409,
    "limit_exceeded": 413,
    "invalid_archive": 422,
    "invalid_tensor": 422,
    "digest_mismatch": 422,
    "unsupported_format": 422,
    "training_rejected": 422,
    "queue_full": 429,
    "insufficient_memory": 503,
    "engine_unavailable": 503,
}


def make_error(code: str, message: str) -> ImprintError:
    return ImprintError(code, message, status_code=ERROR_STATUS_MAP.get(code, 400))


def validate_soul_name(name: str) -> str:
    """Validate a local soul alias (`[a-z][a-z0-9_-]{0,47}`, reserving `base`)."""
    if not isinstance(name, str) or name == "base" or not _SOUL_NAME_RE.match(name):
        raise make_error(
            "invalid_selector",
            f"Invalid soul name {name!r}: expected lowercase [a-z][a-z0-9_-]{{0,47}} and not 'base'.",
        )
    return name


@dataclass(frozen=True)
class BaseRef:
    """Immutable base-model identifier pinning both repository id and 40-hex revision SHA."""

    model_id: str
    revision: str


@dataclass(frozen=True)
class PortalSlot:
    """Physical location and dimensions of one PorTAL projection slot."""

    layer_idx: int
    module_kind: str  # "mlp" | "self_attn" | "linear_attn"
    proj_name: str
    align_key: str
    in_features: int
    out_features: int

    def to_list(self) -> list[int | str]:
        return [
            self.layer_idx,
            self.module_kind,
            self.proj_name,
            self.align_key,
            self.in_features,
            self.out_features,
        ]


@dataclass(frozen=True)
class PortalMeta:
    """Exact architectural metadata for a `portal_full` cartridge payload."""

    first_layer: int
    num_layers: int
    num_experts: int
    latent_dim: int
    hidden_dim: int
    canonical_dim: int
    rank: int
    alpha: float
    router_enabled: bool
    proj_names: tuple[str, ...]
    slots: tuple[PortalSlot, ...]


@dataclass(frozen=True)
class FileEntry:
    """Integrity record for one archive member."""

    bytes: int
    sha256: str


@dataclass(frozen=True)
class CartridgeHeader:
    """Manifest fields passed to `write_cartridge` (member inventory is computed by the writer)."""

    payload_kind: str
    base_model: str
    revision: str
    portal: PortalMeta | None = None
    decoder_sha256: str | None = None


@dataclass(frozen=True)
class Artifact:
    """Validated immutable `.soul` / `.imprint` cartridge descriptor."""

    path: Path
    digest: str
    base: BaseRef
    payload_kind: str
    portal: PortalMeta | None = None
    decoder_sha256: str | None = None
    files: dict[str, FileEntry] = field(default_factory=dict)
    has_card: bool = False


@dataclass(frozen=True)
class SelectorTerm:
    """One parsed `(alias, weight)` entry from a model selector string."""

    name: str
    weight: float


@dataclass(frozen=True)
class Term:
    """One resolved `(artifact, weight)` term ready for serving or blending."""

    artifact: Artifact
    weight: float


@dataclass(frozen=True)
class ChatSpec:
    """Request parameters for stateless OpenAI-compatible or CLI multi-soul generation."""

    model: str
    messages: tuple[tuple[str, str], ...]
    max_tokens: int = 256
    temperature: float = 0.7
    repetition_penalty: float = 1.05
    stream: bool = False
    include_usage: bool = False


@dataclass(frozen=True)
class Delta:
    """One streamed or final generation event emitted by `EngineProtocol.stream_chat`."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None  # "stop" | "length" | None


@dataclass(frozen=True)
class CompileSpec:
    """Parameters for building a standalone `.soul` cartridge on the active base model."""

    name: str
    base: BaseRef
    examples: tuple[tuple[str, str], ...] = ()
    teacher_prompt: str = ""
    train_prompts: tuple[str, ...] = ()
    val_prompts: tuple[str, ...] = ()
    steps: int = 32
    lr: float = 4e-4
    kl_weight: float = 0.3
    recipe: str = "fast"  # "fast" (L8 MLP) | "deep" (L24 attn + anchors)
    include_card: bool = True
    replace: bool = False


@dataclass(frozen=True)
class Job:
    """Persisted status record for an asynchronous cartridge compile job."""

    id: str
    name: str
    base_model: str
    revision: str
    state: str  # queued | running | succeeded | failed | cancelled | interrupted
    result_digest: str | None = None
    error_code: str | None = None
    error_detail: str = ""
    created_at: int = 0
    updated_at: int = 0


def _parse_weight(raw: str) -> float:
    if not _DECIMAL_WEIGHT_RE.match(raw):
        raise make_error(
            "invalid_selector",
            f"Invalid weight {raw!r}: expected finite signed decimal in [-2, 2] without exponent.",
        )
    val = float(raw)
    if not math.isfinite(val) or val < -2.0 or val > 2.0:
        raise make_error(
            "invalid_selector",
            f"Weight {val} out of allowed range [-2.0, 2.0].",
        )
    return val


def parse_selector(selector: str) -> tuple[SelectorTerm, ...]:
    """Parse `base` or `name[@weight](+name:weight){0,3}` into ordered `(name, weight)` terms.

    - `base` (or `imprint:base`) returns an empty tuple `()`.
    - Leading `imprint:` prefix is accepted as sugar (e.g. `imprint:wenna` -> `wenna`).
    - First term defaults to weight `1.0` unless `@weight` is given; subsequent `+name:weight`
      terms require an explicit `:weight`.
    - Duplicate names and weights outside `[-2.0, 2.0]` raise `ImprintError("invalid_selector")`.
    """
    if not isinstance(selector, str):
        raise make_error("invalid_selector", "Model selector must be a string.")
    s = selector.strip()
    if s.startswith("imprint:"):
        s = s[len("imprint:") :]
    if not s:
        raise make_error("invalid_selector", "Model selector must not be empty.")
    if s == "base":
        return ()

    # Split on '+' that starts a blend term (not a leading '+' inside a weight after '@' or ':').
    parts: list[str] = []
    cur: list[str] = []
    for idx, ch in enumerate(s):
        if ch == "+" and idx > 0 and s[idx - 1] not in ("@", ":"):
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))

    if len(parts) > MAX_SELECTOR_TERMS:
        raise make_error(
            "invalid_selector",
            f"Selector has {len(parts)} terms; maximum supported blend size is {MAX_SELECTOR_TERMS}.",
        )

    terms: list[SelectorTerm] = []
    seen: set[str] = set()
    for i, part in enumerate(parts):
        if not part:
            raise make_error("invalid_selector", f"Empty blend term in selector {selector!r}.")
        if i == 0:
            if ":" in part:
                raise make_error(
                    "invalid_selector",
                    f"First term {part!r} must use '@weight' (not ':weight').",
                )
            if "@" in part:
                name, raw_w = part.split("@", 1)
                weight = _parse_weight(raw_w)
            else:
                name, weight = part, 1.0
        else:
            if "@" in part or ":" not in part:
                raise make_error(
                    "invalid_selector",
                    f"Blend term {part!r} must use '+name:weight' syntax.",
                )
            name, raw_w = part.split(":", 1)
            weight = _parse_weight(raw_w)
        validate_soul_name(name)
        if name in seen:
            raise make_error("invalid_selector", f"Duplicate soul {name!r} in selector {selector!r}.")
        seen.add(name)
        terms.append(SelectorTerm(name=name, weight=weight))
    return tuple(terms)


@runtime_checkable
class EngineProtocol(Protocol):
    """Minimal contract consumed by `ModelService` so registry/service stay decoupled from MLX."""

    def base_ref(self) -> BaseRef: ...

    def stream_chat(
        self, req: ChatSpec, terms: tuple[Term, ...], cancel: threading.Event
    ) -> Iterator[Delta]: ...

    def compile_cartridge(
        self, req: CompileSpec, dest: Path, cancel: threading.Event
    ) -> Artifact: ...

    def generate_card(self, terms: tuple[Term, ...], cancel: threading.Event) -> str: ...
