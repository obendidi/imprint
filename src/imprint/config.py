"""Configuration and curated open-weights MoE model registry for Imprint."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Single source of truth for PorTAL projection names and alignment keys (pure Python, no MLX).
PROJ_NAMES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
SELF_ATTN_PROJS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEAR_ATTN_PROJS: tuple[str, ...] = ("in_proj_qkv", "in_proj_z", "out_proj")
CANONICAL_PROJ_NAMES: tuple[str, ...] = (*PROJ_NAMES, *SELF_ATTN_PROJS, *LINEAR_ATTN_PROJS)
SHORT_ALIGN_NAMES: dict[str, str] = {
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "o_proj": "o",
    "in_proj_qkv": "qkv",
    "in_proj_z": "z",
    "out_proj": "lin_out",
}
BUNDLE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ModelPreset:
    id: str
    label: str
    family: str
    total_params_b: float
    active_params_b: float
    disk_gb: float
    target_kind: str  # "shared_expert" | "shared_mlp" | "attention"
    notes: str


MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="mlx-community/Qwen3.6-35B-A3B-4bit",
        label="Qwen3.6-35B-A3B (4-bit MLX)",
        family="qwen3_5_moe",
        total_params_b=35.0,
        active_params_b=3.0,
        disk_gb=20.4,
        target_kind="shared_expert",
        notes="35B total / 3B active MoE with a dedicated shared expert per block. Primary local model on 48 GB Macs.",
    ),
    ModelPreset(
        id="lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
        label="Gemma-4-26B-A4B (QAT 4-bit MLX)",
        family="gemma4",
        total_params_b=26.0,
        active_params_b=4.0,
        disk_gb=15.6,
        target_kind="shared_mlp",
        notes="26B total / 4B active MoE with a parallel shared MLP + 128 routed experts. Cross-family portability target.",
    ),
    ModelPreset(
        id="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
        label="Qwen3-30B-A3B-2507 (4-bit MLX)",
        family="qwen3_moe",
        total_params_b=30.5,
        active_params_b=3.3,
        disk_gb=17.2,
        target_kind="attention",
        notes="30.5B total / 3.3B active MoE (128 experts, no shared expert). Reference baseline for router-bias tuning.",
    ),
    ModelPreset(
        id="mlx-community/Llama-3.2-3B-Instruct-4bit",
        label="Llama-3.2-3B-Instruct (4-bit MLX, 16 GB tier)",
        family="llama",
        total_params_b=3.2,
        active_params_b=3.2,
        disk_gb=1.8,
        target_kind="mlp",
        notes="1.8 GB 4-bit dense model for 16–24 GB Macs. Supported by both trained .soul adapters and the experimental hub.",
    ),
    ModelPreset(
        id="mlx-community/Qwen3-1.7B-4bit",
        label="Qwen3-1.7B (4-bit MLX, lightweight)",
        family="qwen3",
        total_params_b=1.7,
        active_params_b=1.7,
        disk_gb=1.0,
        target_kind="mlp",
        notes="Fast 1 GB dense fallback for 16 GB laptops or rapid CI demos.",
    ),
)

_GIB = 1024**3
_MODEL_MIN_RAM_GIB: dict[str, float] = {
    "mlx-community/Qwen3.6-35B-A3B-4bit": 48.0,
    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit": 32.0,
    "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit": 32.0,
    "mlx-community/Llama-3.2-3B-Instruct-4bit": 16.0,
    "mlx-community/Qwen3-1.7B-4bit": 16.0,
}


def detect_physical_memory_bytes() -> int | None:
    """Detect total host physical RAM in bytes (macOS `hw.memsize` or POSIX `sysconf`)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=2.0
            ).strip()
            val = int(out)
            if val > 0:
                return val
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def recommend_model_for_memory(mem_bytes: int | None) -> tuple[str, str, str]:
    """Return `(engine_mode, model_id, reason)` for the host's physical RAM tier."""
    if mem_bytes is None or mem_bytes < 16 * _GIB:
        gib = f"{mem_bytes / _GIB:.1f} GiB" if mem_bytes else "unknown"
        return (
            "mock",
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            f"Detected {gib} RAM (<16 GiB); defaulting to preview mode.",
        )
    gib = mem_bytes / _GIB
    if gib < 32.0:
        return (
            "mlx",
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            f"Detected {gib:.0f} GiB RAM (16–24 GiB tier): Llama-3.2-3B-Instruct-4bit (1.8 GB).",
        )
    if gib < 48.0:
        return (
            "mlx",
            "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
            f"Detected {gib:.0f} GiB RAM (32 GiB tier): Gemma-4-26B-A4B-4bit (15.6 GB).",
        )
    return (
        "mlx",
        "mlx-community/Qwen3.6-35B-A3B-4bit",
        f"Detected {gib:.0f} GiB RAM (48+ GiB tier): Qwen3.6-35B-A3B-4bit (20.4 GB).",
    )


def check_model_fits_memory(model_id: str, mem_bytes: int | None) -> tuple[bool, str]:
    """Check whether `model_id` fits safely within the host's physical memory tier."""
    min_gib = _MODEL_MIN_RAM_GIB.get(model_id)
    if min_gib is None or mem_bytes is None:
        return True, ""
    avail_gib = mem_bytes / _GIB
    if avail_gib + 0.5 < min_gib:
        _, rec_model, _ = recommend_model_for_memory(mem_bytes)
        return (
            False,
            f"{model_id} requires at least {min_gib:.0f} GiB RAM, but this machine has "
            f"{avail_gib:.1f} GiB. Use --model {rec_model} (or pass --force to override).",
        )
    return True, ""


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = Path("./data")
    model_id: str = "mlx-community/Qwen3.6-35B-A3B-4bit"
    port_target_model_id: str = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
    engine_mode: str = "mlx"  # "mlx" | "mock"
    adapted_last_n_layers: int = 8
    lora_rank: int = 8
    latent_dim: int = 256
    enable_router_bias: bool = False
    model_id_explicit: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(os.environ.get("IMPRINT_DATA_DIR", "./data")).expanduser().resolve()
        return cls(
            host=os.environ.get("IMPRINT_HOST", "127.0.0.1"),
            port=int(os.environ.get("IMPRINT_PORT", "8765")),
            data_dir=data_dir,
            model_id=os.environ.get("IMPRINT_MODEL", "mlx-community/Qwen3.6-35B-A3B-4bit"),
            port_target_model_id=os.environ.get(
                "IMPRINT_PORT_TARGET_MODEL",
                "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
            ),
            engine_mode=os.environ.get("IMPRINT_ENGINE", "mlx").lower(),
            adapted_last_n_layers=int(os.environ.get("IMPRINT_ADAPTED_LAYERS", "8")),
            lora_rank=int(os.environ.get("IMPRINT_LORA_RANK", "8")),
            latent_dim=int(os.environ.get("IMPRINT_LATENT_DIM", "256")),
            enable_router_bias=os.environ.get("IMPRINT_ROUTER_BIAS", "0") in {"1", "true", "yes"},
            model_id_explicit="IMPRINT_MODEL" in os.environ,
        )
