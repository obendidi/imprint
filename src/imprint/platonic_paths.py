"""Unified resolution for optional Platonic Soul calibration artifacts.

Single override environment variable: `IMPRINT_PLATONIC_DIR`.
- Set to `""` (empty string) to explicitly disable external calibration files (fallback mode).
- Set to a path to require that directory (raises FileNotFoundError if missing).
- Unset: checks `~/.cache/imprint/platonic`, then `<git-common-dir>/lab/platonic-soul` read-only.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CACHE_HOME = Path.home() / ".cache" / "imprint" / "platonic"


def _legacy_lab_dir() -> Path | None:
    git_dir = Path(__file__).resolve().parents[2] / ".git"
    if git_dir.is_file():
        git_dir = git_dir.parent / git_dir.read_text().strip().removeprefix("gitdir: ")
        common = git_dir / "commondir"
        if common.is_file():
            git_dir = (git_dir / common.read_text().strip()).resolve()
    candidate = git_dir / "lab" / "platonic-soul"
    return candidate if candidate.is_dir() else None


def resolve_platonic_dir(*, legacy_env: str | None = None) -> Path | None:
    """Resolve the calibration artifact directory, or None when explicitly disabled/absent."""
    if legacy_env is not None and legacy_env in os.environ:
        raw = os.environ[legacy_env].strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"{legacy_env} points to a missing path: {p}")
        return p

    if "IMPRINT_PLATONIC_DIR" in os.environ:
        raw = os.environ["IMPRINT_PLATONIC_DIR"].strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"IMPRINT_PLATONIC_DIR points to a missing path: {p}")
        return p

    if DEFAULT_CACHE_HOME.is_dir():
        return DEFAULT_CACHE_HOME
    return _legacy_lab_dir()


def resolve_writable_cache_dir() -> Path | None:
    """Return a writable cache directory outside `.git/`, or None if external assets are disabled."""
    if "PLATONIC_CACHE_DIR" in os.environ:
        raw = os.environ["PLATONIC_CACHE_DIR"].strip()
        return Path(raw).expanduser() if raw else None
    if "IMPRINT_PLATONIC_DIR" in os.environ:
        raw = os.environ["IMPRINT_PLATONIC_DIR"].strip()
        return (Path(raw).expanduser() / "cache") if raw else None
    return DEFAULT_CACHE_HOME / "cache"


def find_first_file(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None
