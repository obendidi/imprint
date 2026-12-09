"""Pure-Python `.soul` / `.imprint` cartridge reader, validator, writer, and legacy converter.

Implements the `imprint-cartridge/v1` ZIP archive contract with strict allowlisted members,
zero raw training text, complete F32 PorTAL tensor validation, and reserved 1,024-byte
`portal_linear_256` payload support. Intentionally imports NO MLX modules.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load as st_load
from safetensors.numpy import save as st_save

from imprint.config import (
    CANONICAL_PROJ_NAMES,
    LINEAR_ATTN_PROJS,
    PROJ_NAMES,
    SELF_ATTN_PROJS,
    SHORT_ALIGN_NAMES,
)
from imprint.contracts import (
    ALLOWED_ARCHIVE_MEMBERS,
    ALLOWED_PAYLOAD_KINDS,
    CARTRIDGE_FORMAT,
    PAYLOAD_PORTAL_FULL,
    PAYLOAD_PORTAL_LINEAR_256,
    Artifact,
    BaseRef,
    CartridgeHeader,
    FileEntry,
    PortalMeta,
    PortalSlot,
    make_error,
)

MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_CARD_BYTES = 64 * 1024
MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 134_217_728  # 512 MiB of float32

_BASE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ALIGN_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
_ALLOWED_MEMBER_SET = frozenset(ALLOWED_ARCHIVE_MEMBERS)
_PROJS_BY_KIND: dict[str, frozenset[str]] = {
    "mlp": frozenset(PROJ_NAMES),
    "self_attn": frozenset(SELF_ATTN_PROJS),
    "linear_attn": frozenset(LINEAR_ATTN_PROJS),
}
_VALID_PROJS = frozenset(CANONICAL_PROJ_NAMES)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_loads(raw: bytes) -> dict[str, Any]:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise make_error("invalid_archive", f"Duplicate JSON key {k!r} in manifest.")
            out[k] = v
        return out

    def _reject_const(val: str) -> Any:
        raise make_error("invalid_archive", f"Non-finite JSON constant {val!r} in manifest.")

    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_const,
        )
    except Exception as exc:
        if hasattr(exc, "code"):
            raise
        raise make_error("invalid_archive", f"Invalid UTF-8 JSON manifest: {exc}") from exc
    if not isinstance(obj, dict):
        raise make_error("invalid_archive", "Manifest root must be a JSON object.")
    return obj


def _check_pos_int(val: Any, name: str, *, lo: int = 1, hi: int = 131072) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise make_error("invalid_archive", f"Manifest field {name!r} must be an integer in [{lo}, {hi}].")
    return val


def _parse_portal_meta(raw: Any) -> PortalMeta:
    if not isinstance(raw, dict):
        raise make_error("invalid_archive", "Manifest 'portal' must be an object.")
    expected_keys = {
        "first_layer",
        "num_layers",
        "num_experts",
        "latent_dim",
        "hidden_dim",
        "canonical_dim",
        "rank",
        "alpha",
        "router_enabled",
        "proj_names",
        "slots",
    }
    if set(raw.keys()) != expected_keys:
        missing = sorted(expected_keys - set(raw.keys()))
        extra = sorted(set(raw.keys()) - expected_keys)
        raise make_error("invalid_archive", f"Invalid 'portal' keys (missing={missing}, extra={extra}).")

    first_layer = _check_pos_int(raw["first_layer"], "first_layer", lo=0)
    num_layers = _check_pos_int(raw["num_layers"], "num_layers", lo=1)
    num_experts = _check_pos_int(raw["num_experts"], "num_experts", lo=0)
    latent_dim = _check_pos_int(raw["latent_dim"], "latent_dim", lo=1)
    hidden_dim = _check_pos_int(raw["hidden_dim"], "hidden_dim", lo=1)
    canonical_dim = _check_pos_int(raw["canonical_dim"], "canonical_dim", lo=1)
    rank = _check_pos_int(raw["rank"], "rank", lo=1, hi=128)
    alpha_raw = raw["alpha"]
    if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)) or not math.isfinite(float(alpha_raw)) or float(alpha_raw) <= 0.0:
        raise make_error("invalid_archive", "Manifest 'portal.alpha' must be a positive finite number.")
    alpha = float(alpha_raw)
    if not isinstance(raw["router_enabled"], bool):
        raise make_error("invalid_archive", "Manifest 'portal.router_enabled' must be boolean.")
    router_enabled = raw["router_enabled"]
    if num_experts == 0 and router_enabled:
        raise make_error("invalid_archive", "Dense model cartridge cannot have router_enabled=true.")

    proj_raw = raw["proj_names"]
    if not isinstance(proj_raw, list) or not (1 <= len(proj_raw) <= 10):
        raise make_error("invalid_archive", "Manifest 'portal.proj_names' must have 1..10 items.")
    proj_names: list[str] = []
    seen_p: set[str] = set()
    for p in proj_raw:
        if not isinstance(p, str) or p not in _VALID_PROJS or p in seen_p:
            raise make_error("invalid_archive", f"Invalid or duplicate proj_name {p!r}.")
        seen_p.add(p)
        proj_names.append(p)

    slots_raw = raw["slots"]
    if not isinstance(slots_raw, list) or not (1 <= len(slots_raw) <= 2048):
        raise make_error("invalid_archive", "Manifest 'portal.slots' must have 1..2048 items.")
    slots: list[PortalSlot] = []
    seen_loc: set[tuple[int, str, str]] = set()
    align_dims: dict[str, tuple[int, int]] = {}
    for entry in slots_raw:
        if not isinstance(entry, list) or len(entry) != 6:
            raise make_error("invalid_archive", "Each portal slot must be a 6-element array.")
        layer_idx = _check_pos_int(entry[0], "slot.layer_idx", lo=0)
        kind = entry[1]
        proj = entry[2]
        align_key = entry[3]
        in_f = _check_pos_int(entry[4], "slot.in_features", lo=1)
        out_f = _check_pos_int(entry[5], "slot.out_features", lo=1)
        if not isinstance(kind, str) or kind not in _PROJS_BY_KIND:
            raise make_error("invalid_archive", f"Invalid slot module_kind {kind!r}.")
        if not isinstance(proj, str) or proj not in seen_p or proj not in _PROJS_BY_KIND[kind]:
            raise make_error("invalid_archive", f"Invalid slot projection {proj!r} for kind {kind!r}.")
        if not isinstance(align_key, str) or not _ALIGN_KEY_RE.match(align_key):
            raise make_error("invalid_archive", f"Invalid slot align_key {align_key!r}.")
        if not (0 <= layer_idx - first_layer < num_layers):
            raise make_error(
                "invalid_archive",
                f"Slot layer_idx {layer_idx} outside [{first_layer}, {first_layer + num_layers}).",
            )
        loc = (layer_idx, kind, proj)
        if loc in seen_loc:
            raise make_error("invalid_archive", f"Duplicate physical slot {loc}.")
        seen_loc.add(loc)
        prev_dim = align_dims.get(align_key)
        if prev_dim is not None and prev_dim != (in_f, out_f):
            raise make_error("invalid_archive", f"Inconsistent dimensions for align_key {align_key!r}.")
        align_dims[align_key] = (in_f, out_f)
        slots.append(PortalSlot(layer_idx, kind, proj, align_key, in_f, out_f))

    return PortalMeta(
        first_layer=first_layer,
        num_layers=num_layers,
        num_experts=num_experts,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        canonical_dim=canonical_dim,
        rank=rank,
        alpha=alpha,
        router_enabled=router_enabled,
        proj_names=tuple(proj_names),
        slots=tuple(slots),
    )


def _portal_meta_to_dict(meta: PortalMeta) -> dict[str, Any]:
    return {
        "first_layer": meta.first_layer,
        "num_layers": meta.num_layers,
        "num_experts": meta.num_experts,
        "latent_dim": meta.latent_dim,
        "hidden_dim": meta.hidden_dim,
        "canonical_dim": meta.canonical_dim,
        "rank": meta.rank,
        "alpha": meta.alpha,
        "router_enabled": meta.router_enabled,
        "proj_names": list(meta.proj_names),
        "slots": [s.to_list() for s in meta.slots],
    }


def _check_safetensors_header_no_metadata(raw: bytes) -> None:
    if len(raw) < 8:
        raise make_error("invalid_tensor", "Truncated safetensors buffer.")
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    if hdr_len > MAX_MANIFEST_BYTES or 8 + hdr_len > len(raw):
        raise make_error("invalid_tensor", "Corrupt safetensors header length.")
    hdr = _strict_json_loads(raw[8 : 8 + hdr_len])
    if "__metadata__" in hdr and hdr["__metadata__"]:
        raise make_error("invalid_tensor", "Free-text safetensors __metadata__ is disallowed in cartridges.")
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise make_error("invalid_tensor", f"Malformed safetensors header entry for {k!r}.")
        shape = info.get("shape", [])
        if not isinstance(shape, list):
            raise make_error("invalid_tensor", f"Malformed safetensors shape for {k!r}.")
        elems = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise make_error("invalid_tensor", f"Invalid dimension {dim!r} for tensor {k!r}.")
            elems *= dim
        if elems > MAX_TENSOR_ELEMENTS:
            raise make_error("limit_exceeded", f"Tensor {k!r} exceeds maximum element bound.")


def _safe_st_load(raw: bytes) -> dict[str, np.ndarray]:
    _check_safetensors_header_no_metadata(raw)
    try:
        return st_load(raw)
    except Exception as exc:
        if hasattr(exc, "code"):
            raise
        raise make_error("invalid_tensor", f"Corrupt safetensors payload: {exc}") from exc


def _expected_portal_shapes(meta: PortalMeta) -> dict[str, tuple[int, ...]]:
    L, H, Z, C, R, P, E = (
        meta.num_layers,
        meta.hidden_dim,
        meta.latent_dim,
        meta.canonical_dim,
        meta.rank,
        len(meta.proj_names),
        meta.num_experts,
    )
    shapes: dict[str, tuple[int, ...]] = {
        "z_user": (Z,),
        "core.layer_emb": (L, H),
        "core.proj_emb": (P, H),
        "core.film_gamma.weight": (H, Z),
        "core.film_gamma.bias": (H,),
        "core.film_beta.weight": (H, Z),
        "core.film_beta.bias": (H,),
        "core.trunk_fc1.weight": (H, H),
        "core.trunk_fc1.bias": (H,),
        "core.trunk_fc2.weight": (H, H),
        "core.trunk_fc2.bias": (H,),
        "core.head_a.weight": (C * R, H),
        "core.head_a.bias": (C * R,),
        "core.head_b.weight": (C * R, H),
        "core.head_b.bias": (C * R,),
        "alignment.router_bias": (L, max(E, 1)),
    }
    align_dims: dict[str, tuple[int, int]] = {}
    for s in meta.slots:
        align_dims[s.align_key] = (s.in_features, s.out_features)
    for key, (in_f, out_f) in align_dims.items():
        shapes[f"alignment.p_in_{key}"] = (in_f, C)
        shapes[f"alignment.p_out_{key}"] = (C, out_f)
    return shapes


def validate_portal_tensors(meta: PortalMeta, weights: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Validate complete, exact, finite F32 PorTAL weight dict against `meta`."""
    expected = _expected_portal_shapes(meta)
    got_keys = set(weights.keys())
    exp_keys = set(expected.keys())
    if got_keys != exp_keys:
        missing = sorted(exp_keys - got_keys)
        extra = sorted(got_keys - exp_keys)
        raise make_error(
            "invalid_tensor",
            f"PorTAL tensor key mismatch (missing={missing[:5]}, extra={extra[:5]}).",
        )
    out: dict[str, np.ndarray] = {}
    for k, exp_shape in expected.items():
        arr = np.asarray(weights[k])
        if arr.dtype != np.float32:
            raise make_error("invalid_tensor", f"Tensor {k!r} must be float32, got {arr.dtype}.")
        if tuple(arr.shape) != exp_shape:
            raise make_error(
                "invalid_tensor",
                f"Tensor {k!r} shape mismatch: expected {exp_shape}, got {tuple(arr.shape)}.",
            )
        if not np.isfinite(arr).all():
            raise make_error("invalid_tensor", f"Tensor {k!r} contains NaN or Inf.")
        out[k] = np.ascontiguousarray(arr, dtype=np.float32)
    if meta.num_experts == 0 and np.any(out["alignment.router_bias"] != 0.0):
        raise make_error("invalid_tensor", "Dense model cartridge must have zero alignment.router_bias.")
    return out


def _validate_zip_and_read(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    if not path.is_file():
        raise make_error("invalid_archive", f"Cartridge not found: {path}")
    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise make_error("invalid_archive", f"Not a valid ZIP archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        seen_names: set[str] = set()
        total_uncompressed = 0
        raw_members: dict[str, bytes] = {}
        for info in infos:
            name = info.filename
            if name in seen_names:
                raise make_error("invalid_archive", f"Duplicate ZIP member {name!r}.")
            seen_names.add(name)
            try:
                name.encode("ascii")
            except UnicodeEncodeError as exc:
                raise make_error("invalid_archive", f"Non-ASCII ZIP member name {name!r}.") from exc
            if info.is_dir() or name.endswith("/") or ".." in name.split("/") or name.startswith("/"):
                raise make_error("invalid_archive", f"Disallowed ZIP entry {name!r}.")
            if info.flag_bits & 0x1:
                raise make_error("invalid_archive", f"Encrypted ZIP member {name!r} is disallowed.")
            # Reject symlinks (UNIX mode 0o120000 in upper 16 bits of external_attr)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise make_error("invalid_archive", f"Symlink ZIP member {name!r} is disallowed.")
            if name not in _ALLOWED_MEMBER_SET:
                raise make_error("invalid_archive", f"Undeclared or forbidden ZIP member {name!r}.")
            member_limit = (
                MAX_MANIFEST_BYTES
                if name == "manifest.json"
                else MAX_CARD_BYTES
                if name == "card.md"
                else MAX_MEMBER_BYTES
            )
            if info.file_size > member_limit:
                raise make_error("limit_exceeded", f"Member {name!r} exceeds size limit ({member_limit} bytes).")
            try:
                with zf.open(info, "r") as member_fp:
                    data = member_fp.read(member_limit + 1)
            except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, ValueError) as exc:
                raise make_error("invalid_archive", f"Corrupt ZIP member {name!r}: {exc}") from exc
            if len(data) > member_limit:
                raise make_error("limit_exceeded", f"Member {name!r} decompressed size exceeds limit.")
            if len(data) != info.file_size:
                raise make_error("invalid_archive", f"Size mismatch reading ZIP member {name!r}.")
            total_uncompressed += len(data)
            if total_uncompressed > MAX_TOTAL_BYTES:
                raise make_error("limit_exceeded", "Archive uncompressed size exceeds 512 MiB limit.")
            raw_members[name] = data

    if "manifest.json" not in raw_members:
        raise make_error("invalid_archive", "Cartridge archive is missing manifest.json.")
    manifest = _strict_json_loads(raw_members["manifest.json"])
    return manifest, raw_members


def _validate_manifest_and_members(
    manifest: dict[str, Any], raw_members: dict[str, bytes]
) -> tuple[BaseRef, str, PortalMeta | None, str | None, dict[str, FileEntry]]:
    if manifest.get("format") != CARTRIDGE_FORMAT:
        raise make_error(
            "unsupported_format",
            f"Unsupported cartridge format {manifest.get('format')!r}; expected {CARTRIDGE_FORMAT!r}.",
        )
    allowed_top = {"format", "payload_kind", "base_model", "revision", "files", "portal", "decoder_sha256"}
    extra_top = sorted(set(manifest.keys()) - allowed_top)
    if extra_top:
        raise make_error("invalid_archive", f"Unknown top-level manifest keys: {extra_top}.")

    payload_kind = manifest.get("payload_kind")
    if payload_kind not in ALLOWED_PAYLOAD_KINDS:
        raise make_error("unsupported_format", f"Unsupported payload_kind {payload_kind!r}.")

    base_model = manifest.get("base_model")
    if not isinstance(base_model, str) or len(base_model) > 192 or not _BASE_MODEL_RE.match(base_model):
        raise make_error("invalid_archive", f"Invalid base_model {base_model!r}.")
    revision = manifest.get("revision")
    if not isinstance(revision, str) or not _HEX40_RE.match(revision):
        raise make_error("invalid_archive", f"Invalid 40-hex revision {revision!r}.")

    files_raw = manifest.get("files")
    if not isinstance(files_raw, dict):
        raise make_error("invalid_archive", "Manifest 'files' must be an object.")
    files: dict[str, FileEntry] = {}
    for fname, finfo in files_raw.items():
        if fname == "manifest.json" or fname not in _ALLOWED_MEMBER_SET:
            raise make_error("invalid_archive", f"Invalid declared file member {fname!r}.")
        if not isinstance(finfo, dict) or set(finfo.keys()) != {"bytes", "sha256"}:
            raise make_error("invalid_archive", f"Invalid file entry for {fname!r}.")
        fbytes = _check_pos_int(finfo["bytes"], f"files.{fname}.bytes", lo=1, hi=MAX_MEMBER_BYTES)
        fsha = finfo["sha256"]
        if not isinstance(fsha, str) or not _HEX64_RE.match(fsha):
            raise make_error("invalid_archive", f"Invalid sha256 for {fname!r}.")
        files[fname] = FileEntry(bytes=fbytes, sha256=fsha)

    if ("peft/adapter_config.json" in files) != ("peft/adapter_model.safetensors" in files):
        raise make_error("invalid_archive", "PEFT files must include both adapter_config.json and adapter_model.safetensors.")

    # Exact member set match
    if set(raw_members.keys()) != ({"manifest.json"} | set(files.keys())):
        raise make_error("invalid_archive", "Archive member set does not match manifest.files.")

    # Verify every declared file size & sha256
    for fname, entry in files.items():
        data = raw_members[fname]
        if len(data) != entry.bytes:
            raise make_error("digest_mismatch", f"Byte count mismatch for {fname!r}.")
        if _sha256_bytes(data) != entry.sha256:
            raise make_error("digest_mismatch", f"SHA-256 mismatch for {fname!r}.")

    portal: PortalMeta | None = None
    decoder_sha256: str | None = None
    if payload_kind == PAYLOAD_PORTAL_FULL:
        if "decoder_sha256" in manifest or "portal" not in manifest:
            raise make_error("invalid_archive", "portal_full requires 'portal' and forbids 'decoder_sha256'.")
        if "adapter.safetensors" not in files or "z_user.f32" in files:
            raise make_error("invalid_archive", "portal_full requires adapter.safetensors and forbids z_user.f32.")
        portal = _parse_portal_meta(manifest["portal"])
    else:
        if "portal" in manifest or "decoder_sha256" not in manifest:
            raise make_error("invalid_archive", "portal_linear_256 requires 'decoder_sha256' and forbids 'portal'.")
        dsha = manifest["decoder_sha256"]
        if not isinstance(dsha, str) or not _HEX64_RE.match(dsha):
            raise make_error("invalid_archive", "Invalid decoder_sha256.")
        decoder_sha256 = dsha
        if set(files.keys()) - {"z_user.f32", "card.md"} or "z_user.f32" not in files:
            raise make_error("invalid_archive", "portal_linear_256 allows only z_user.f32 and optional card.md.")
        if files["z_user.f32"].bytes != 1024:
            raise make_error("invalid_tensor", "z_user.f32 must be exactly 1,024 bytes.")
        z_arr = np.frombuffer(raw_members["z_user.f32"], dtype="<f4")
        if z_arr.shape != (256,) or not np.isfinite(z_arr).all():
            raise make_error("invalid_tensor", "z_user.f32 must hold 256 finite little-endian float32 values.")

    if "card.md" in raw_members:
        try:
            raw_members["card.md"].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise make_error("invalid_archive", "card.md must be valid UTF-8.") from exc

    return BaseRef(model_id=base_model, revision=revision), payload_kind, portal, decoder_sha256, files


def inspect_cartridge(path: Path) -> Artifact:
    """Validate an immutable `.soul` / `.imprint` archive and return its `Artifact` descriptor."""
    path = Path(path)
    manifest, raw_members = _validate_zip_and_read(path)
    base, payload_kind, portal, decoder_sha256, files = _validate_manifest_and_members(manifest, raw_members)
    if payload_kind == PAYLOAD_PORTAL_FULL:
        assert portal is not None
        tensors = _safe_st_load(raw_members["adapter.safetensors"])
        validate_portal_tensors(portal, tensors)
    return Artifact(
        path=path,
        digest=_sha256_file(path),
        base=base,
        payload_kind=payload_kind,
        portal=portal,
        decoder_sha256=decoder_sha256,
        files=files,
        has_card="card.md" in files,
    )


def read_portal_with_artifact(path: Path) -> tuple[Artifact, PortalMeta, dict[str, np.ndarray]]:
    """Validate a `portal_full` cartridge once and return `(Artifact, PortalMeta, f32_weights)`."""
    path = Path(path)
    manifest, raw_members = _validate_zip_and_read(path)
    base, payload_kind, portal, decoder_sha256, files = _validate_manifest_and_members(manifest, raw_members)
    if payload_kind != PAYLOAD_PORTAL_FULL or portal is None:
        raise make_error("decoder_unavailable", f"Cartridge payload_kind is {payload_kind!r}, not 'portal_full'.")
    weights = validate_portal_tensors(portal, _safe_st_load(raw_members["adapter.safetensors"]))
    art = Artifact(
        path=path,
        digest=_sha256_file(path),
        base=base,
        payload_kind=payload_kind,
        portal=portal,
        decoder_sha256=decoder_sha256,
        files=files,
        has_card="card.md" in files,
    )
    return art, portal, weights


def read_portal(path: Path) -> tuple[PortalMeta, dict[str, np.ndarray]]:
    """Validate a `portal_full` cartridge and return `(PortalMeta, validated_f32_weights)`."""
    _, portal, weights = read_portal_with_artifact(path)
    return portal, weights


def read_card(path: Path) -> str | None:
    """Return the validated UTF-8 `card.md` specimen sheet if present in the cartridge."""
    path = Path(path)
    manifest, raw_members = _validate_zip_and_read(path)
    _validate_manifest_and_members(manifest, raw_members)
    if "card.md" not in raw_members:
        return None
    return raw_members["card.md"].decode("utf-8")


def write_cartridge(path: Path, header: CartridgeHeader, members: Mapping[str, bytes]) -> Artifact:
    """Atomically write a deterministic, strictly validated `imprint-cartridge/v1` ZIP archive."""
    path = Path(path)
    for fname in members:
        if fname == "manifest.json" or fname not in _ALLOWED_MEMBER_SET:
            raise make_error("invalid_archive", f"Forbidden archive member {fname!r}.")

    file_inv: dict[str, dict[str, Any]] = {}
    for fname in sorted(members):
        data = members[fname]
        file_inv[fname] = {"bytes": len(data), "sha256": _sha256_bytes(data)}

    manifest: dict[str, Any] = {
        "format": CARTRIDGE_FORMAT,
        "payload_kind": header.payload_kind,
        "base_model": header.base_model,
        "revision": header.revision,
        "files": file_inv,
    }
    if header.payload_kind == PAYLOAD_PORTAL_FULL:
        if header.portal is None:
            raise make_error("invalid_archive", "portal_full header requires PortalMeta.")
        manifest["portal"] = _portal_meta_to_dict(header.portal)
    elif header.payload_kind == PAYLOAD_PORTAL_LINEAR_256:
        if header.decoder_sha256 is None:
            raise make_error("invalid_archive", "portal_linear_256 header requires decoder_sha256.")
        manifest["decoder_sha256"] = header.decoder_sha256
    else:
        raise make_error("unsupported_format", f"Unsupported payload_kind {header.payload_kind!r}.")

    manifest_bytes = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    all_members = {"manifest.json": manifest_bytes, **dict(members)}
    # Validate before touching disk
    _, payload_kind, portal, _, _ = _validate_manifest_and_members(manifest, all_members)
    if payload_kind == PAYLOAD_PORTAL_FULL and portal is not None:
        validate_portal_tensors(portal, _safe_st_load(all_members["adapter.safetensors"]))

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for fname in sorted(all_members):
                zi = zipfile.ZipInfo(filename=fname, date_time=_FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_STORED
                zi.external_attr = 0o100644 << 16
                zf.writestr(zi, all_members[fname])
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return inspect_cartridge(path)


def write_portal_cartridge(
    path: Path,
    *,
    base: BaseRef,
    portal: PortalMeta,
    weights: Mapping[str, np.ndarray],
    card_md: str | None = None,
    peft_files: Mapping[str, bytes] | None = None,
) -> Artifact:
    """Serialize validated F32 PorTAL weights into a clean `portal_full` `.soul` cartridge."""
    clean_weights = validate_portal_tensors(portal, weights)
    st_bytes = st_save(clean_weights)
    members: dict[str, bytes] = {"adapter.safetensors": st_bytes}
    if card_md is not None:
        members["card.md"] = card_md.encode("utf-8")
    if peft_files:
        for k, v in peft_files.items():
            members[k] = v
    header = CartridgeHeader(
        payload_kind=PAYLOAD_PORTAL_FULL,
        base_model=base.model_id,
        revision=base.revision,
        portal=portal,
    )
    return write_cartridge(path, header, members)


def convert_legacy_bundle(
    npz_path: Path,
    *,
    dest: Path,
    base: BaseRef,
    num_hidden_layers: int | None = None,
    alpha: float | None = None,
    router_enabled: bool | None = None,
    card_md: str | None = None,
) -> Artifact:
    """Explicitly convert a legacy `active_imprint.npz` (+ sibling `.json`) to a v1 `.soul` cartridge.

    Rejects incomplete `z_user + core` transfer bundles (`invalid_tensor`) and ambiguous nonzero
    router bias with unknown enable state (`invalid_archive`).
    """
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise make_error("invalid_archive", f"Legacy bundle not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as npz:
        raw_weights = {k: np.asarray(npz[k], dtype=np.float32) for k in npz.files}

    if not any(k.startswith("alignment.p_in_") for k in raw_weights):
        raise make_error(
            "invalid_tensor",
            "Legacy bundle has no alignment weights (transfer-only z_user+core bundles cannot stand alone).",
        )

    meta_path = npz_path.with_suffix(".json")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    layer_emb = raw_weights["core.layer_emb"]
    proj_emb = raw_weights["core.proj_emb"]
    num_layers, hidden_dim = int(layer_emb.shape[0]), int(layer_emb.shape[1])
    latent_dim = int(raw_weights["z_user"].shape[0])
    p_in_any = next(raw_weights[k] for k in raw_weights if k.startswith("alignment.p_in_"))
    canonical_dim = int(p_in_any.shape[1])
    rank = int(raw_weights["core.head_a.weight"].shape[0]) // canonical_dim

    rb = raw_weights.get("alignment.router_bias")
    if rb is None:
        rb = np.zeros((num_layers, 1), dtype=np.float32)
        raw_weights["alignment.router_bias"] = rb
    num_experts = int(meta.get("num_experts", 0 if rb.shape[1] == 1 else rb.shape[1]))
    if num_experts == 0 and np.any(rb != 0.0):
        num_experts = int(rb.shape[1])

    if router_enabled is None:
        if "use_router_bias" in meta:
            router_enabled = bool(meta["use_router_bias"])
        elif np.any(rb != 0.0):
            raise make_error(
                "invalid_archive",
                "Legacy bundle has nonzero router_bias without use_router_bias in metadata; pass router_enabled explicitly.",
            )
        else:
            router_enabled = False

    resolved_alpha = (
        float(alpha)
        if alpha is not None
        else float(meta["alpha"])
        if "alpha" in meta
        else 8.0
    )

    # Resolve total model layers so relative layers map to physical absolute layer indices
    if num_hidden_layers is None:
        from imprint.lora_export import HF_TARGETS

        target = HF_TARGETS.get(base.model_id)
        if target is None:
            raise make_error(
                "invalid_archive",
                f"Unknown layer count for {base.model_id}; pass num_hidden_layers explicitly.",
            )
        num_hidden_layers = target.num_hidden_layers
    first_layer = num_hidden_layers - num_layers
    if first_layer < 0:
        raise make_error("invalid_archive", f"num_layers ({num_layers}) exceeds num_hidden_layers ({num_hidden_layers}).")

    raw_slots = meta.get("slots")
    raw_projs = meta.get("proj_names")
    if isinstance(raw_slots, list) and isinstance(raw_projs, list):
        proj_names = tuple(str(p) for p in raw_projs)
        slots: list[PortalSlot] = []
        for s in raw_slots:
            rel_l, kind, proj, akey = int(s[0]), str(s[1]), str(s[2]), str(s[3])
            in_f = int(raw_weights[f"alignment.p_in_{akey}"].shape[0])
            out_f = int(raw_weights[f"alignment.p_out_{akey}"].shape[1])
            slots.append(PortalSlot(first_layer + rel_l, kind, proj, akey, in_f, out_f))
    else:
        if int(proj_emb.shape[0]) > len(PROJ_NAMES):
            raise make_error(
                "invalid_archive",
                "Legacy bundle has >3 projection types without slots/proj_names metadata.",
            )
        proj_names = PROJ_NAMES[: int(proj_emb.shape[0])]
        slots = []
        for rel_l in range(num_layers):
            for proj in proj_names:
                akey = SHORT_ALIGN_NAMES[proj]
                in_f = int(raw_weights[f"alignment.p_in_{akey}"].shape[0])
                out_f = int(raw_weights[f"alignment.p_out_{akey}"].shape[1])
                slots.append(PortalSlot(first_layer + rel_l, "mlp", proj, akey, in_f, out_f))

    portal = PortalMeta(
        first_layer=first_layer,
        num_layers=num_layers,
        num_experts=num_experts,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        canonical_dim=canonical_dim,
        rank=rank,
        alpha=resolved_alpha,
        router_enabled=router_enabled,
        proj_names=proj_names,
        slots=tuple(slots),
    )
    return write_portal_cartridge(dest, base=base, portal=portal, weights=raw_weights, card_md=card_md)
