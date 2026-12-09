"""Unit tests for the pure-Python `imprint-cartridge/v1` `.soul` archive contract."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save as st_save

from imprint.cartridge import (
    convert_legacy_bundle,
    inspect_cartridge,
    read_card,
    read_portal,
    write_cartridge,
    write_portal_cartridge,
)
from imprint.contracts import (
    CARTRIDGE_FORMAT,
    PAYLOAD_PORTAL_FULL,
    PAYLOAD_PORTAL_LINEAR_256,
    BaseRef,
    CartridgeHeader,
    ImprintError,
    PortalMeta,
    PortalSlot,
)

BASE = BaseRef(model_id="mlx-community/Qwen3.6-35B-A3B-4bit", revision="a" * 40)


def _toy_portal(*, num_experts: int = 4, router_enabled: bool = False, with_attn: bool = True) -> tuple[PortalMeta, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    slots = [
        PortalSlot(38, "mlp", "gate_proj", "gate", 12, 6),
        PortalSlot(38, "mlp", "up_proj", "up", 12, 6),
        PortalSlot(38, "mlp", "down_proj", "down", 6, 12),
        PortalSlot(39, "mlp", "gate_proj", "gate", 12, 6),
        PortalSlot(39, "mlp", "up_proj", "up", 12, 6),
        PortalSlot(39, "mlp", "down_proj", "down", 6, 12),
    ]
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
    if with_attn:
        slots.append(PortalSlot(38, "linear_attn", "in_proj_qkv", "in_qkv", 12, 24))
        slots.append(PortalSlot(39, "self_attn", "q_proj", "q", 12, 24))
        proj_names = ("gate_proj", "up_proj", "down_proj", "in_proj_qkv", "q_proj")

    L, H, Z, C, R = 2, 16, 8, 4, 2
    meta = PortalMeta(
        first_layer=38,
        num_layers=L,
        num_experts=num_experts,
        latent_dim=Z,
        hidden_dim=H,
        canonical_dim=C,
        rank=R,
        alpha=16.0,
        router_enabled=router_enabled,
        proj_names=proj_names,
        slots=tuple(slots),
    )
    weights: dict[str, np.ndarray] = {
        "z_user": rng.normal(size=(Z,)).astype(np.float32),
        "core.layer_emb": rng.normal(size=(L, H)).astype(np.float32),
        "core.proj_emb": rng.normal(size=(len(proj_names), H)).astype(np.float32),
        "core.film_gamma.weight": rng.normal(size=(H, Z)).astype(np.float32),
        "core.film_gamma.bias": np.zeros((H,), dtype=np.float32),
        "core.film_beta.weight": rng.normal(size=(H, Z)).astype(np.float32),
        "core.film_beta.bias": np.zeros((H,), dtype=np.float32),
        "core.trunk_fc1.weight": rng.normal(size=(H, H)).astype(np.float32),
        "core.trunk_fc1.bias": np.zeros((H,), dtype=np.float32),
        "core.trunk_fc2.weight": rng.normal(size=(H, H)).astype(np.float32),
        "core.trunk_fc2.bias": np.zeros((H,), dtype=np.float32),
        "core.head_a.weight": rng.normal(size=(C * R, H)).astype(np.float32),
        "core.head_a.bias": np.zeros((C * R,), dtype=np.float32),
        "core.head_b.weight": rng.normal(size=(C * R, H)).astype(np.float32),
        "core.head_b.bias": np.zeros((C * R,), dtype=np.float32),
        "alignment.router_bias": (
            rng.normal(size=(L, max(num_experts, 1))).astype(np.float32) * 0.1
            if router_enabled
            else np.zeros((L, max(num_experts, 1)), dtype=np.float32)
        ),
    }
    for s in slots:
        weights[f"alignment.p_in_{s.align_key}"] = rng.normal(size=(s.in_features, C)).astype(np.float32)
        weights[f"alignment.p_out_{s.align_key}"] = rng.normal(size=(C, s.out_features)).astype(np.float32)
    return meta, weights


def test_portal_full_round_trip_and_determinism(tmp_path: Path) -> None:
    meta, weights = _toy_portal(router_enabled=True)
    p1 = tmp_path / "wenna1.soul"
    p2 = tmp_path / "wenna2.soul"
    card = "# Specimen Card\n\nDry lighthouse keeper voice.\n"
    a1 = write_portal_cartridge(p1, base=BASE, portal=meta, weights=weights, card_md=card)
    a2 = write_portal_cartridge(p2, base=BASE, portal=meta, weights=weights, card_md=card)

    assert a1.digest == a2.digest
    assert p1.read_bytes() == p2.read_bytes()
    assert a1.payload_kind == PAYLOAD_PORTAL_FULL
    assert a1.has_card is True
    assert a1.base == BASE
    assert read_card(p1) == card

    meta_out, weights_out = read_portal(p1)
    assert meta_out == meta
    assert set(weights_out) == set(weights)
    for k, v in weights.items():
        np.testing.assert_array_equal(weights_out[k], v)


def test_portal_linear_256_round_trip(tmp_path: Path) -> None:
    z_bytes = np.linspace(-1.0, 1.0, 256, dtype="<f4").tobytes()
    assert len(z_bytes) == 1024
    header = CartridgeHeader(
        payload_kind=PAYLOAD_PORTAL_LINEAR_256,
        base_model=BASE.model_id,
        revision=BASE.revision,
        decoder_sha256="b" * 64,
    )
    path = tmp_path / "tiny.soul"
    art = write_cartridge(path, header, {"z_user.f32": z_bytes, "card.md": b"# Card\n"})
    assert art.payload_kind == PAYLOAD_PORTAL_LINEAR_256
    assert art.decoder_sha256 == "b" * 64
    assert art.has_card is True
    with pytest.raises(ImprintError) as exc_info:
        read_portal(path)
    assert exc_info.value.code == "decoder_unavailable"


def test_privacy_allowlist_and_safetensors_metadata_rejected(tmp_path: Path) -> None:
    meta, weights = _toy_portal()
    good = tmp_path / "good.soul"
    write_portal_cartridge(good, base=BASE, portal=meta, weights=weights)

    # Extra member carrying raw training text must fail validation
    leaked = tmp_path / "leaked.soul"
    with zipfile.ZipFile(good, "r") as src, zipfile.ZipFile(leaked, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info))
        dst.writestr("corrections.json", b'{"prompt": "secret diary"}')
    with pytest.raises(ImprintError) as exc_info:
        inspect_cartridge(leaked)
    assert exc_info.value.code == "invalid_archive"

    # Free-text safetensors __metadata__ must be rejected
    st_with_meta = st_save(weights, metadata={"prompt": "secret raw training line"})
    header = CartridgeHeader(
        payload_kind=PAYLOAD_PORTAL_FULL,
        base_model=BASE.model_id,
        revision=BASE.revision,
        portal=meta,
    )
    with pytest.raises(ImprintError) as exc_info:
        write_cartridge(tmp_path / "st_meta.soul", header, {"adapter.safetensors": st_with_meta})
    assert exc_info.value.code == "invalid_tensor"


def test_corrupt_digest_duplicate_keys_and_nonfinite_rejected(tmp_path: Path) -> None:
    meta, weights = _toy_portal()
    good = tmp_path / "good.soul"
    write_portal_cartridge(good, base=BASE, portal=meta, weights=weights)

    # Tamper one byte of adapter.safetensors -> digest_mismatch
    tampered = tmp_path / "tampered.soul"
    with zipfile.ZipFile(good, "r") as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "adapter.safetensors":
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            dst.writestr(info, data)
    with pytest.raises(ImprintError) as exc_info:
        inspect_cartridge(tampered)
    assert exc_info.value.code == "digest_mismatch"

    # Duplicate JSON key in manifest.json -> invalid_archive
    dup = tmp_path / "dup.soul"
    with zipfile.ZipFile(good, "r") as src, zipfile.ZipFile(dup, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "manifest.json":
                s = data.decode("utf-8")
                s = s.replace('"format":', '"format":"imprint-cartridge/v1","format":', 1)
                data = s.encode("utf-8")
            dst.writestr(info, data)
    with pytest.raises(ImprintError) as exc_info:
        inspect_cartridge(dup)
    assert exc_info.value.code == "invalid_archive"

    # NaN weight -> invalid_tensor
    bad_w = dict(weights)
    bad_z = weights["z_user"].copy()
    bad_z[0] = np.nan
    bad_w["z_user"] = bad_z
    with pytest.raises(ImprintError) as exc_info:
        write_portal_cartridge(tmp_path / "nan.soul", base=BASE, portal=meta, weights=bad_w)
    assert exc_info.value.code == "invalid_tensor"

    # Missing required tensor -> invalid_tensor
    missing_w = dict(weights)
    del missing_w["core.head_b.bias"]
    with pytest.raises(ImprintError) as exc_info:
        write_portal_cartridge(tmp_path / "missing.soul", base=BASE, portal=meta, weights=missing_w)
    assert exc_info.value.code == "invalid_tensor"

    # Non-ZIP file -> invalid_archive
    not_zip = tmp_path / "notzip.soul"
    not_zip.write_bytes(b"definitely not a zip file")
    with pytest.raises(ImprintError) as exc_info:
        inspect_cartridge(not_zip)
    assert exc_info.value.code == "invalid_archive"

    # Malformed safetensors header entry (non-dict) -> invalid_tensor (not AttributeError)
    import struct

    bad_hdr = json.dumps({"z_user": "not-an-object"}).encode("utf-8")
    bad_st = struct.pack("<Q", len(bad_hdr)) + bad_hdr
    header = CartridgeHeader(
        payload_kind=PAYLOAD_PORTAL_FULL,
        base_model=BASE.model_id,
        revision=BASE.revision,
        portal=meta,
    )
    with pytest.raises(ImprintError) as exc_info:
        write_cartridge(tmp_path / "bad_st.soul", header, {"adapter.safetensors": bad_st})
    assert exc_info.value.code == "invalid_tensor"


def test_convert_legacy_bundle_v2_and_pre_schema_and_transfer_rejection(tmp_path: Path) -> None:
    meta, weights = _toy_portal(router_enabled=True, with_attn=True)
    npz_v2 = tmp_path / "v2.npz"
    np.savez(npz_v2, **weights)
    npz_v2.with_suffix(".json").write_text(
        json.dumps(
            {
                "model_id": BASE.model_id,
                "alpha": 16.0,
                "num_experts": 4,
                "use_router_bias": True,
                "proj_names": list(meta.proj_names),
                "slots": [
                    [s.layer_idx - meta.first_layer, s.module_kind, s.proj_name, s.align_key]
                    for s in meta.slots
                ],
            }
        ),
        encoding="utf-8",
    )
    dest_v2 = tmp_path / "converted_v2.soul"
    art = convert_legacy_bundle(npz_v2, dest=dest_v2, base=BASE)
    assert art.portal == meta

    # Pre-schema MLP-only bundle (no sibling .json)
    meta_mlp, weights_mlp = _toy_portal(num_experts=0, router_enabled=False, with_attn=False)
    npz_old = tmp_path / "old.npz"
    np.savez(npz_old, **weights_mlp)
    dest_old = tmp_path / "converted_old.soul"
    art_old = convert_legacy_bundle(npz_old, dest=dest_old, base=BASE, alpha=16.0)
    assert art_old.portal == meta_mlp

    # Transfer-only bundle (no alignment.p_in_*) must fail with invalid_tensor
    transfer_only = {k: v for k, v in weights_mlp.items() if not k.startswith("alignment.")}
    npz_transfer = tmp_path / "transfer.npz"
    np.savez(npz_transfer, **transfer_only)
    with pytest.raises(ImprintError) as exc_info:
        convert_legacy_bundle(npz_transfer, dest=tmp_path / "bad.soul", base=BASE)
    assert exc_info.value.code == "invalid_tensor"

    # Nonzero router_bias without use_router_bias metadata must fail unless explicit
    npz_ambig = tmp_path / "ambig.npz"
    np.savez(npz_ambig, **weights)
    npz_ambig.with_suffix(".json").write_text(
        json.dumps(
            {
                "proj_names": list(meta.proj_names),
                "slots": [
                    [s.layer_idx - meta.first_layer, s.module_kind, s.proj_name, s.align_key]
                    for s in meta.slots
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ImprintError) as exc_info:
        convert_legacy_bundle(npz_ambig, dest=tmp_path / "ambig.soul", base=BASE)
    assert exc_info.value.code == "invalid_archive"


def test_schema_file_matches_emitted_manifest(tmp_path: Path) -> None:
    meta, weights = _toy_portal()
    soul_path = tmp_path / "schema_check.soul"
    write_portal_cartridge(soul_path, base=BASE, portal=meta, weights=weights)
    with zipfile.ZipFile(soul_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert manifest["format"] == CARTRIDGE_FORMAT
    assert manifest["payload_kind"] == PAYLOAD_PORTAL_FULL
    assert set(manifest["files"]) == {"adapter.safetensors"}
    schema_path = Path(__file__).resolve().parents[1] / "src" / "imprint" / "cartridge-v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["properties"]["format"]["const"] == CARTRIDGE_FORMAT
    # Verify sha256 matches actual member bytes
    with zipfile.ZipFile(soul_path, "r") as zf:
        raw_st = zf.read("adapter.safetensors")
    assert manifest["files"]["adapter.safetensors"]["sha256"] == hashlib.sha256(raw_st).hexdigest()
