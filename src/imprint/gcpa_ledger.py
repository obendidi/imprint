"""Multimodal fact retrieval with SigLIP2, GCPA alignment, and BM25."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

from imprint.platonic_paths import find_first_file, resolve_platonic_dir
from imprint.storage import ImprintStore


def _hf_hub_cache_dir() -> Path:
    if raw := os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip():
        return Path(raw).expanduser()
    if raw := os.environ.get("HF_HOME", "").strip():
        return Path(raw).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _find_siglip2_snapshot() -> Path:
    hub_dir = _hf_hub_cache_dir() / "models--onnx-community--siglip2-so400m-patch16-256-ONNX" / "snapshots"
    snaps = sorted(
        (
            p
            for p in hub_dir.glob("*")
            if p.is_dir()
            and (p / "onnx" / "text_model_int8.onnx").is_file()
            and (p / "tokenizer.json").is_file()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not snaps:
        raise FileNotFoundError(f"SigLIP2 ONNX snapshot not found in {hub_dir}")
    return snaps[0]


class SigLIP2Encoder:
    """Offline SigLIP2-SO400M int8 ONNX encoder (1152-d L2-normalized text & lazy image embeddings)."""

    def __init__(self, snapshot_dir: Path | None = None) -> None:
        self.snapshot_dir = snapshot_dir or _find_siglip2_snapshot()
        self._ort_opts = ort.SessionOptions()
        self._ort_opts.intra_op_num_threads = 4
        self._ort_opts.inter_op_num_threads = 1
        self.text_sess = ort.InferenceSession(
            str(self.snapshot_dir / "onnx" / "text_model_int8.onnx"),
            sess_options=self._ort_opts,
            providers=["CPUExecutionProvider"],
        )
        self._vision_sess: ort.InferenceSession | None = None
        self._vision_input: str | None = None
        self.tokenizer = Tokenizer.from_file(str(self.snapshot_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(length=64, pad_id=0)
        self._text_input = self.text_sess.get_inputs()[0].name

    def _get_vision_session(self) -> tuple[ort.InferenceSession, str]:
        if self._vision_sess is None:
            vision_path = self.snapshot_dir / "onnx" / "vision_model_int8.onnx"
            if not vision_path.is_file():
                raise FileNotFoundError(
                    f"SigLIP2 vision ONNX model not found at {vision_path}. "
                    "Download onnx/vision_model_int8.onnx for image encoding."
                )
            self._vision_sess = ort.InferenceSession(
                str(vision_path),
                sess_options=self._ort_opts,
                providers=["CPUExecutionProvider"],
            )
            self._vision_input = self._vision_sess.get_inputs()[0].name
        assert self._vision_input is not None
        return self._vision_sess, self._vision_input

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1152), dtype=np.float32)
        encs = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        outs = self.text_sess.run(None, {self._text_input: ids})
        # pooler_output is 2D [B, 1152]
        vecs = next(o for o in outs if o.ndim == 2).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-8
        return vecs / norms

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, 1152), dtype=np.float32)
        batch = []
        for p in image_paths:
            img = Image.open(p).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            arr = (np.asarray(img, dtype=np.float32) / 255.0) * 2.0 - 1.0
            batch.append(np.transpose(arr, (2, 0, 1)))  # HWC -> CHW
        pixels = np.stack(batch, axis=0)
        vision_sess, vision_input = self._get_vision_session()
        outs = vision_sess.run(None, {vision_input: pixels})
        vecs = next(o for o in outs if o.ndim == 2).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-8
        return vecs / norms


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _public_anchor_bank(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if "IMPRINT_GCPA_ANCHORS" in os.environ:
        raw = os.environ["IMPRINT_GCPA_ANCHORS"].strip()
        if not raw:
            return a, b
        path = Path(raw).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"IMPRINT_GCPA_ANCHORS file not found: {path}")
        strict_dims = True
    else:
        base = resolve_platonic_dir()
        if base is None:
            return a, b
        path = find_first_file(
            [base / "public_anchors" / "gcpa_anchors_700.npz", base / "gcpa_anchors_700.npz"]
        )
        if path is None:
            return a, b
        strict_dims = False
    with np.load(path, allow_pickle=False) as bank:
        bank_a, bank_b = bank["encoder_a"], bank["encoder_b"]
    if bank_a.ndim != 2 or bank_b.ndim != 2 or len(bank_a) != len(bank_b):
        raise ValueError(f"Expected paired anchor matrices in {path}")
    if (bank_a.shape[1], bank_b.shape[1]) != (a.shape[1], b.shape[1]):
        if strict_dims:
            raise ValueError(f"Public anchor bank encoder dimensions do not match in {path}")
        return a, b
    return np.concatenate((a, bank_a), dtype=a.dtype), np.concatenate((b, bank_b), dtype=b.dtype)


def _anchor_pca(anchors: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute PCA in sample space where the paired corpus is smaller than the encoders."""
    eigenvalues, left = np.linalg.eigh(anchors @ anchors.T)
    max_eig = float(eigenvalues[-1]) if len(eigenvalues) else 0.0
    if max_eig <= 1e-10:
        raise ValueError("Public anchors must span a nonzero centered subspace in both encoders")
    rank = np.count_nonzero(eigenvalues > max(max_eig * 1e-7, 1e-10))
    if rank == 0:
        raise ValueError("Public anchors must span a nonzero centered subspace in both encoders")
    rank = min(rank, limit)
    return eigenvalues[::-1][:rank], left[:, ::-1][:, :rank]


def _scale_llama(vectors: np.ndarray) -> np.ndarray:
    """Dampen variation in activation magnitude before centering the Llama view."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12) ** 0.75


def _fit_corrector(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the shared residual MLP with the angular trust penalty from GCPA."""
    a, b = _unit_rows(a), _unit_rows(b)
    consensus = _unit_rows(a + b)
    inputs = np.concatenate((a, b))
    targets = np.concatenate((consensus, consensus))
    dim = a.shape[1]
    width = min(64, dim)
    rng = np.random.default_rng(0)
    hidden_weights = rng.standard_normal((dim, width), dtype=np.float32) / np.sqrt(np.float32(dim))
    output_weights = np.zeros((width, dim), dtype=np.float32)
    drift_tolerance = 0.02
    for _ in range(40):
        hidden = np.tanh(inputs @ hidden_weights)
        residual = inputs + hidden @ output_weights
        norms = np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1e-12)
        directions = residual / norms
        drift = 1.0 - (directions * inputs).sum(axis=1, keepdims=True)
        direction_grad = -targets - (drift > drift_tolerance) * inputs
        # The derivative of normalization removes the radial component.
        radial = (direction_grad * directions).sum(axis=1, keepdims=True)
        grad = (direction_grad - radial * directions) / (norms * len(inputs))
        hidden_grad = (grad @ output_weights.T) * (1.0 - hidden**2)
        output_weights -= hidden.T @ grad
        hidden_weights -= inputs.T @ hidden_grad
    return hidden_weights, output_weights


class UniversalLedgerIndex:
    """Align indexed SigLIP2 facts and Llama queries in a shared retrieval space."""

    def __init__(self, hub_dim: int = 256) -> None:
        self.hub_dim = hub_dim
        self._projections: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        self._corrector: tuple[np.ndarray, np.ndarray]
        self._id_map: dict[int, str] = {}
        self._image_ids: set[int] = set()
        self._db_path: Path | None = None
        self._alignment_id: str = ""

    def _compute_alignment_id(self) -> str:
        h = hashlib.sha256()
        for mean, basis in self._projections:
            for arr in (mean, basis):
                a = np.ascontiguousarray(arr, dtype="<f4")
                h.update(str(a.shape).encode())
                h.update(a.tobytes())
        for arr in self._corrector:
            a = np.ascontiguousarray(arr, dtype="<f4")
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()[:16]

    def fit_public_anchors(
        self, encoder_a_vecs: np.ndarray, encoder_b_vecs: np.ndarray
    ) -> None:
        """Fit ridge-regularized alignment and a shared residual on paired public anchors."""
        a = np.asarray(encoder_a_vecs, dtype=np.float32)
        b = np.asarray(encoder_b_vecs, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or len(a) != len(b):
            raise ValueError("Expected two matrices with matching public anchor rows")
        a, b = _public_anchor_bank(a, b)
        if min(self.hub_dim, len(a) - 1, a.shape[1], b.shape[1]) < 1:
            raise ValueError("Alignment requires at least two anchors and a positive hub dimension")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Public anchor vectors must be finite")

        b = _scale_llama(b)
        mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
        a, b = a - mean_a, b - mean_b
        eigen_a, left_a = _anchor_pca(a, 256)
        eigen_b, left_b = _anchor_pca(b, 256)
        singular_a, singular_b = np.sqrt(eigen_a), np.sqrt(eigen_b)
        # Whiten the Llama view with a variance floor and preserve the SigLIP2 geometry.
        weight_b = (1.0 + eigen_b / (0.01 * eigen_b[0])) ** -0.5
        scores_a = left_a * singular_a
        scores_b = left_b * (singular_b * weight_b)
        cov = singular_a[:, None] * (left_a.T @ left_b) * (singular_b * weight_b)
        rot_a, _, rot_b_t = np.linalg.svd(cov, full_matrices=False)
        # Limit the shared space to components with the strongest paired covariance.
        dim = min(self.hub_dim, 128, len(a) - 1, len(rot_b_t))
        rot_a, rot_b = rot_a[:, :dim], rot_b_t[:dim].T
        self._corrector = _fit_corrector(scores_a @ rot_a, scores_b @ rot_b)
        basis_a = ((a.T @ left_a) / singular_a) @ rot_a
        basis_b = (((b.T @ left_b) / singular_b) * weight_b) @ rot_b
        self._projections = ((mean_a, basis_a), (mean_b, basis_b))
        self._alignment_id = self._compute_alignment_id()
        self._id_map.clear()
        self._image_ids.clear()

    def _project(self, vectors: np.ndarray, encoder: int) -> np.ndarray:
        if not self._projections:
            raise RuntimeError("Fit the public-anchor alignment before projecting embeddings")
        mean, basis = self._projections[encoder]
        if vectors.shape[-1] != len(mean):
            raise ValueError(f"Expected embeddings with {len(mean)} dimensions")
        if encoder == 1:
            vectors = _scale_llama(vectors)
        directions = _unit_rows((vectors - mean) @ basis)
        hidden, output = self._corrector
        return _unit_rows(directions + np.tanh(directions @ hidden) @ output)

    def index_facts(
        self,
        store: ImprintStore,
        facts: list[dict[str, Any]],
        doc_vecs_a: dict[str, np.ndarray],
    ) -> dict[str, int]:
        """Store facts and their projected Encoder A vectors in SQLite (appends safely)."""
        if not facts:
            return {}
        vectors = np.stack([doc_vecs_a[f["id"]] for f in facts])
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Expected one finite embedding vector per fact")
        hub = self._project(vectors, encoder=0).astype("<f4")
        ext_to_db: dict[str, int] = {}
        resolved_db = store.db_path.resolve()
        if self._db_path != resolved_db:
            self._id_map.clear()
            self._image_ids.clear()
            self._db_path = resolved_db
        for f, vector in zip(facts, hub, strict=True):
            modality = "image" if f.get("modality") == "image" else "text"
            # Visual facts intentionally omit caption text from SQLite to prevent BM25 cheating
            if modality == "image":
                title = f"Visual note {f['id']}"
                content = ""
            else:
                title = f["title"]
                content = f["content"]
            row = store.add_fact(
                category=f["category"],
                title=title,
                content=content,
                embedding=vector.tobytes(),
                external_id=str(f["id"]),
                modality=modality,
                alignment_id=self._alignment_id,
            )
            ext_to_db[f["id"]] = row.id
            self._id_map[row.id] = str(f["id"])
            if modality == "image":
                self._image_ids.add(row.id)
        return ext_to_db

    def delete_fact(self, store: ImprintStore, sqlite_row_id: int) -> bool:
        ok = store.delete_fact(sqlite_row_id)
        if ok and store.db_path.resolve() == self._db_path:
            self._id_map.pop(sqlite_row_id, None)
            self._image_ids.discard(sqlite_row_id)
        return ok

    def search(
        self,
        store: ImprintStore,
        query: str,
        query_vec_b: np.ndarray,
        top_k: int = 3,
    ) -> list[str]:
        """Rank live SQLite facts by calibrated dense similarity and BM25 confidence."""
        if top_k <= 0:
            return []
        if query_vec_b.ndim != 1 or not np.isfinite(query_vec_b).all():
            raise ValueError("Expected one finite query embedding vector")
        direction = self._project(query_vec_b, encoder=1)
        records = store.list_fact_embedding_records_with_alignment()
        if not records:
            return []
        expected_dim = len(direction)
        fact_ids: list[int] = []
        ext_ids: list[str] = []
        image_flags: list[bool] = []
        vecs: list[np.ndarray] = []
        for fact_id, external_id, modality, blob, row_alignment_id in records:
            if row_alignment_id and self._alignment_id and row_alignment_id != self._alignment_id:
                continue
            vec = np.frombuffer(blob, dtype="<f4")
            if len(vec) != expected_dim:
                continue
            fact_ids.append(fact_id)
            ext_ids.append(self._id_map.get(fact_id, external_id))
            image_flags.append(modality == "image" or fact_id in self._image_ids)
            vecs.append(vec)
        if not vecs:
            return []
        live_set = set(fact_ids)
        matrix = np.stack(vecs)
        is_image = np.array(image_flags, dtype=bool)
        scores = matrix @ direction
        text = matrix[~is_image]
        if len(text) > 1:
            scores[~is_image] = _unit_rows(text - text.mean(axis=0)) @ direction
        if is_image.any():
            # Text-only anchors make later alignment components less reliable for images.
            k_vis = min(32, matrix.shape[1])
            images = _unit_rows(matrix[is_image, :k_vis])
            image_query = _unit_rows(direction[:k_vis])
            if len(images) > 1:
                images = 0.5 * (images + _unit_rows(images - images.mean(axis=0)))
            scores[is_image] = 0.7 * (images @ image_query)

        lexical = {fact.id: score for score, fact in store.score_facts(query) if fact.id in live_set}
        if lexical:
            best, second = (list(lexical.values())[:2] + [0.0])[:2]
            margin = (best - second) / best
            # Small BM25 scores and closely tied hits contribute less to the ranking.
            confidence = (1.0 + margin) * min(1.0, best / 5.0)
            scores /= max(float(scores.std()), 1e-6)
            scores += 2.5 * confidence * np.array([lexical.get(i, 0.0) / best for i in fact_ids])
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [ext_ids[i] for i in order]
