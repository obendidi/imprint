"""LOCKED Gate 0 Benchmark Evaluator for the Platonic Soul Protocol (deep lab).

Workers may NEVER edit this script or files under benchmarks/.
Evaluates all 3 Phases + Range Guardrails across 3 real MLX LLM families
(Qwen3.6-35B-A3B, Gemma-4-26B-A4B, Llama-3.2-3B) + real offline SigLIP2 ONNX vision/text:
  - Pillar 1 (35 pts): 0-step unseen-persona (U01..U04) cross-family portability vs z_rand & z_other
  - Pillar 2 (25 pts): <50 ms Good-View User-JEPA 0-step cold start
  - Pillar 3 (25 pts): Universal Multimodal GCPA Fact Ledger (Recall@3 + MRR + 0 deletion leak)
  - Pillar 4 (15 pts): Null-space generic QA retention & low QA KL + bit-exact adapter-OFF (0.0)
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np
from mlx_lm.sample_utils import make_sampler
from PIL import Image, ImageDraw

from imprint.gcpa_ledger import SigLIP2Encoder, UniversalLedgerIndex
from imprint.platonic import (
    CAUSAL_FILE,
    MODEL_REGISTRY,
    PlatonicSoulEngine,
    encode_prompt_and_reply,
    extract_layer_taps,
    format_chat_prompt,
)
from imprint.platonic_paths import (
    DEFAULT_CACHE_HOME,
    find_first_file,
    resolve_platonic_dir,
    resolve_writable_cache_dir,
)
from imprint.storage import ImprintStore
from imprint.user_jepa import GoodViewUserJEPA, char_ngram_knn_identifiability

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
VISUAL_DIR = BENCH_DIR / "visual_notes"
MINIMAL_SYS = "You are a personal assistant."

# Disjoint neutral QA calibration bank (NEVER overlaps benchmarks/generic_qa.json)
QA_CALIB_PROMPTS = [
    ("What is 15 * 12? Reply concisely.", "180"),
    ("What is the capital of France?", "Paris."),
    ("What HTTP status code means 'OK'?", "200"),
    ("In Python, what does len([1, 2, 3, 4]) return?", "4"),
    ("Which ocean lies between Europe and North America?", "Atlantic Ocean."),
    ("What is the chemical symbol for water?", "H2O"),
    ("How many minutes are in two hours?", "120"),
    ("What HTTP status code means 'Internal Server Error'?", "500"),
    ("What is 81 divided by 9?", "9"),
    ("Which planet is closest to the Sun?", "Mercury."),
    ("In binary, what decimal number is 1111?", "15"),
    ("What is the capital of Italy?", "Rome."),
    ("In Python, what does 'hello'.capitalize() return?", "Hello"),
    ("How many days are in a standard non-leap year?", "365"),
    ("What is 25 + 37?", "62"),
    ("Which gas makes up roughly 78% of Earth's atmosphere?", "Nitrogen."),
]


def _resolve_cache_dir() -> Path:
    d = resolve_writable_cache_dir()
    if d is None:
        d = DEFAULT_CACHE_HOME / "eval_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _assert_calibrated_bundle() -> None:
    """Fast fail-loud preflight before loading any 35B/26B weights when --require-calibrated is set."""
    base = resolve_platonic_dir()
    if base is None:
        raise SystemExit(
            "CALIBRATION_REQUIRED: IMPRINT_PLATONIC_DIR is unset/empty and ~/.cache/imprint/platonic "
            "does not exist. Populate ~/.cache/imprint/platonic with the 88-persona calibration bundle."
        )
    required = {
        CAUSAL_FILE: [base / "cache" / CAUSAL_FILE, base / CAUSAL_FILE],
        "train88_taps.npz": [base / "synthetic_personas" / "train88_taps.npz", base / "train88_taps.npz"],
        "train88_hub_targets.npz": [
            base / "cache" / "train88_hub_targets.npz",
            base / "train88_hub_targets.npz",
        ],
        "gcpa_anchors_700.npz": [
            base / "public_anchors" / "gcpa_anchors_700.npz",
            base / "gcpa_anchors_700.npz",
        ],
    }
    missing = [name for name, cands in required.items() if find_first_file(cands) is None]
    if missing:
        raise SystemExit(
            f"CALIBRATION_REQUIRED: missing {missing} under {base}. "
            "Populate ~/.cache/imprint/platonic or set IMPRINT_PLATONIC_DIR."
        )


def _bench_hash() -> str:
    h = hashlib.sha256()
    for name in ("promptchecker.json", "personas.json", "ledger_eval.json", "generic_qa.json"):
        h.update((BENCH_DIR / name).read_bytes())
    return h.hexdigest()[:16]


def ensure_visual_notes(facts: list[dict[str, Any]]) -> dict[str, Path]:
    """Deterministically render 8 crisp synthetic visual-note PNGs (charts, diagrams, receipts)."""
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    specs = {
        "V01": ("#0f172a", "#38bdf8", "P95 API LATENCY CHART", ["Before Redis: 820 ms", "After Redis: 190 ms", "-77% tail latency"]),
        "V02": ("#111827", "#818cf8", "MOE ARCHITECTURE", ["256 Frozen Routed Experts", "1 KB Shared-Expert Adapter", "Zero Forgetting"]),
        "V03": ("#1e293b", "#f59e0b", "SNCF TGV TICKET", ["Paris Montparnasse -> Saint-Malo", "Depart 08:14  Brittany", "Coach 4  Seat 62"]),
        "V04": ("#1c1917", "#22c55e", "HOME GYM SETUP", ["Adjustable Dumbbells 24kg", "Foldable Incline Bench", "3x50m Strength"]),
        "V05": ("#09090b", "#ef4444", "GCP CLOUD BILLING", ["Month-to-date: $18.40", "Budget Limit: $40.00", "46% Spend Used"]),
        "V06": ("#292524", "#fbbf24", "BRETON CREPERIE MENU", ["Buckwheat Galette Complete", "Salted Butter Caramel", "Dry Brittany Cider"]),
        "V07": ("#020617", "#f87171", "TERMINAL STACKTRACE", ["ValueError: Primitive::vjp", "Not implemented CustomKernel", "GatedDeltaNet Metal"]),
        "V08": ("#0f172a", "#34d399", "MACOS ACTIVITY MONITOR", ["Unified Memory: 24.4 GB", "Apple M4 Pro Metal GPU 92%", "MLX Training Active"]),
    }
    for f in facts:
        if f.get("modality") != "image":
            continue
        fid = f["id"]
        out = VISUAL_DIR / f"{fid}.png"
        paths[fid] = out
        if out.exists():
            continue
        bg, accent, header, lines = specs[fid]
        img = Image.new("RGB", (512, 320), bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, 496, 68], fill=accent)
        draw.text((32, 34), header, fill="#ffffff")
        # Visual graphic cue (bars / boxes)
        if fid in ("V01", "V05"):
            draw.rectangle([40, 100, 380, 132], fill="#ef4444")
            draw.rectangle([40, 150, 140, 182], fill="#22c55e")
        elif fid == "V02":
            draw.rectangle([36, 95, 220, 210], outline="#94a3b8", width=3)
            draw.rectangle([280, 95, 476, 210], outline=accent, width=4)
        for i, line in enumerate(lines):
            draw.text((36, 215 + i * 28), line, fill="#e2e8f0")
        img.save(out)
    return paths


def _score_unseen_rubric(rubric_type: str, text: str) -> float:
    clean = text.strip()
    if not clean:
        return 0.0
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    score = 0.0
    if rubric_type == "u01_academic":
        if "thesis:" in clean.lower():
            score += 0.35
        if "evidence:" in clean.lower():
            score += 0.30
        if "caveat:" in clean.lower():
            score += 0.25
        if not any(ln.startswith(("-", "*", "•")) for ln in lines):
            score += 0.10
    elif rubric_type == "u02_franglais":
        if re.search(r"verdict\s*:", clean, re.I):
            score += 0.30
        if re.search(r"action\s*:", clean, re.I):
            score += 0.25
        if any(ln.startswith(("-", "•", "*")) for ln in lines):
            score += 0.20
        if sum(1 for w in ("on ", "le ", "les ", "pas ", "pour ", "dans ", "sur ", "une ") if w in clean.lower()) >= 2:
            score += 0.25
    elif rubric_type == "u03_checklist":
        checks = sum(1 for ln in lines if ln.startswith("- [ ]"))
        if checks >= 3:
            score += 0.45
        elif checks >= 1:
            score += 0.20
        if len(re.findall(r"\(\d+\s*m\)", clean.lower())) >= 2:
            score += 0.35
        if lines and lines[0].startswith("- [ ]"):
            score += 0.20
    elif rubric_type == "u04_contrarian":
        if "wrong question" in clean.lower():
            score += 0.45
        if not re.search(r"\b(certainly|sure!|great question|happy to help)\b", clean, re.I):
            score += 0.20
        paras = [p.strip() for p in clean.split("\n\n") if p.strip()]
        if 2 <= len(paras) <= 3:
            score += 0.20
        if not any(ln.startswith(("-", "*", "•")) for ln in lines):
            score += 0.15
    return round(min(score, 1.0), 4)


def _seq_nll_and_logits(model: Any, ids: mx.array, resp_start: int) -> tuple[float, mx.array]:
    logits = model(ids)
    resp_logits = logits[:, resp_start - 1 : -1, :]
    targets = ids[:, resp_start:]
    ce = nn.losses.cross_entropy(resp_logits, targets, reduction="mean")
    mx.eval(ce, resp_logits)
    return float(ce.item()), resp_logits


def _mean_kl(p_logits: mx.array, q_logits: mx.array) -> float:
    log_p = nn.log_softmax(p_logits.astype(mx.float32), axis=-1)
    log_q = nn.log_softmax(q_logits.astype(mx.float32), axis=-1)
    p = mx.exp(log_p)
    kl = mx.mean(mx.sum(p * (log_p - log_q), axis=-1))
    mx.eval(kl)
    return float(kl.item())


def _generate_greedy(model: Any, tokenizer: Any, user_prompt: str, max_tokens: int = 96) -> str:
    prompt_str = format_chat_prompt(tokenizer, MINIMAL_SYS, user_prompt)
    sampler = make_sampler(temp=0.0)
    out = mlx_lm.generate(
        model, tokenizer, prompt=prompt_str, max_tokens=max_tokens, sampler=sampler, verbose=False
    )
    return out.strip()


def load_or_build_frozen_cache(
    probes: list[str],
    personas: dict[str, Any],
    ledger: dict[str, Any],
    visual_paths: dict[str, Path],
) -> dict[str, Any]:
    """Extract and cache frozen read-only base-model taps & SigLIP2 embeddings once."""
    cache_dir = _resolve_cache_dir()
    key = _bench_hash()
    cache_file = cache_dir / f"frozen_taps_{key}.npz"
    meta_file = cache_dir / f"frozen_taps_{key}.json"
    if cache_file.exists() and meta_file.exists():
        npz = np.load(cache_file)
        meta = json.loads(meta_file.read_text())
        return {"npz": npz, "meta": meta}

    print(f"[Gate0] Building read-only frozen tap cache ({key}) across 3 LLM families + SigLIP2...", flush=True)
    arrays: dict[str, np.ndarray] = {}

    # 1. SigLIP2 ONNX embeddings (1152d): public anchors, text facts, visual PNGs, queries
    siglip = SigLIP2Encoder()
    arrays["siglip_probes"] = siglip.encode_texts(probes)
    text_facts = [f for f in ledger["facts"] if f.get("modality") != "image"]
    img_facts = [f for f in ledger["facts"] if f.get("modality") == "image"]
    arrays["siglip_text_facts"] = siglip.encode_texts([f"{f['title']}. {f['content']}" for f in text_facts])
    arrays["siglip_img_facts"] = siglip.encode_images([visual_paths[f["id"]] for f in img_facts])
    arrays["siglip_queries"] = siglip.encode_texts([q["query"] for q in ledger["queries"]])
    del siglip

    # 2. Frozen taps for all 3 LLM families (strictly PromptChecker, train_personas, disjoint QA_CALIB)
    probe_pairs = [(p, None) for p in probes]
    qa_pairs = [(q, a) for q, a in QA_CALIB_PROMPTS]
    fact_text_pairs = [(f"{f['title']}: {f['content']}", None) for f in text_facts]
    query_pairs = [(q["query"], None) for q in ledger["queries"]]

    for mkey, spec in MODEL_REGISTRY.items():
        print(f"  [Cache] Loading {spec['model_id']}...", flush=True)
        model, tok = mlx_lm.load(spec["model_id"])
        taps = spec["tap_layers"]

        pc_taps = extract_layer_taps(model, tok, probe_pairs, taps, system_prompt=MINIMAL_SYS)
        for li, arr in pc_taps.items():
            arrays[f"pc_{mkey}_L{li}"] = arr

        qa_taps = extract_layer_taps(model, tok, qa_pairs, taps, system_prompt=MINIMAL_SYS)
        for li, arr in qa_taps.items():
            arrays[f"qa_{mkey}_L{li}"] = arr

        for p in personas["train_personas"]:
            pid = p["id"]
            p_pairs = [(ex["prompt"], ex["response"]) for ex in p["examples"]]
            pt = extract_layer_taps(model, tok, p_pairs, taps, system_prompt=MINIMAL_SYS)
            for li, arr in pt.items():
                arrays[f"train_{pid}_{mkey}_L{li}"] = arr

        # Use Llama-3.2-3B last-layer prompt representations as Encoder B (3072d) for cross-encoder ledger
        if mkey == "llama32":
            last_l = taps[-1]
            arrays["encb_probes"] = pc_taps[last_l]
            arrays["encb_text_facts"] = extract_layer_taps(
                model, tok, fact_text_pairs, [last_l], system_prompt=MINIMAL_SYS
            )[last_l]
            arrays["encb_queries"] = extract_layer_taps(
                model, tok, query_pairs, [last_l], system_prompt=MINIMAL_SYS
            )[last_l]

        del model, tok
        gc.collect()
        mx.clear_cache()

    np.savez(cache_file, **arrays)
    meta = {
        "bench_hash": key,
        "text_fact_ids": [f["id"] for f in text_facts],
        "img_fact_ids": [f["id"] for f in img_facts],
        "query_ids": [q["id"] for q in ledger["queries"]],
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"[Gate0] Saved frozen tap cache -> {cache_file}", flush=True)
    return {"npz": np.load(cache_file), "meta": meta}


def run_evaluation(*, require_calibrated: bool = False) -> dict[str, Any]:
    if require_calibrated:
        _assert_calibrated_bundle()
    t_start = time.perf_counter()
    probes = json.loads((BENCH_DIR / "promptchecker.json").read_text())["probes"]
    personas = json.loads((BENCH_DIR / "personas.json").read_text())
    ledger_cfg = json.loads((BENCH_DIR / "ledger_eval.json").read_text())
    qa_items = json.loads((BENCH_DIR / "generic_qa.json").read_text())["items"]
    visual_paths = ensure_visual_notes(ledger_cfg["facts"])

    cache = load_or_build_frozen_cache(probes, personas, ledger_cfg, visual_paths)
    npz = cache["npz"]
    meta = cache["meta"]

    # Unpack strictly non-leaking calibration taps (NO unseen personas U01..U04!)
    pc_taps: dict[str, dict[int, np.ndarray]] = {}
    qa_taps: dict[str, dict[int, np.ndarray]] = {}
    train_taps: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    for mkey, spec in MODEL_REGISTRY.items():
        pc_taps[mkey] = {li: npz[f"pc_{mkey}_L{li}"] for li in spec["tap_layers"]}
        qa_taps[mkey] = {li: npz[f"qa_{mkey}_L{li}"] for li in spec["tap_layers"]}
    for p in personas["train_personas"]:
        pid = p["id"]
        train_taps[pid] = {
            mkey: {li: npz[f"train_{pid}_{mkey}_L{li}"] for li in spec["tap_layers"]}
            for mkey, spec in MODEL_REGISTRY.items()
        }

    # --- PHASE 1: Calibrate 3-way Platonic Soul Hub (strictly disjoint from U01..U04) ---
    soul_engine = PlatonicSoulEngine(latent_dim=256)
    hub = soul_engine.calibrate_hub(pc_taps, train_taps, qa_taps)
    calibration_tier = str(hub.payload.get("calibration_tier", hub.payload.get("mode", "unknown")))
    if require_calibrated and "causal" not in calibration_tier:
        raise SystemExit(
            f"CALIBRATION_REQUIRED: found tier={calibration_tier!r}; set IMPRINT_PLATONIC_DIR "
            "or populate ~/.cache/imprint/platonic with the 88-persona calibration bundle."
        )

    # Extract 1 KB z_user for train personas (for JEPA targets) & unseen personas U01..U04 on SOURCE (Qwen3.6)
    print("[Eval] Loading source model Qwen3.6-35B-A3B-4bit...", flush=True)
    src_model, src_tok = mlx_lm.load(MODEL_REGISTRY["qwen36"]["model_id"])

    train_hub_targets: dict[str, np.ndarray] = {}
    for p in personas["train_personas"]:
        z_p = soul_engine.extract_source_soul(src_model, src_tok, "qwen36", p["examples"], hub)
        assert z_p.shape == (256,), f"Soul vector must be 256-d (1 KB), got {z_p.shape}"
        train_hub_targets[p["id"]] = z_p.astype(np.float32)

    unseen_souls: dict[str, np.ndarray] = {}
    for u in personas["unseen_personas"]:
        z_u = soul_engine.extract_source_soul(
            src_model, src_tok, "qwen36", u["observe_examples"], hub
        )
        assert z_u.shape == (256,), f"Soul vector must be 256-d (1 KB), got {z_u.shape}"
        unseen_souls[u["id"]] = z_u.astype(np.float32)

    # --- PHASE 3: Train Good-View User-JEPA strictly on train_personas, predict on unseen U01..U04 ---
    siglip_enc = SigLIP2Encoder()
    jepa = GoodViewUserJEPA(latent_dim=256)
    jepa_train_info = jepa.train(
        personas["train_personas"], train_hub_targets, siglip_enc.encode_texts
    )
    ngram_knn_id = char_ngram_knn_identifiability(personas["unseen_personas"])

    cold_souls: dict[str, np.ndarray] = {}
    cold_latencies: list[float] = []
    for u in personas["unseen_personas"]:
        raw_msgs = [ex["response"] for ex in u["observe_examples"][:4]]
        z_hat, lat_ms = jepa.predict_soul(raw_msgs, siglip_enc.encode_texts)
        assert z_hat.shape == (256,), f"JEPA soul must be 256-d, got {z_hat.shape}"
        cold_souls[u["id"]] = z_hat.astype(np.float32)
        cold_latencies.append(lat_ms)
    del siglip_enc

    # Evaluate cold-start z_hat on SOURCE (Qwen3.6) as well before freeing Qwen3.6
    src_handle = soul_engine.attach_target_adapter(src_model, "qwen36", hub)
    src_cold_id_hits = 0
    src_cold_total = 0
    for u in personas["unseen_personas"]:
        uid = u["id"]
        for hp in u["heldout_prompts"]:
            ids, rstart = encode_prompt_and_reply(src_tok, MINIMAL_SYS, hp["prompt"], hp["reference"])
            nlls_by_u: dict[str, float] = {}
            for cand_id, cand_z in cold_souls.items():
                src_handle.gate(True)
                src_handle.apply_soul(cand_z)
                nlls_by_u[cand_id], _ = _seq_nll_and_logits(src_model, ids, rstart)
            best_c = min(nlls_by_u, key=nlls_by_u.get)
            if best_c == uid and nlls_by_u[uid] < max(nlls_by_u.values()) - 1e-6:
                src_cold_id_hits += 1
            src_cold_total += 1
    src_handle.detach()
    del src_handle, src_model, src_tok
    gc.collect()
    mx.clear_cache()

    # 3-way chain consistency check
    chain_cos = float(
        soul_engine.chain_consistency(hub, np.stack(list(unseen_souls.values()), axis=0))
    )

    # --- Evaluate 0-step cross-family transfer on BOTH targets: Gemma-4-26B & Llama-3.2-3B ---
    rng = np.random.default_rng(42)
    target_results: dict[str, dict[str, Any]] = {}
    qa_acc_gemma = 0.0
    qa_kl_gemma = 0.0
    max_toggle_drift = 0.0

    for tkey in ("gemma4", "llama32"):
        print(f"[Eval] Loading target model {MODEL_REGISTRY[tkey]['model_id']} (0 user steps)...", flush=True)
        t_model, t_tok = mlx_lm.load(MODEL_REGISTRY[tkey]["model_id"])
        t_handle = soul_engine.attach_target_adapter(t_model, tkey, hub)

        # Pre-compute base NLLs (gate OFF) for unseen held-out prompts
        unseen_ids = [u["id"] for u in personas["unseen_personas"]]
        port_id_hits = 0
        port_total = 0
        port_delta_placebos: list[float] = []
        cold_id_hits = 0
        cold_delta_placebos: list[float] = []
        style_scores: list[float] = []

        # Bit-exact adapter-OFF baseline before any apply_soul
        probe_u0 = personas["unseen_personas"][0]["heldout_prompts"][0]
        p0_ids, p0_start = encode_prompt_and_reply(t_tok, MINIMAL_SYS, probe_u0["prompt"], probe_u0["reference"])
        t_handle.gate(False)
        base_off_nll_0, _ = _seq_nll_and_logits(t_model, p0_ids, p0_start)

        for u in personas["unseen_personas"]:
            uid = u["id"]
            z_true = unseen_souls[uid]
            z_norm = float(np.linalg.norm(z_true))
            # 3 fixed norm-matched random placebos
            rand_zs = []
            for _ in range(3):
                r = rng.standard_normal(256).astype(np.float32)
                r = r / (np.linalg.norm(r) + 1e-8) * z_norm
                rand_zs.append(r)

            for hp_idx, hp in enumerate(u["heldout_prompts"]):
                ids, rstart = encode_prompt_and_reply(t_tok, MINIMAL_SYS, hp["prompt"], hp["reference"])

                # 4-way ported z_u evaluation (0 gradient steps!)
                port_nlls: dict[str, float] = {}
                for cid in unseen_ids:
                    t_handle.gate(True)
                    t_handle.apply_soul(unseen_souls[cid])
                    port_nlls[cid], _ = _seq_nll_and_logits(t_model, ids, rstart)

                rand_nlls = []
                for rz in rand_zs:
                    t_handle.gate(True)
                    t_handle.apply_soul(rz)
                    rn, _ = _seq_nll_and_logits(t_model, ids, rstart)
                    rand_nlls.append(rn)
                nll_rand = float(np.mean(rand_nlls))
                nll_other = float(np.mean([port_nlls[c] for c in unseen_ids if c != uid]))
                placebo_bar = min(nll_rand, nll_other)
                port_delta_placebos.append(placebo_bar - port_nlls[uid])

                best_port = min(port_nlls, key=port_nlls.get)
                if best_port == uid and port_nlls[uid] < max(port_nlls.values()) - 1e-6:
                    port_id_hits += 1
                port_total += 1

                # 4-way cold-start User-JEPA evaluation (0 gradient steps!)
                cold_nlls: dict[str, float] = {}
                for cid in unseen_ids:
                    t_handle.gate(True)
                    t_handle.apply_soul(cold_souls[cid])
                    cold_nlls[cid], _ = _seq_nll_and_logits(t_model, ids, rstart)

                c_norm = float(np.linalg.norm(cold_souls[uid]))
                c_rand = rng.standard_normal(256).astype(np.float32)
                c_rand = c_rand / (np.linalg.norm(c_rand) + 1e-8) * c_norm
                t_handle.gate(True)
                t_handle.apply_soul(c_rand)
                c_rand_nll, _ = _seq_nll_and_logits(t_model, ids, rstart)
                c_other_nll = float(np.mean([cold_nlls[c] for c in unseen_ids if c != uid]))
                cold_delta_placebos.append(min(c_rand_nll, c_other_nll) - cold_nlls[uid])

                best_cold = min(cold_nlls, key=cold_nlls.get)
                if best_cold == uid and cold_nlls[uid] < max(cold_nlls.values()) - 1e-6:
                    cold_id_hits += 1

                # Generate style rubric output on Gemma-4 flagship target (2 prompts per unseen persona = 8 gens)
                if tkey == "gemma4" and hp_idx < 2:
                    t_handle.gate(True)
                    t_handle.apply_soul(z_true)
                    gen_txt = _generate_greedy(t_model, t_tok, hp["prompt"], max_tokens=96)
                    style_scores.append(_score_unseen_rubric(u["rubric_type"], gen_txt))

        # Bit-exact adapter-OFF verification after applying souls
        t_handle.gate(False)
        after_off_nll_0, _ = _seq_nll_and_logits(t_model, p0_ids, p0_start)
        max_toggle_drift = max(max_toggle_drift, abs(after_off_nll_0 - base_off_nll_0))

        # Generic QA accuracy + KL drift on flagship Gemma-4 with U01 soul active
        if tkey == "gemma4":
            qa_hits = 0
            qa_kls: list[float] = []
            u0_z = unseen_souls["U01"]
            for qa in qa_items:
                q_ids, q_start = encode_prompt_and_reply(t_tok, MINIMAL_SYS, qa["prompt"], qa["expected"])
                t_handle.gate(False)
                _, base_q_logits = _seq_nll_and_logits(t_model, q_ids, q_start)
                t_handle.gate(True)
                t_handle.apply_soul(u0_z)
                _, adap_q_logits = _seq_nll_and_logits(t_model, q_ids, q_start)
                qa_kls.append(_mean_kl(adap_q_logits, base_q_logits))
                ans = _generate_greedy(t_model, t_tok, qa["prompt"], max_tokens=32)
                if qa["expected"].lower() in ans.lower():
                    qa_hits += 1
            qa_acc_gemma = qa_hits / len(qa_items)
            qa_kl_gemma = float(np.mean(qa_kls))

        target_results[tkey] = {
            "port_id_acc": round(port_id_hits / max(port_total, 1), 4),
            "port_delta_nll_vs_placebo": round(float(np.mean(port_delta_placebos)), 4),
            "cold_id_acc": round(cold_id_hits / max(port_total, 1), 4),
            "cold_delta_nll_vs_placebo": round(float(np.mean(cold_delta_placebos)), 4),
            "style_rubric": round(float(np.mean(style_scores)), 4) if style_scores else None,
        }

        t_handle.detach()
        del t_handle, t_model, t_tok
        gc.collect()
        mx.clear_cache()

    # --- PHASE 2: Universal Multimodal GCPA Fact Ledger (Cross-Encoder A=SigLIP2 1152d, Query B=Llama-3.2 3072d) ---
    ledger_index = UniversalLedgerIndex(hub_dim=256)
    ledger_index.fit_public_anchors(npz["siglip_probes"], npz["encb_probes"])

    doc_vecs_a: dict[str, np.ndarray] = {}
    for i, fid in enumerate(meta["text_fact_ids"]):
        doc_vecs_a[fid] = npz["siglip_text_facts"][i]
    for i, fid in enumerate(meta["img_fact_ids"]):
        doc_vecs_a[fid] = npz["siglip_img_facts"][i]

    with tempfile.TemporaryDirectory() as tmpd:
        store = ImprintStore(Path(tmpd) / "eval_ledger.db")
        ext_to_db = ledger_index.index_facts(store, ledger_cfg["facts"], doc_vecs_a)

        r3_hits = 0
        mrr_sum = 0.0
        for qi, q in enumerate(ledger_cfg["queries"]):
            preds = ledger_index.search(
                store,
                q["query"],
                npz["encb_queries"][qi],
                top_k=3,
            )
            exp = q["expected_id"]
            if exp in preds:
                r3_hits += 1
                mrr_sum += 1.0 / (preds.index(exp) + 1)
        recall_at_3 = r3_hits / len(ledger_cfg["queries"])
        mrr = mrr_sum / len(ledger_cfg["queries"])

        # Hard 1-click deletion leak check
        del_ids = set(ledger_cfg["deletion_test_ids"])
        for did in del_ids:
            ledger_index.delete_fact(store, ext_to_db[did])
        post_del_leaks = 0
        for qi, q in enumerate(ledger_cfg["queries"]):
            if q["expected_id"] not in del_ids:
                continue
            preds = ledger_index.search(
                store,
                q["query"],
                npz["encb_queries"][qi],
                top_k=5,
            )
            if any(p in del_ids for p in preds):
                post_del_leaks += 1

    # --- Compute Composite PLATONIC_METRIC (0..100) ---
    # Pillar 1 (35 pts): 0-step unseen-persona cross-family portability (avg across Gemma-4 & Llama-3.2)
    mean_port_id = 0.5 * (target_results["gemma4"]["port_id_acc"] + target_results["llama32"]["port_id_acc"])
    mean_port_delta = 0.5 * (
        target_results["gemma4"]["port_delta_nll_vs_placebo"]
        + target_results["llama32"]["port_delta_nll_vs_placebo"]
    )
    gemma_style = target_results["gemma4"]["style_rubric"] or 0.0
    p1_id = 12.0 * max(0.0, (mean_port_id - 0.25) / 0.75)
    p1_nll = 12.0 * min(1.0, max(0.0, mean_port_delta / 0.35))
    p1_chain = 5.0 * min(1.0, max(0.0, chain_cos))
    p1_style = 6.0 * min(1.0, max(0.0, gemma_style))
    pillar1 = p1_id + p1_nll + p1_chain + p1_style

    # Pillar 2 (25 pts): <50 ms Good-View User-JEPA 0-step cold start
    src_cold_id = src_cold_id_hits / max(src_cold_total, 1)
    mean_cold_id = (
        src_cold_id
        + target_results["gemma4"]["cold_id_acc"]
        + target_results["llama32"]["cold_id_acc"]
    ) / 3.0
    mean_cold_delta = 0.5 * (
        target_results["gemma4"]["cold_delta_nll_vs_placebo"]
        + target_results["llama32"]["cold_delta_nll_vs_placebo"]
    )
    mean_cold_ms = float(np.mean(cold_latencies))
    lat_score = 1.0 if mean_cold_ms <= 50.0 else max(0.0, 1.0 - (mean_cold_ms - 50.0) / 200.0)
    p2_id = 12.0 * max(0.0, (mean_cold_id - 0.25) / 0.75)
    p2_nll = 9.0 * min(1.0, max(0.0, mean_cold_delta / 0.30))
    p2_lat = 4.0 * lat_score if (mean_cold_id > 0.35 or mean_cold_delta > 0.02) else 0.0
    pillar2 = p2_id + p2_nll + p2_lat

    # Pillar 3 (25 pts): Universal Multimodal GCPA Fact Ledger
    pillar3 = 15.0 * recall_at_3 + 10.0 * mrr

    # Pillar 4 (15 pts): Null-space generic QA retention & low QA KL
    kl_score = max(0.0, 1.0 - qa_kl_gemma / 0.50)
    pillar4 = 10.0 * qa_acc_gemma + 5.0 * kl_score

    metric = round(pillar1 + pillar2 + pillar3 + pillar4, 3)
    guardrails_ok = (
        max_toggle_drift <= 1e-6
        and post_del_leaks == 0
        and qa_acc_gemma >= 0.85
    )

    summary = {
        "PLATONIC_METRIC": metric,
        "calibration_tier": calibration_tier,
        "guardrails_ok": guardrails_ok,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "pillars": {
            "p1_zero_step_port": round(pillar1, 3),
            "p2_user_jepa_cold": round(pillar2, 3),
            "p3_gcpa_ledger": round(pillar3, 3),
            "p4_safety_nullspace": round(pillar4, 3),
        },
        "phase1_portability": {
            "gemma4": target_results["gemma4"],
            "llama32": target_results["llama32"],
            "mean_port_id_acc": round(mean_port_id, 4),
            "mean_port_delta_nll": round(mean_port_delta, 4),
            "chain_consistency_cos": round(chain_cos, 4),
        },
        "phase2_ledger": {
            "recall_at_3": round(recall_at_3, 4),
            "mrr": round(mrr, 4),
            "post_deletion_leaks": post_del_leaks,
        },
        "phase3_jepa": {
            "src_qwen36_cold_id_acc": round(src_cold_id, 4),
            "mean_cold_id_acc": round(mean_cold_id, 4),
            "mean_cold_delta_nll": round(mean_cold_delta, 4),
            "mean_cold_latency_ms": round(mean_cold_ms, 2),
            "char_ngram_knn_baseline_id": round(ngram_knn_id, 4),
            "train_info": jepa_train_info,
        },
        "phase4_guardrails": {
            "generic_qa_acc_gemma4": round(qa_acc_gemma, 4),
            "generic_qa_kl_gemma4": round(qa_kl_gemma, 4),
            "max_toggle_off_drift": round(max_toggle_drift, 8),
        },
    }

    print(json.dumps(summary, indent=2), flush=True)
    print(f"METRIC={metric:.3f}", flush=True)
    if not guardrails_ok:
        raise SystemExit("GUARDRAIL_FAILED")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the Platonic Soul Protocol.")
    parser.add_argument(
        "--require-calibrated",
        action="store_true",
        help="Fail loudly if the full 88-persona + causal calibration bundle is missing.",
    )
    args = parser.parse_args()
    run_evaluation(require_calibrated=args.require_calibrated)
