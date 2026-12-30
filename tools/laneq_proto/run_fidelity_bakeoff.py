#!/usr/bin/env python3
"""
Strictly CPU-Only Real-Weight Cross-Layer Fidelity & Packing Throughput Bake-Off
for ADR-0004 LaneQ-2.6 & LaneQ-3.0 Codecs on DeepSeek-V4.1-Flash-1214.

Compares across stratified layers (L0, L10, L20, L30, L39) x W1/W3/W2 x multiple experts:
  1. Native MXFP4 (4.250 bpw, exact reference)
  2. EXL3 2.5 bpw MCG (2.510 bpw, staged production pack)
  3. LaneQ-2.6 (2.626 bpw Speed Tier: 32-entry 2D Pair-LUT + 4-bit signed K32 scale + sparse residuals)
  4. LaneQ-3.0 (3.000 bpw Fidelity Tier: antipodal 64-centroid 2D Pair-LUT + K-only global +/-1 H128 + NoH ablation)

Also verifies Astra XHigh's published 48-matrix SHA-256 hashes and benchmarks multi-threaded
CPU packing throughput (experts/sec, projected 40-layer pack time on M3 Ultra).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from safetensors_strict import SafetensorStore

BASE_SEED = 20261229
LANEQ3P0_SIGN_SEED = 0xD541C201
TOTAL_EXPERTS_40L = 40 * 384  # 15,360 routed experts
PROJ_EXPECTED_NK: Dict[str, Tuple[int, int]] = {
    "w1": (2304, 5120),
    "w3": (2304, 5120),
    "w2": (5120, 2304),
}


def check_rc(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with rc={rc}")


def check_finite(arr: np.ndarray, what: str) -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise RuntimeError(f"Non-finite values in {what}")


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(payload)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def load_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.laneq_dequant_mxfp4_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p
    ]
    lib.laneq_dequant_mxfp4_f64.restype = ctypes.c_int64

    lib.laneq_exl3_dequant_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int
    ]
    lib.laneq_exl3_dequant_f64.restype = ctypes.c_int

    lib.laneq_eval_weight_metrics_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_int
    ]
    lib.laneq_eval_weight_metrics_f64.restype = ctypes.c_int64

    lib.laneq_matmul_xwt_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int
    ]
    lib.laneq_matmul_xwt_f64.restype = None

    lib.laneq2p6_pack_unpack_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.laneq2p6_pack_unpack_f64.restype = ctypes.c_int

    lib.laneq2p6_pack_only.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_void_p
    ]
    lib.laneq2p6_pack_only.restype = ctypes.c_int

    lib.laneq2p6_pack_and_dump.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.laneq2p6_pack_and_dump.restype = ctypes.c_int
    lib.laneq_free_buf.argtypes = [ctypes.c_void_p]
    lib.laneq_free_buf.restype = None

    lib.laneq3p0_pack_unpack_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.laneq3p0_pack_unpack_f64.restype = ctypes.c_int

    lib.laneq3p0_pack_only.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.laneq3p0_pack_only.restype = ctypes.c_int
    return lib


def build_activations(K: int, top_cols: np.ndarray, seed: int, batch: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_gauss = rng.standard_normal((batch, K), dtype=np.float64)
    t_base = rng.standard_t(df=3.0, size=(batch, K)) / math.sqrt(3.0)
    x_heavy = t_base.astype(np.float64, copy=True)
    out_ch = rng.choice(K, size=max(1, int(round(0.01 * K))), replace=False)
    x_heavy[:, out_ch] *= 10.0
    x_heavy[rng.random((batch, K)) < 0.005] *= 10.0
    x_coh = t_base.astype(np.float64, copy=True)
    x_coh[:, top_cols] *= 10.0
    return {
        "gaussian": np.ascontiguousarray(x_gauss),
        "heavy_tail": np.ascontiguousarray(x_heavy),
        "coherent_outlier": np.ascontiguousarray(x_coh),
    }


def eval_variant(
    lib: ctypes.CDLL, w_ref: np.ndarray, w_hat: np.ndarray,
    x_suite: Dict[str, np.ndarray], y_ref: Dict[str, np.ndarray], nthreads: int
) -> Dict[str, Any]:
    N, K = w_ref.shape
    check_finite(w_hat, "w_hat")
    sc = np.zeros(7, dtype=np.float64)
    nf = int(lib.laneq_eval_weight_metrics_f64(w_ref.ctypes.data, w_hat.ctypes.data, N, K, sc.ctypes.data, nthreads))
    if nf != 0:
        raise RuntimeError(f"laneq_eval_weight_metrics_f64 reported nonfinite/error={nf}")
    check_finite(sc, "weight_metrics")

    out_m: Dict[str, Any] = {}
    for aname, X in x_suite.items():
        B = X.shape[0]
        Y_hat = np.empty((B, N), dtype=np.float64)
        lib.laneq_matmul_xwt_f64(X.ctypes.data, w_hat.ctypes.data, Y_hat.ctypes.data, B, N, K, nthreads)
        Yr = y_ref[aname]
        diff = Yr - Y_hat
        y2 = float(np.sum(Yr * Yr))
        e2 = float(np.sum(diff * diff))
        tok_y2 = np.sum(Yr * Yr, axis=1)
        tok_e2 = np.sum(diff * diff, axis=1)
        tok_rel = 100.0 * np.sqrt(tok_e2 / np.maximum(tok_y2, 1e-300))
        tok_cos = np.sum(Yr * Y_hat, axis=1) / np.sqrt(np.maximum(tok_y2 * np.sum(Y_hat * Y_hat, axis=1), 1e-300))
        sqnr_val = 0.0 if y2 <= 0.0 else (10.0 * math.log10(y2 / e2) if e2 > 0.0 else 999.0)
        out_m[aname] = {
            "sqnr_db": round(sqnr_val, 4),
            "rel_l2_pct": round(100.0 * math.sqrt(e2 / y2) if y2 > 0.0 else 0.0, 4),
            "worst_tok_rel_l2_pct": round(float(np.max(tok_rel)), 4),
            "cos_min": round(float(np.min(tok_cos)), 6),
        }

    return {
        "sqnr_db": round(float(sc[0]), 4),
        "rel_l2_pct": round(float(sc[1]), 4),
        "norm_ratio": round(float(sc[2]), 6),
        "cos_sim": round(float(sc[3]), 7),
        "worst_row_sqnr_db": round(float(sc[4]), 4),
        "peak_over_rms": round(float(sc[5]), 4),
        "output": out_m,
    }


def run_reference_48_crosscheck(lib: ctypes.CDLL, nat: SafetensorStore, nthreads: int) -> Dict[str, Any]:
    """Exact cross-check of LaneQ-2.6 against the 48-matrix reference SHA-256 receipts."""
    tasks = []
    for e in [0, 64, 128, 192, 256, 320]:
        for p in ["w1", "w3", "w2"]:
            tasks.append((0, e, p))
    for L in [20, 39]:
        for e in [0, 77, 154, 231, 308]:
            for p in ["w1", "w3", "w2"]:
                tasks.append((L, e, p))

    h_packed = hashlib.sha256()
    h_recon = hashlib.sha256()
    total_res = 0
    total_bytes = 0
    total_elems = 0
    sqnrs = []
    t0 = time.monotonic()

    for L, e, p in tasks:
        pfx = f"layers.{L}.ffn.experts.{e}.{p}"
        w_u8, s_u8, N, K = nat.read_mxfp4_pair(pfx, PROJ_EXPECTED_NK[p])

        stream_ptr = ctypes.c_void_p()
        stream_len = ctypes.c_size_t()
        num_res = ctypes.c_uint32()
        rec_f32 = np.empty((N, K), dtype=np.float32)
        rc = int(lib.laneq2p6_pack_and_dump(
            w_u8.ctypes.data, s_u8.ctypes.data, N, K, nthreads,
            ctypes.byref(stream_ptr), ctypes.byref(stream_len),
            rec_f32.ctypes.data, ctypes.byref(num_res),
        ))
        check_rc(rc, f"laneq2p6_pack_and_dump({pfx})")
        raw_bytes = ctypes.string_at(stream_ptr.value, stream_len.value)
        lib.laneq_free_buf(stream_ptr)
        check_finite(rec_f32, f"laneq2p6_recon_f32({pfx})")
        h_packed.update(raw_bytes)
        h_recon.update(rec_f32.tobytes())
        total_res += int(num_res.value)
        total_bytes += int(stream_len.value)
        total_elems += N * K

        w_ref = np.empty((N, K), dtype=np.float64)
        bad = int(lib.laneq_dequant_mxfp4_f64(w_u8.ctypes.data, s_u8.ctypes.data, N, K, w_ref.ctypes.data))
        check_rc(bad, f"laneq_dequant_mxfp4_f64({pfx})")
        sc = np.zeros(7, dtype=np.float64)
        w_hat64 = rec_f32.astype(np.float64)
        nf = int(lib.laneq_eval_weight_metrics_f64(w_ref.ctypes.data, w_hat64.ctypes.data, N, K, sc.ctypes.data, nthreads))
        check_rc(nf, f"laneq_eval_weight_metrics_f64({pfx})")
        sqnrs.append(float(sc[0]))

    dt = time.monotonic() - t0
    sha_p = h_packed.hexdigest()
    sha_r = h_recon.hexdigest()
    ref_sha_p = "0037f57f6092f0a42961c4e00953476968637cf62ea5770ecbdf10d7dad04f89"
    ref_sha_r = "9988c719ae21d8374a2407dd271af75a1785aee02c85f967ed457f2f5b651444"
    return {
        "matrices": len(tasks),
        "total_elements": total_elems,
        "total_residuals": total_res,
        "effective_bpw": round(8.0 * total_bytes / total_elems, 6),
        "mean_sqnr_db": round(float(np.mean(sqnrs)), 4),
        "min_sqnr_db": round(float(np.min(sqnrs)), 4),
        "packed_sha256": sha_p,
        "packed_sha256_matches_reference": (sha_p == ref_sha_p),
        "recon_f32_sha256": sha_r,
        "recon_f32_sha256_matches_reference": (sha_r == ref_sha_r),
        "elapsed_s": round(dt, 2),
    }


def run_packing_benchmark(lib: ctypes.CDLL, nat: SafetensorStore) -> Dict[str, Any]:
    """Measure pure-CPU multi-threaded packing speed on 8 full real experts (24 matrices = 283M weights)."""
    experts_data = []
    sample_weights = 0
    t_io0 = time.monotonic()
    for L, e in [(0, 0), (0, 64), (0, 128), (0, 192), (20, 0), (20, 64), (20, 128), (20, 192)]:
        mats = []
        for p in ["w1", "w3", "w2"]:
            pfx = f"layers.{L}.ffn.experts.{e}.{p}"
            w_u8, s_u8, N, K = nat.read_mxfp4_pair(pfx, PROJ_EXPECTED_NK[p])
            sample_weights += N * K
            mats.append((w_u8.copy(), s_u8.copy(), N, K))
        experts_data.append(mats)
    io_s = time.monotonic() - t_io0
    n_exp = len(experts_data)
    meta = np.zeros(2, dtype=np.uint64)

    results: Dict[str, Any] = {
        "sample_experts": n_exp,
        "sample_matrices": sum(len(m) for m in experts_data),
        "sample_weights": sample_weights,
        "io_read_s": round(io_s, 3),
        "laneq2p6_by_threads": {},
        "laneq3p0_by_threads": {},
    }

    for nt in [1, 4, 8, 16, 24]:
        w0, s0, N0, K0 = experts_data[0][0]
        check_rc(int(lib.laneq2p6_pack_only(w0.ctypes.data, s0.ctypes.data, N0, K0, nt, meta.ctypes.data)), "laneq2p6_warmup")
        check_rc(int(lib.laneq3p0_pack_only(w0.ctypes.data, s0.ctypes.data, N0, K0, 1, LANEQ3P0_SIGN_SEED, nt, meta.ctypes.data)), "laneq3p0_warmup")

        t0 = time.monotonic()
        for mats in experts_data:
            for wu, su, N, K in mats:
                rc = int(lib.laneq2p6_pack_only(wu.ctypes.data, su.ctypes.data, N, K, nt, meta.ctypes.data))
                check_rc(rc, f"laneq2p6_pack_only(nt={nt})")
        dt1 = time.monotonic() - t0
        eps1 = n_exp / dt1
        results["laneq2p6_by_threads"][str(nt)] = {
            "elapsed_s": round(dt1, 4),
            "experts_per_sec": round(eps1, 2),
            "projected_40L_15360exp_min": round((TOTAL_EXPERTS_40L / eps1) / 60.0, 2),
        }

        t0 = time.monotonic()
        for mats in experts_data:
            for wu, su, N, K in mats:
                rc = int(lib.laneq3p0_pack_only(wu.ctypes.data, su.ctypes.data, N, K, 1, LANEQ3P0_SIGN_SEED, nt, meta.ctypes.data))
                check_rc(rc, f"laneq3p0_pack_only(nt={nt})")
        dt2 = time.monotonic() - t0
        eps2 = n_exp / dt2
        results["laneq3p0_by_threads"][str(nt)] = {
            "elapsed_s": round(dt2, 4),
            "experts_per_sec": round(eps2, 2),
            "projected_40L_15360exp_min": round((TOTAL_EXPERTS_40L / eps2) / 60.0, 2),
        }
    return results


def _opt_mean(xs: List[Optional[float]]) -> Optional[float]:
    if any(x is None for x in xs):
        return None
    return round(float(np.mean([float(x) for x in xs])), 4)


def _opt_min(xs: List[Optional[float]]) -> Optional[float]:
    if any(x is None for x in xs):
        return None
    return round(float(np.min([float(x) for x in xs])), 4)


def summarize_codec(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    vals = [r["variants"][key] for r in rows]
    total_bytes = sum(v["packed_bytes"] for v in vals)
    total_elems = sum(r["n_elements"] for r in rows)
    res_total = sum(v.get("num_residuals", 0) for v in vals)
    by_proj = {
        p: _opt_mean([r["variants"][key]["sqnr_db"] for r in rows if r["proj"] == p])
        for p in ["w1", "w3", "w2"]
    }
    return {
        "effective_bpw": round(8.0 * total_bytes / total_elems, 6),
        "mean_sqnr_db": _opt_mean([v["sqnr_db"] for v in vals]),
        "min_matrix_sqnr_db": _opt_min([v["sqnr_db"] for v in vals]),
        "mean_rel_l2_pct": round(float(np.mean([v["rel_l2_pct"] for v in vals])), 4),
        "mean_norm_ratio": round(float(np.mean([v["norm_ratio"] for v in vals])), 6),
        "worst_row_sqnr_db": _opt_min([v["worst_row_sqnr_db"] for v in vals]),
        "peak_over_rms": round(float(np.max([v["peak_over_rms"] for v in vals])), 4),
        "gauss_sqnr_db": _opt_mean([v["output"]["gaussian"]["sqnr_db"] for v in vals]),
        "heavy_sqnr_db": _opt_mean([v["output"]["heavy_tail"]["sqnr_db"] for v in vals]),
        "coherent_sqnr_db": _opt_mean([v["output"]["coherent_outlier"]["sqnr_db"] for v in vals]),
        "coherent_mean_rel_l2_pct": round(float(np.mean([v["output"]["coherent_outlier"]["rel_l2_pct"] for v in vals])), 4),
        "coherent_worst_tok_rel_l2_pct": round(float(np.max([v["output"]["coherent_outlier"]["worst_tok_rel_l2_pct"] for v in vals])), 4),
        "total_residuals": res_total,
        "by_proj_sqnr_db": by_proj,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-weight cross-layer fidelity & packing bake-off (CPU-only).")
    ap.add_argument("--native-dir", type=Path, required=True)
    ap.add_argument("--exl3-dir", type=Path, required=True)
    ap.add_argument("--lib", type=Path, default=Path(__file__).resolve().parent / "build" / "liblaneq_codec.dylib")
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "receipts" / "fidelity_bakeoff.json")
    ap.add_argument("--out-pack-json", type=Path, default=Path(__file__).resolve().parent / "receipts" / "packing_throughput.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip-reference-48", "--skip-astra-48", dest="skip_reference_48", action="store_true")
    args = ap.parse_args()

    lib = load_lib(args.lib)
    nat = SafetensorStore(args.native_dir)
    exl = SafetensorStore(args.exl3_dir)

    layers = [0, 10, 20, 30, 39]
    experts = [0, 96, 192, 288]  # strictly excludes LaneQ-2.6 training expert L10 exp31
    projs = ["w1", "w3", "w2"]

    rows: List[Dict[str, Any]] = []
    t_all = time.monotonic()
    idx = 0
    for L in layers:
        for e in experts:
            for p in projs:
                pfx = f"layers.{L}.ffn.experts.{e}.{p}"
                w_u8, s_u8, N, K = nat.read_mxfp4_pair(pfx, PROJ_EXPECTED_NK[p])

                w_ref = np.empty((N, K), dtype=np.float64)
                bad = int(lib.laneq_dequant_mxfp4_f64(w_u8.ctypes.data, s_u8.ctypes.data, N, K, w_ref.ctypes.data))
                check_rc(bad, f"laneq_dequant_mxfp4_f64({pfx})")
                check_finite(w_ref, f"w_ref({pfx})")

                col_w2 = np.sum(w_ref * w_ref, axis=0)
                k_col = max(1, int(math.ceil(0.01 * K)))
                top_cols = np.argsort(col_w2)[::-1][:k_col]
                x_suite = build_activations(K, top_cols, BASE_SEED + idx * 997, args.batch)
                y_ref: Dict[str, np.ndarray] = {}
                for aname, X in x_suite.items():
                    Yr = np.empty((X.shape[0], N), dtype=np.float64)
                    lib.laneq_matmul_xwt_f64(X.ctypes.data, w_ref.ctypes.data, Yr.ctypes.data, X.shape[0], N, K, args.threads)
                    y_ref[aname] = Yr

                variants: Dict[str, Any] = {}
                variants["native_mxfp4"] = {
                    "packed_bytes": (N * K // 32) * 17,
                    "effective_bpw": 4.25,
                    "sqnr_db": None,
                    "rel_l2_pct": 0.0,
                    "norm_ratio": 1.0,
                    "cos_sim": 1.0,
                    "worst_row_sqnr_db": None,
                    "peak_over_rms": 0.0,
                    "num_residuals": 0,
                    "output": {
                        k: {"sqnr_db": None, "rel_l2_pct": 0.0, "worst_tok_rel_l2_pct": 0.0, "cos_min": 1.0}
                        for k in x_suite
                    },
                }

                # EXL3 2.5 bpw MCG
                tr_u16, su_u16, sv_u16, exl_bytes = exl.read_exl3_triple(pfx, N, K)
                w_exl = np.empty((N, K), dtype=np.float64)
                rc_exl = int(lib.laneq_exl3_dequant_f64(
                    tr_u16.ctypes.data, su_u16.ctypes.data, sv_u16.ctypes.data,
                    K, N, w_exl.ctypes.data, args.threads,
                ))
                check_rc(rc_exl, f"laneq_exl3_dequant_f64({pfx})")
                m_exl = eval_variant(lib, w_ref, w_exl, x_suite, y_ref, args.threads)
                m_exl["packed_bytes"] = exl_bytes
                m_exl["effective_bpw"] = round(8.0 * exl_bytes / (N * K), 6)
                m_exl["num_residuals"] = 0
                variants["exl3_2p5_mcg"] = m_exl
                del w_exl

                # LaneQ-2.6 (2.626 bpw Speed Tier)
                w_26 = np.empty((N, K), dtype=np.float64)
                m26_meta = np.zeros(5, dtype=np.uint64)
                rc_26 = int(lib.laneq2p6_pack_unpack_f64(
                    w_u8.ctypes.data, s_u8.ctypes.data, N, K, args.threads, w_26.ctypes.data, m26_meta.ctypes.data
                ))
                check_rc(rc_26, f"laneq2p6_pack_unpack_f64({pfx})")
                m_26 = eval_variant(lib, w_ref, w_26, x_suite, y_ref, args.threads)
                m_26["packed_bytes"] = int(m26_meta[0])
                m_26["effective_bpw"] = round(8.0 * int(m26_meta[0]) / (N * K), 6)
                m_26["num_residuals"] = int(m26_meta[1])
                m_26["max_res_in_n8"] = int(m26_meta[3])
                m_26["nz_res_n8_groups"] = int(m26_meta[4])
                variants["laneq2p6"] = m_26
                del w_26

                # LaneQ-3.0 (3.000 bpw Fidelity Tier, K-only global +/-1 H128)
                w_30 = np.empty((N, K), dtype=np.float64)
                m30_meta = np.zeros(2, dtype=np.uint64)
                rc_30 = int(lib.laneq3p0_pack_unpack_f64(
                    w_u8.ctypes.data, s_u8.ctypes.data, N, K, 1, LANEQ3P0_SIGN_SEED, args.threads,
                    w_30.ctypes.data, m30_meta.ctypes.data
                ))
                check_rc(rc_30, f"laneq3p0_pack_unpack_f64({pfx})")
                m_30 = eval_variant(lib, w_ref, w_30, x_suite, y_ref, args.threads)
                m_30["packed_bytes"] = int(m30_meta[0])
                m_30["effective_bpw"] = round(8.0 * int(m30_meta[0]) / (N * K), 6)
                m_30["num_residuals"] = 0
                variants["laneq3p0"] = m_30
                del w_30

                # LaneQ-3.0 NoH ablation (zero H128)
                w_30n = np.empty((N, K), dtype=np.float64)
                rc_30n = int(lib.laneq3p0_pack_unpack_f64(
                    w_u8.ctypes.data, s_u8.ctypes.data, N, K, 0, LANEQ3P0_SIGN_SEED, args.threads,
                    w_30n.ctypes.data, m30_meta.ctypes.data
                ))
                check_rc(rc_30n, f"laneq3p0_pack_unpack_f64_noh({pfx})")
                m_30n = eval_variant(lib, w_ref, w_30n, x_suite, y_ref, args.threads)
                m_30n["packed_bytes"] = int(m30_meta[0])
                m_30n["effective_bpw"] = round(8.0 * int(m30_meta[0]) / (N * K), 6)
                m_30n["num_residuals"] = 0
                variants["laneq3p0_noh_ablation"] = m_30n
                del w_30n

                rows.append({
                    "layer": L, "expert": e, "proj": p, "shape": [N, K],
                    "n_elements": N * K, "variants": variants,
                })
                idx += 1
                if idx % 6 == 0 or idx == len(layers) * len(experts) * len(projs):
                    print(
                        f"[{idx:2d}/{len(layers)*len(experts)*len(projs)}] L{L:02d} E{e:03d} {p}: "
                        f"EXL3={m_exl['sqnr_db']:.2f} LaneQ-2.6={m_26['sqnr_db']:.2f}(res={m_26['num_residuals']}) "
                        f"LaneQ-3.0={m_30['sqnr_db']:.2f} NoH={m_30n['sqnr_db']:.2f} dB",
                        flush=True,
                    )

    summary = {
        k: summarize_codec(rows, k)
        for k in ["native_mxfp4", "exl3_2p5_mcg", "laneq2p6", "laneq3p0", "laneq3p0_noh_ablation"]
    }
    w26 = sum(1 for r in rows if r["variants"]["laneq2p6"]["sqnr_db"] > r["variants"]["exl3_2p5_mcg"]["sqnr_db"])
    w30 = sum(1 for r in rows if r["variants"]["laneq3p0"]["sqnr_db"] > r["variants"]["exl3_2p5_mcg"]["sqnr_db"])

    ref_check = None if args.skip_reference_48 else run_reference_48_crosscheck(lib, nat, args.threads)
    pack_bench = run_packing_benchmark(lib, nat)

    report = {
        "codec_family": "LaneQ",
        "corpus": {
            "layers": layers,
            "experts": experts,
            "projections": projs,
            "total_matrices": len(rows),
            "total_weights": sum(r["n_elements"] for r in rows),
            "activation_batch": args.batch,
            "elapsed_s": round(time.monotonic() - t_all, 2),
        },
        "win_counts_vs_exl3_2p5": {
            "laneq2p6": f"{w26}/{len(rows)}",
            "laneq3p0": f"{w30}/{len(rows)}",
        },
        "summary": summary,
        "reference_48_matrix_sha256_check": ref_check,
        "matrices": rows,
    }
    atomic_write_json(args.out_json, report)
    atomic_write_json(args.out_pack_json, pack_bench)

    print("\n=== STRATIFIED 5-LAYER FIDELITY SUMMARY (60 MATRICES = 707.8M WEIGHTS) ===")
    print(f"{'Codec':24s} {'bpw':>7s} {'SQNR':>7s} {'MinMtx':>7s} {'WstRow':>7s} {'NormR':>7s} {'CohRelL2':>9s} {'CohWst':>8s} {'Res':>5s}")
    for k, s in summary.items():
        sq_s = "    ref" if s["mean_sqnr_db"] is None else f"{s['mean_sqnr_db']:7.3f}"
        mn_s = "    ref" if s["min_matrix_sqnr_db"] is None else f"{s['min_matrix_sqnr_db']:7.3f}"
        wr_s = "    ref" if s["worst_row_sqnr_db"] is None else f"{s['worst_row_sqnr_db']:7.3f}"
        print(
            f"{k:24s} {s['effective_bpw']:7.4f} {sq_s} {mn_s} {wr_s} {s['mean_norm_ratio']:7.5f} "
            f"{s['coherent_mean_rel_l2_pct']:8.3f}% {s['coherent_worst_tok_rel_l2_pct']:7.2f}% {s['total_residuals']:5d}"
        )
    print(f"Wins vs EXL3 2.5 MCG: LaneQ-2.6={w26}/{len(rows)}, LaneQ-3.0={w30}/{len(rows)}")
    if ref_check:
        print(
            f"\nReference 48-matrix cross-check: SQNR={ref_check['mean_sqnr_db']} dB, res={ref_check['total_residuals']}, "
            f"bpw={ref_check['effective_bpw']}, packed_sha_match={ref_check['packed_sha256_matches_reference']}, "
            f"recon_sha_match={ref_check['recon_f32_sha256_matches_reference']}"
        )
        if not (ref_check["packed_sha256_matches_reference"] and ref_check["recon_f32_sha256_matches_reference"]):
            print("ERROR: Reference 48-matrix SHA-256 verification FAILED!", flush=True)
            return 1
    print("\n=== CPU PACKING THROUGHPUT (M3 ULTRA CPU, 8 REAL EXPERTS = 24 MATRICES) ===")
    for nt in ["1", "4", "8", "16", "24"]:
        p26 = pack_bench["laneq2p6_by_threads"][nt]
        p30 = pack_bench["laneq3p0_by_threads"][nt]
        print(
            f"  {int(nt):2d}T | LaneQ-2.6: {p26['experts_per_sec']:6.2f} exp/s ({p26['projected_40L_15360exp_min']:5.2f} min/40L) | "
            f"LaneQ-3.0: {p30['experts_per_sec']:6.2f} exp/s ({p30['projected_40L_15360exp_min']:5.2f} min/40L)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
