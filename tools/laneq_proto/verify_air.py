#!/usr/bin/env python3
"""Offline Metal 3.2 & 4.0 AIR verifier enforcing exact LaneQ-2.6 and LaneQ-3.0 invariants.

Checks:
  - Exact Metal [[kernel]] entry-point set from !air.kernel metadata (fails on missing OR extra kernels)
  - Whole-function alloca == 0 across all advertised kernels (including transitive callees)
  - No integer multiply, shuffle, barrier, TGSM write, or unclassified call inside ALL cyclic loop SCCs
    (and transitive callees, including __attribute__((noinline)) helpers) for all LaneQ GEMM kernels
  - Non-empty K-loop SCC on every GEMM kernel and exact LUT / dev128 / dev64 counts
  - Bounded static threadgroup memory per LaneQ projection, including transitive helpers
  - Atomic publication of metallibs, JSON receipt, and stamp ONLY AFTER all invariants pass
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

KERNEL_FILES = [
    ("laneq2p6", "laneq2p6_kernels.metal"),
    ("laneq3p0", "laneq3p0_kernels.metal"),
    ("baseline_mxfp4", "baseline_mxfp4_kernels.metal"),
    ("baseline_exl3", "baseline_exl3_kernels.metal"),
]

EXPECTED_KERNELS: Dict[str, Set[str]] = {
    **{codec: {f"{codec}_{op}_r{r}" for op in ("w13", "w2") for r in (1, 2, 4, 8)}
       for codec in ("laneq2p6", "laneq3p0")},
    "baseline_mxfp4": {
        "baseline_mxfp4_w13_r1", "baseline_mxfp4_w13_r4", "baseline_mxfp4_w13_r8",
        "baseline_mxfp4_w2_r1", "baseline_mxfp4_w2_r4", "baseline_mxfp4_w2_r8",
    },
    "baseline_exl3": {
        "baseline_exl3_rotate_in_w13", "baseline_exl3_rotate_out_swiglu", "baseline_exl3_rotate_out_w2",
        "baseline_exl3_w1_r1", "baseline_exl3_w1_r4", "baseline_exl3_w1_r8",
        "baseline_exl3_w3_r1", "baseline_exl3_w3_r4", "baseline_exl3_w3_r8",
        "baseline_exl3_w2_r1", "baseline_exl3_w2_r4", "baseline_exl3_w2_r8",
    },
}

# Independent launch contract. For each r1/r2/r4/r8 tier record the
# number of N8 strips sharing X and whether the codebook lives in TGSM.
EXACT_LANEQ_SPEC = {
    f"{codec}_{op}_r{r}": (r, strips, staged)
    for (codec, op), tiers in {
        ("laneq2p6", "w13"): [(1, False), (2, True), (2, True), (1, True)],
        ("laneq2p6", "w2"): [(2, True), (2, True), (2, True), (2, True)],
        ("laneq3p0", "w13"): [(1, True), (2, True), (2, True), (1, True)],
        ("laneq3p0", "w2"): [(2, True), (2, False), (2, True), (2, True)],
    }.items()
    for r, (strips, staged) in zip((1, 2, 4, 8), tiers)
}
EXPECTED_KERNELS["laneq3p0"].add("laneq3p0_k_h128_bf16")

GEMM_LOOP_KERNELS: Set[str] = (
    set(EXACT_LANEQ_SPEC.keys())
    | EXPECTED_KERNELS["baseline_mxfp4"]
    | {k for k in EXPECTED_KERNELS["baseline_exl3"] if not k.startswith("baseline_exl3_rotate_")}
)

STANDARDS = ["metal3.2", "metal4.0"]
IMUL_RE = re.compile(
    r"(?:=\s*mul\b|@air\.(?:mul|mad|mul24|mad24|mul_hi)\.[su]\.|@llvm\.[us]mul\.)"
)
TGSM_RE = re.compile(r"addrspace\(3\).*\b(?:load|store|atomicrmw|cmpxchg)\b|\b(?:load|store|atomicrmw|cmpxchg)\b.*addrspace\(3\)")
BLOCK_HDR_RE = re.compile(r'^(?:"([^"]+)"|([A-Za-z0-9_.$-]+)):(?:\s*;.*)?$')
LABEL_REF_RE = re.compile(r'label\s+%(?:"([^"]+)"|([A-Za-z0-9_.$-]+))')
CALL_LINE_RE = re.compile(r"\b(?:tail\s+|musttail\s+|notail\s+)?(?:call|invoke)\b")
DIRECT_CALLEE_RE = re.compile(r'@(?:"([^"]+)"|([A-Za-z0-9_.$-]+))\s*\(')
SAFE_KLOOP_INTRINSIC_RE = re.compile(
    r"^(?:air\.(?:simd_shuffle|fma|convert|min|max|select|fabs|clamp|fast_fma)\."
    r"|llvm\.(?:fshl|fshr|fabs|bitreverse|ctlz|cttz|smax|smin|umax|umin|lifetime)\.)"
)


def run_cmd(cmd: List[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr}")
    return p.stdout


def parse_functions(ll_text: str) -> Dict[str, str]:
    funcs: Dict[str, str] = {}
    cur_name = None
    cur_lines: List[str] = []
    for line in ll_text.splitlines():
        if line.startswith("define "):
            m = re.search(r'@(?:"([^"]+)"|([A-Za-z0-9_.$-]+))\s*\(', line)
            cur_name = (m.group(1) or m.group(2)) if m else None
            cur_lines = [line]
        elif cur_name is not None:
            cur_lines.append(line)
            if line == "}":
                funcs[cur_name] = "\n".join(cur_lines)
                cur_name = None
                cur_lines = []
    return funcs


def parse_kernel_entrypoints(ll_text: str) -> Set[str]:
    """Extract exact Metal [[kernel]] entry points from !air.kernel metadata."""
    m = re.search(r"^!air\.kernel\s*=\s*!\{([^}]*)\}", ll_text, re.MULTILINE)
    if not m:
        raise RuntimeError("Missing !air.kernel metadata in AIR module")
    node_ids = re.findall(r"!(\d+)", m.group(1))
    if not node_ids:
        raise RuntimeError("Empty !air.kernel metadata in AIR module")
    nodes: Dict[str, str] = {}
    for line in ll_text.splitlines():
        nm = re.match(r"^!(\d+)\s*=\s*(.*)$", line)
        if nm:
            nodes[nm.group(1)] = nm.group(2)
    kernels: Set[str] = set()
    for nid in node_ids:
        body = nodes.get(nid)
        if not body:
            raise RuntimeError(f"Unresolved !air.kernel metadata node !{nid}")
        km = re.search(r'@(?:"([^"]+)"|([A-Za-z0-9_.$-]+))', body)
        if not km:
            raise RuntimeError(f"Malformed !air.kernel entry !{nid}: {body}")
        name = km.group(1) or km.group(2)
        if name in kernels:
            raise RuntimeError(f"Duplicate !air.kernel entry {name}")
        kernels.add(name)
    return kernels


def split_basic_blocks(func_ir: str) -> List[Tuple[str, List[str]]]:
    blocks: List[Tuple[str, List[str]]] = []
    cur_lbl = "entry"
    cur_body: List[str] = []
    for line in func_ir.splitlines()[1:]:
        if line == "}":
            break
        m = BLOCK_HDR_RE.match(line)
        if m:
            if cur_body:
                blocks.append((cur_lbl, cur_body))
            cur_lbl = m.group(1) or m.group(2)
            cur_body = []
        else:
            cur_body.append(line)
    if cur_body:
        blocks.append((cur_lbl, cur_body))
    return blocks


def find_all_cyclic_sccs(blocks: List[Tuple[str, List[str]]]) -> List[List[int]]:
    idx_by_lbl = {lbl: i for i, (lbl, _) in enumerate(blocks)}
    n = len(blocks)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i, (_, body) in enumerate(blocks):
        full = "\n".join(body)
        for m in LABEL_REF_RE.finditer(full):
            tgt = m.group(1) or m.group(2)
            ti = idx_by_lbl.get(tgt)
            if ti is not None and ti not in adj[i]:
                adj[i].append(ti)

    def reachable_from(start: int) -> Set[int]:
        seen: Set[int] = set()
        stack = list(adj[start])
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                stack.extend(adj[u])
        return seen

    reach = [reachable_from(i) for i in range(n)]
    visited = [False] * n
    sccs: List[List[int]] = []
    for i in range(n):
        if visited[i] or i not in reach[i]:
            continue
        comp = sorted(j for j in range(n) if j in reach[i] and i in reach[j])
        for j in comp:
            visited[j] = True
        sccs.append(comp)
    return sccs


def extract_calls_from_text(ir_text: str) -> Tuple[List[str], List[str]]:
    """Return (direct_callees, indirect_call_lines) from LLVM IR text."""
    direct: List[str] = []
    indirect: List[str] = []
    for ln in ir_text.splitlines():
        if not CALL_LINE_RE.search(ln):
            continue
        m = DIRECT_CALLEE_RE.search(ln)
        if m:
            direct.append(m.group(1) or m.group(2))
        else:
            indirect.append(ln.strip())
    return direct, indirect


def expand_transitive_ir(seed_text: str, funcs: Dict[str, str], check_unclassified: bool) -> Tuple[str, List[str], List[str]]:
    """Collect seed_text plus full bodies of all transitively reachable module-defined callees."""
    chunks: List[str] = [seed_text]
    visited: Set[str] = set()
    queue: List[str] = []
    unclassified: List[str] = []
    callees_seen: List[str] = []

    def scan_text(txt: str) -> None:
        direct, indirect = extract_calls_from_text(txt)
        for ind in indirect:
            unclassified.append(f"indirect:{ind}")
        for callee in direct:
            if callee in funcs:
                if callee not in visited:
                    visited.add(callee)
                    callees_seen.append(callee)
                    queue.append(callee)
            elif check_unclassified and not SAFE_KLOOP_INTRINSIC_RE.match(callee):
                unclassified.append(callee)

    scan_text(seed_text)
    while queue:
        fn = queue.pop(0)
        body = funcs[fn]
        chunks.append(body)
        scan_text(body)
    return "\n".join(chunks), callees_seen, sorted(set(unclassified))


BARRIER_RE = re.compile(r'@"?air\.[\w.]*barrier\b')
SHUFFLE_RE = re.compile(r'@"?air\.simd_shuffle[\w.]*')
GLOBAL_RE = re.compile(r'@("[^"]+"|[\w.$-]+)')


def static_tgsm(ll_text: str) -> Dict[str, int]:
    """Only the audited 32-bit scalar arrays are valid scratch declarations."""
    sizes = {}
    for line in ll_text.splitlines():
        name = GLOBAL_RE.match(line)
        if not name or not re.search(r"addrspace\(3\)\s+(?:global|constant)\b", line):
            continue
        match = re.search(r"addrspace\(3\) global \[(\d+) x (?:i32|float)\] undef, align (\d+)$", line)
        if not match or int(match.group(2)) > 16:
            raise RuntimeError(f"Unsupported static TGSM declaration: {line}")
        # Conservatively round each allocation up to a 16-byte boundary.
        sizes[name.group(1)] = (int(match.group(1)) * 4 + 15) & ~15
    return sizes


def analyze_kernel(name: str, func_ir: str, all_funcs: Dict[str, str] | None = None,
                   tgsm: Dict[str, int] | None = None) -> Dict[str, Any]:
    funcs = all_funcs if all_funcs is not None else {name: func_ir}
    whole_ir, whole_callees, _ = expand_transitive_ir(func_ir, funcs, check_unclassified=False)
    allocas = len(re.findall(r"\balloca\b", whole_ir))
    blocks = split_basic_blocks(func_ir)
    sccs = find_all_cyclic_sccs(blocks)

    kblocks: List[Tuple[str, List[str]]] = []
    other_loop_texts: List[str] = []
    if sccs:
        scored = [
            (
                len(re.findall(r"@air\.fma\.|@air\.simd_shuffle", "\n".join("\n".join(blocks[j][1]) for j in c))),
                -len(c),
                c,
            )
            for c in sccs
        ]
        scored.sort(reverse=True)
        if scored[0][0] > 0:
            k_comp = scored[0][2]
            kblocks = [blocks[j] for j in k_comp]
            for _, _, c in scored[1:]:
                other_loop_texts.append("\n".join("\n".join(blocks[j][1]) for j in c))
        else:
            for _, _, c in scored:
                other_loop_texts.append("\n".join("\n".join(blocks[j][1]) for j in c))

    k_raw = "\n".join("\n".join(b) for _, b in kblocks)
    k_text, k_callees, k_unclass = expand_transitive_ir(k_raw, funcs, check_unclassified=True)
    other_raw = "\n".join(other_loop_texts)
    other_text, other_callees, other_unclass = expand_transitive_ir(other_raw, funcs, check_unclassified=True)

    imul_lines = [ln.strip() for ln in k_text.splitlines() if IMUL_RE.search(ln)]
    other_imul_lines = [ln.strip() for ln in other_text.splitlines() if IMUL_RE.search(ln)]
    tgsm_k_lines = [ln.strip() for ln in k_text.splitlines() if TGSM_RE.search(ln)]
    tgsm_other_lines = [ln.strip() for ln in other_text.splitlines() if TGSM_RE.search(ln)]

    return {
        "kernel": name,
        "allocas_whole_fn": allocas,
        "static_tgsm_bytes": sum((tgsm or {}).get(sym, 0) for sym in set(GLOBAL_RE.findall(whole_ir))),
        "barriers_whole_fn": len(BARRIER_RE.findall(whole_ir)),
        "k_loop_barriers": len(BARRIER_RE.findall(k_text)),
        "other_loops_barriers": len(BARRIER_RE.findall(other_text)),
        "other_loops_shuffles": len(SHUFFLE_RE.findall(other_text)),
        "k_loop_tgsm_writes": sum(not re.search(r"\bload\b", line) for line in tgsm_k_lines),
        "whole_fn_callees": whole_callees,
        "cyclic_scc_count": len(sccs),
        "k_loop_blocks": [lbl for lbl, _ in kblocks],
        "k_loop_callees": k_callees,
        "k_loop_unclassified_calls": k_unclass,
        "k_loop_imul32": len(imul_lines),
        "other_loops_imul32": len(other_imul_lines),
        "other_loops_callees": other_callees,
        "other_loops_unclassified_calls": other_unclass,
        "k_loop_tgsm_ops": len(tgsm_k_lines),
        "k_loop_constant_loads": len(re.findall(r"\bload\b.*addrspace\(2\)", k_text)),
        "other_loops_tgsm_ops": len(tgsm_other_lines),
        "k_loop_simd_shuffle_total": len(SHUFFLE_RE.findall(k_text)),
        "k_loop_simd_shuffle_i32": len(re.findall(r"@air\.simd_shuffle\.(?:u|s)\.i32", k_text)),
        "k_loop_simd_shuffle_f32": len(re.findall(r"@air\.simd_shuffle\.f32", k_text)),
        "k_loop_dev128_loads": len(re.findall(r"load\s+<4 x i32>,\s*.*addrspace\(1\)", k_text)),
        "k_loop_dev64_loads": len(re.findall(r"load\s+<2 x i32>,\s*.*addrspace\(1\)", k_text)),
        "k_loop_dev_loads_total": len(re.findall(r"\bload\b.*addrspace\(1\)", k_text)),
        "k_loop_fma_f32": len(re.findall(r"@air\.fma\.f32", k_text)),
        "k_loop_fma_v2f32": len(re.findall(r"@air\.fma\.v2f32", k_text)),
        "k_loop_fshl_i32": len(re.findall(r"@llvm\.fshl\.i32", k_text)),
        "k_loop_xor_i32": len(re.findall(r"=\s*xor\s+i32\b", k_text)),
        "k_loop_select_i32": len(re.findall(r"=\s*select\s+i1\b.*i32\b", k_text)),
        "imul_samples": (imul_lines + other_imul_lines)[:4],
    }


def audit_unit_ll(std: str, tag: str, ll_text: str) -> Tuple[Dict[str, Any], List[str]]:
    funcs = parse_functions(ll_text)
    actual_kernels = parse_kernel_entrypoints(ll_text)
    tgsm = static_tgsm(ll_text) if tag.startswith("laneq") else {}
    expected = EXPECTED_KERNELS[tag]
    failures: List[str] = []

    missing = sorted(expected - actual_kernels)
    extra = sorted(actual_kernels - expected)
    if missing:
        failures.append(f"{std}/{tag}: missing expected kernels {missing}")
    if extra:
        failures.append(f"{std}/{tag}: unexpected extra kernels {extra}")

    kernels: Dict[str, Any] = {}
    for fn in sorted(actual_kernels & expected):
        if fn not in funcs:
            failures.append(f"{std}/{tag}: kernel {fn} in !air.kernel has no define body")
            continue
        info = analyze_kernel(fn, funcs[fn], funcs, tgsm)
        kernels[fn] = info

        if info["allocas_whole_fn"] != 0:
            failures.append(f"{std}/{fn}: allocas={info['allocas_whole_fn']} (callees={info['whole_fn_callees']})")
        if fn in GEMM_LOOP_KERNELS and (info["cyclic_scc_count"] == 0 or not info["k_loop_blocks"]):
            failures.append(f"{std}/{fn}: K-loop cyclic SCC not detected")

        if fn in EXACT_LANEQ_SPEC:
            rows, strips, staged = EXACT_LANEQ_SPEC[fn]
            fused = "_w13_" in fn
            exp_d128 = 4 * rows
            exp_d64 = (2 if fused else 1) * strips
            peak_bytes = (16 * rows // strips + 15) & ~15
            budget = (128 if staged else 0) + (peak_bytes if fused else 0)
            info["static_tgsm_budget"] = budget
            if info["static_tgsm_bytes"] > budget:
                failures.append(f"{std}/{fn}: static TGSM {info['static_tgsm_bytes']} exceeds {budget} B")
            for key, expected in {
                "k_loop_simd_shuffle_total": 0, "other_loops_shuffles": 0,
                "k_loop_barriers": 0, "other_loops_barriers": 0,
                "barriers_whole_fn": int(staged) + int(fused),
                "k_loop_tgsm_writes": 0, "other_loops_tgsm_ops": 0,
                "k_loop_tgsm_ops": 16 * exp_d64 if staged else 0,
                "k_loop_constant_loads": (0 if staged else 16 * exp_d64) + (exp_d64 if tag == "laneq2p6" else 0),
                "k_loop_fma_v2f32": 16 * exp_d64 * rows,
                "k_loop_fma_f32": exp_d64 * rows if tag == "laneq2p6" else 0,
            }.items():
                if info[key] != expected:
                    failures.append(f"{std}/{fn}: {key}={info[key]} != {expected}")
            if info["k_loop_imul32"] != 0 or info["other_loops_imul32"] != 0:
                failures.append(
                    f"{std}/{fn}: loop_imul32={info['k_loop_imul32']}+{info['other_loops_imul32']} "
                    f"(callees={info['k_loop_callees']}) {info['imul_samples']}"
                )
            if info["k_loop_unclassified_calls"] or info["other_loops_unclassified_calls"]:
                failures.append(
                    f"{std}/{fn}: unclassified_calls={info['k_loop_unclassified_calls'] + info['other_loops_unclassified_calls']}"
                )
            if info["k_loop_dev128_loads"] != exp_d128:
                failures.append(f"{std}/{fn}: dev128={info['k_loop_dev128_loads']} != {exp_d128}")
            if info["k_loop_dev64_loads"] != exp_d64:
                failures.append(f"{std}/{fn}: dev64={info['k_loop_dev64_loads']} != {exp_d64}")
    return kernels, failures


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def cleanup_published_outputs(args: argparse.Namespace) -> None:
    """Fail closed: remove any stale stamp, JSON receipt, or metallib so retries cannot read stale artifacts."""
    if args.stamp is not None and args.stamp.exists():
        args.stamp.unlink()
    if args.out_json is not None and args.out_json.exists():
        args.out_json.unlink()
    if args.save_metallib_dir is not None:
        for std in STANDARDS:
            stale = args.save_metallib_dir / f"laneq_{std.replace('.', '')}.metallib"
            if stale.exists():
                stale.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile & verify Metal 3.2/4.0 AIR for LaneQ codecs.")
    ap.add_argument("--metal-dir", type=Path, default=Path(__file__).resolve().parent / "metal")
    ap.add_argument("--include-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--save-metallib-dir", type=Path, default=None)
    ap.add_argument("--stamp", type=Path, default=None)
    args = ap.parse_args()

    inc_dir = args.include_dir if args.include_dir is not None else args.metal_dir.parent
    try:
        metal_ver = run_cmd(["xcrun", "-sdk", "macosx", "metal", "--version"]).splitlines()[0]
        report: Dict[str, Any] = {
            "metal_compiler": metal_ver,
            "flags": ["-fmetal-math-mode=safe", "-O3", "-Wall", "-Wextra", "-Werror"],
            "standards": {},
            "all_invariants_passed": True,
            "failures": [],
        }

        with tempfile.TemporaryDirectory(prefix="laneq_air_") as td:
            tmp = Path(td)
            staged_libs: Dict[str, Path] = {}
            for std in STANDARDS:
                min_os = "-mmacosx-version-min=26.0" if std == "metal4.0" else "-mmacosx-version-min=15.0"
                std_entry: Dict[str, Any] = {"units": {}}
                air_paths: List[Path] = []
                for tag, fname in KERNEL_FILES:
                    src = args.metal_dir / fname
                    air = tmp / f"{tag}_{std}.air"
                    ll = tmp / f"{tag}_{std}.ll"
                    run_cmd([
                        "xcrun", "-sdk", "macosx", "metal",
                        f"-std={std}", min_os,
                        "-fmetal-math-mode=safe", "-O3", "-Wall", "-Wextra", "-Werror",
                        "-I", str(inc_dir),
                        "-c", str(src), "-o", str(air),
                    ])
                    run_cmd(["xcrun", "-sdk", "macosx", "metal-opt", "-O3", "-S", str(air), "-o", str(ll)])
                    air_sha = hashlib.sha256(air.read_bytes()).hexdigest()
                    air_paths.append(air)

                    kernels, unit_fails = audit_unit_ll(std, tag, ll.read_text())
                    if unit_fails:
                        report["all_invariants_passed"] = False
                        report["failures"].extend(unit_fails)
                    std_entry["units"][tag] = {
                        "source": fname,
                        "air_sha256": air_sha,
                        "kernels": kernels,
                    }

                lib_tmp = tmp / f"laneq_{std.replace('.', '')}.metallib"
                run_cmd(["xcrun", "-sdk", "macosx", "metallib", *[str(p) for p in air_paths], "-o", str(lib_tmp)])
                std_entry["metallib_sha256"] = hashlib.sha256(lib_tmp.read_bytes()).hexdigest()
                staged_libs[std] = lib_tmp
                report["standards"][std] = std_entry

            print(f"Metal compiler: {metal_ver}")
            for std in STANDARDS:
                print(f"\n=== {std} ===")
                print(f"{'Kernel':31s} {'alloca':>6s} {'IMUL':>5s} {'TGSM':>5s} {'shuf':>5s} {'dev128':>6s} {'dev64':>5s} {'fshl':>5s} {'fma':>5s}")
                for tag, _ in KERNEL_FILES:
                    for fn, info in report["standards"][std]["units"][tag]["kernels"].items():
                        fma = info["k_loop_fma_f32"] + info["k_loop_fma_v2f32"]
                        print(
                            f"{fn:31s} {info['allocas_whole_fn']:6d} {info['k_loop_imul32']:5d} "
                            f"{info['k_loop_tgsm_ops']:5d} {info['k_loop_simd_shuffle_total']:5d} "
                            f"{info['k_loop_dev128_loads']:6d} {info['k_loop_dev64_loads']:5d} "
                            f"{info['k_loop_fshl_i32']:5d} {fma:5d}"
                        )

            if not report["all_invariants_passed"]:
                cleanup_published_outputs(args)
                print("\nFAILURES:")
                for f in report["failures"]:
                    print("  -", f)
                return 1

            # All invariants passed across all standards: atomically publish metallibs, JSON receipt, and stamp.
            if args.save_metallib_dir is not None:
                for std, lib_tmp in staged_libs.items():
                    atomic_copy(lib_tmp, args.save_metallib_dir / lib_tmp.name)
            if args.out_json is not None:
                atomic_write_text(args.out_json, json.dumps(report, indent=2, allow_nan=False) + "\n")
            if args.stamp is not None:
                stamp_body = json.dumps(
                    {std: report["standards"][std]["metallib_sha256"] for std in STANDARDS},
                    indent=2,
                    allow_nan=False,
                ) + "\n"
                atomic_write_text(args.stamp, stamp_body)
    except Exception:
        cleanup_published_outputs(args)
        raise

    print("\nALL AIR INVARIANTS PASSED (exact !air.kernel set, 0 allocas, bounded static TGSM, "
          "no LaneQ loop IMUL/shuffle/barrier, exact LUT/FMA/dev128/dev64)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
