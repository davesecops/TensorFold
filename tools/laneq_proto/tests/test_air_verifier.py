#!/usr/bin/env python3
"""Positive + negative regression tests for verify_air.py and atomic Makefile gate.

Runs exclusively in temp copies — NEVER mutates tracked checkout files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import verify_air as va


def _run(cmd, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_ir_unit_mutations() -> None:
    """Fast IR-level positive + negative checks for direct mul, noinline helper mul, alloca, extra/missing kernel, missing loop."""
    ok_ll = """
define void @laneq2p6_w13_r1() {
entry:
  br label %loop
loop:
  %s = call float @air.fma.f32(float 0.0, float 1.0, float 2.0)
  %d = load <4 x i32>, ptr addrspace(1) null, align 16
  %g = load <2 x i32>, ptr addrspace(1) null, align 8
  br i1 true, label %loop, label %exit
exit:
  ret void
}
!air.kernel = !{!1}
!1 = !{void ()* @laneq2p6_w13_r1}
"""
    funcs = va.parse_functions(ok_ll)
    info = va.analyze_kernel("laneq2p6_w13_r1", funcs["laneq2p6_w13_r1"], funcs)
    if info["allocas_whole_fn"] != 0 or info["k_loop_imul32"] != 0 or info["k_loop_tgsm_ops"] != 0:
        raise RuntimeError(f"Expected clean IR pass, got {info}")

    # 1. Direct mul inside K-loop
    bad_mul = ok_ll.replace("br i1 true", "  %m = mul i32 3, 5\n  br i1 true")
    f_mul = va.parse_functions(bad_mul)
    if va.analyze_kernel("laneq2p6_w13_r1", f_mul["laneq2p6_w13_r1"], f_mul)["k_loop_imul32"] != 1:
        raise RuntimeError("Direct mul in K-loop not detected")

    # 2. noinline helper containing mul i32 called from K-loop
    bad_helper = ok_ll.replace(
        "br i1 true",
        "  %m = call i32 @sneaky_helper(i32 3)\n  br i1 true",
    ) + "\ndefine i32 @sneaky_helper(i32 %x) {\n  %r = mul i32 %x, 7\n  ret i32 %r\n}\n"
    f_hlp = va.parse_functions(bad_helper)
    hinfo = va.analyze_kernel("laneq2p6_w13_r1", f_hlp["laneq2p6_w13_r1"], f_hlp)
    if hinfo["k_loop_imul32"] != 1 or "sneaky_helper" not in hinfo["k_loop_callees"]:
        raise RuntimeError(f"noinline helper mul not detected: {hinfo}")

    # 3. Unclassified external call inside K-loop
    bad_ext = ok_ll.replace("br i1 true", "  %m = call i32 @mystery_ext(i32 3)\n  br i1 true")
    f_ext = va.parse_functions(bad_ext)
    if "mystery_ext" not in va.analyze_kernel("laneq2p6_w13_r1", f_ext["laneq2p6_w13_r1"], f_ext)["k_loop_unclassified_calls"]:
        raise RuntimeError("Unclassified external call in K-loop not detected")

    # 4. Stack alloca in noinline helper called from kernel
    bad_alloca = ok_ll.replace(
        "br label %loop",
        "  call void @alloc_helper()\n  br label %loop",
    ) + "\ndefine void @alloc_helper() {\n  %s = alloca i32\n  ret void\n}\n"
    f_al = va.parse_functions(bad_alloca)
    if va.analyze_kernel("laneq2p6_w13_r1", f_al["laneq2p6_w13_r1"], f_al)["allocas_whole_fn"] != 1:
        raise RuntimeError("Transitive alloca in helper not detected")

    # 5. Missing K-loop (no cyclic SCC)
    no_loop = """
define void @laneq2p6_w13_r1() {
entry:
  ret void
}
!air.kernel = !{!1}
!1 = !{void ()* @laneq2p6_w13_r1}
"""
    _, fails_nl = va.audit_unit_ll("metal4.0", "laneq2p6", no_loop)
    if not any("K-loop cyclic SCC not detected" in x for x in fails_nl):
        raise RuntimeError(f"Missing loop not rejected: {fails_nl}")

    # 6. Extra kernel & missing kernel via !air.kernel metadata
    extra_ll = ok_ll.replace("!air.kernel = !{!1}", "!air.kernel = !{!1, !2}") + "\n!2 = !{void ()* @rogue_kernel}\n"
    _, fails_ex = va.audit_unit_ll("metal4.0", "laneq2p6", extra_ll)
    if not any("unexpected extra kernels" in x and "rogue_kernel" in x for x in fails_ex):
        raise RuntimeError(f"Extra kernel not rejected: {fails_ex}")
    if not any("missing expected kernels" in x for x in fails_ex):
        raise RuntimeError(f"Missing kernel not rejected: {fails_ex}")

    # 7. Disallow K-loop barriers, shuffles and writes even in transitive helpers.
    for op, key in [
        ("call void @air.wg.barrier(i32 2, i32 1)", "k_loop_barriers"),
        ("%v = call i32 @air.simd_shuffle.u.i32(i32 0, i16 %idx)", "k_loop_simd_shuffle_total"),
        ("store i32 0, ptr addrspace(3) null", "k_loop_tgsm_writes"),
        ("%v = load i32, ptr addrspace(2) null", "k_loop_constant_loads"),
    ]:
        ll = ok_ll.replace("br i1 true", "call void @helper(i16 1)\n  br i1 true")
        ll += f"define void @helper(i16 %idx) {{\n  {op}\n  ret void\n}}\n"
        kernels, failures = va.audit_unit_ll("metal4.0", "laneq2p6", ll)
        if kernels["laneq2p6_w13_r1"][key] != 1 or not any(key + "=1" in x for x in failures):
            raise RuntimeError(f"Missed {key} in transitive helper: {failures}")

    # 8. Two distinct arrays count once each, including uses through helpers.
    ll = """@lut = internal addrspace(3) global [32 x i32] undef, align 4
@peak = internal addrspace(3) global [65 x float] undef, align 4
""" + ok_ll.replace("br label %loop", "call void @init()\n  br label %loop")
    ll += """define void @init() {
  store i32 0, ptr addrspace(3) @lut
  store i32 0, ptr addrspace(3) @lut
  store float 0.0, ptr addrspace(3) @peak
  ret void
}
"""
    kernels, failures = va.audit_unit_ll("metal3.2", "laneq2p6", ll)
    if kernels["laneq2p6_w13_r1"]["static_tgsm_bytes"] != 400 or not any("static TGSM" in x for x in failures):
        raise RuntimeError(f"Failed to bound static TGSM: {failures}")
    for bad, message in [
        (ll.replace("!{!1}", "!{!1, !1}"), "Duplicate !air.kernel"),
        (ll.replace("[32 x i32]", "[32 x i64]"), "Unsupported static TGSM"),
    ]:
        try:
            va.audit_unit_ll("metal3.2", "laneq2p6", bad)
        except RuntimeError as exc:
            if message not in str(exc):
                raise
        else:
            raise RuntimeError(f"Expected {message}")


def test_real_metal_negative_and_atomic_makefile() -> None:
    """End-to-end xcrun metal + verify_air.py + Makefile atomic gate tests in a temp copy."""
    with tempfile.TemporaryDirectory(prefix="laneq_air_gate_") as td:
        tmp = Path(td)
        # Copy full minimal project files needed by Makefile + verify_air.py
        for fname in [
            "Makefile", "verify_air.py", "laneq_abi.h", "laneq_codec.h",
            "laneq_common.c", "laneq2p6.c", "laneq3p0.c", "laneq_oracles.c", "laneq_fidelity_eval.c",
        ]:
            shutil.copy2(ROOT / fname, tmp / fname)
        shutil.copytree(ROOT / "metal", tmp / "metal")

        # 1. Real xcrun metal noinline helper containing mul i32 inside K-loop MUST fail!
        lq30_path = tmp / "metal" / "laneq_apple9.h"
        orig_lq30 = lq30_path.read_text()
        helper_src = "__attribute__((noinline, unused)) static uint sneaky_imul(uint x, uint y) { return x * y; }\n"
        mut_lq30 = orig_lq30.replace("#define LQ_UNROLL", helper_src + "#define LQ_UNROLL", 1).replace(
            "hi[m] = mat.q_hi_sgn[i];",
            "hi[m] = sneaky_imul(mat.q_hi_sgn[i], a.K | 1u);",
            1,
        )
        lq30_path.write_text(mut_lq30)

        # First `make air` MUST fail and publish NEITHER metallib nor stamp!
        r1 = _run(["make", "air"], tmp)
        if r1.returncode == 0 or "loop_imul32=" not in r1.stdout:
            raise RuntimeError(f"noinline helper IMUL32 was NOT rejected!\n{r1.stdout}\n{r1.stderr}")
        if (tmp / "build" / "laneq_metal32.metallib").exists() or (tmp / "build" / "laneq_metal40.metallib").exists():
            raise RuntimeError("Failed AIR check left metallib(s) behind on disk!")
        if (tmp / "build" / "air_verified.stamp").exists():
            raise RuntimeError("Failed AIR check left stamp behind on disk!")

        # Second unchanged `make air` MUST STILL FAIL (regression for [P2-1])!
        r2 = _run(["make", "air"], tmp)
        if r2.returncode == 0:
            raise RuntimeError("Second unchanged make air silently passed after failure!")

        # 2. Inject an extra [[kernel]] into laneq2p6_kernels.metal -> MUST fail!
        lq30_path.write_text(orig_lq30)
        lq26_path = tmp / "metal" / "laneq2p6_kernels.metal"
        orig_lq26 = lq26_path.read_text()
        lq26_path.write_text(
            orig_lq26 + "\n[[kernel]] void rogue_extra_kernel(device uint* p [[buffer(0)]]) { p[0] = 1u; }\n"
        )
        r_ex = _run(["make", "air"], tmp)
        if r_ex.returncode == 0 or "unexpected extra kernels" not in r_ex.stdout:
            raise RuntimeError(f"Extra [[kernel]] was NOT rejected!\n{r_ex.stdout}\n{r_ex.stderr}")

        # 3. Repair -> `make -j4 air` MUST pass and publish both metallibs + receipt + stamp!
        lq26_path.write_text(orig_lq26)
        jobs = "-j1" if os.environ.get("LANEQ_TEST_SERIAL") == "1" else "-j4"
        r_ok = _run(["make", jobs, "build/laneq_metal32.metallib", "build/laneq_metal40.metallib"], tmp)
        if r_ok.returncode != 0:
            raise RuntimeError(f"Repaired parallel make failed:\n{r_ok.stdout}\n{r_ok.stderr}")
        m32 = tmp / "build" / "laneq_metal32.metallib"
        m40 = tmp / "build" / "laneq_metal40.metallib"
        stamp = tmp / "build" / "air_verified.stamp"
        if not (m32.exists() and m40.exists() and stamp.exists()):
            raise RuntimeError("Missing expected metallibs/stamp after repaired make")
        # Confirm parallel make only invoked verify_air.py once
        if r_ok.stdout.count("ALL AIR INVARIANTS PASSED") != 1:
            raise RuntimeError(f"Expected single verify_air.py run under make -j4, got:\n{r_ok.stdout}")

        # 4. Touching laneq_abi.h MUST trigger Metal rebuild (regression for [P2-1])!
        old_mtime = stamp.stat().st_mtime
        time.sleep(1.1)
        os.utime(tmp / "laneq_abi.h", None)
        r_hdr = _run(["make", "build/laneq_metal32.metallib", "build/laneq_metal40.metallib"], tmp)
        if r_hdr.returncode != 0:
            raise RuntimeError(f"Rebuild after touching laneq_abi.h failed:\n{r_hdr.stdout}\n{r_hdr.stderr}")
        if stamp.stat().st_mtime <= old_mtime or "ALL AIR INVARIANTS PASSED" not in r_hdr.stdout:
            raise RuntimeError("Touching laneq_abi.h did NOT trigger Metal AIR rebuild!")

        # 5. Incremental compile failure after passing build MUST remove stale stamp, metallibs, AND build/air_verification.json!
        lq26_path.write_text(orig_lq26 + "\n#error forced_compile_failure\n")
        future = stamp.stat().st_mtime + 2.0
        os.utime(lq26_path, (future, future))
        r_fail = _run(["make", "air"], tmp)
        if r_fail.returncode == 0:
            raise RuntimeError("Forced compile error unexpectedly passed!")
        for stale in [m32, m40, stamp, tmp / "build" / "air_verification.json"]:
            if stale.exists():
                raise RuntimeError(f"Incremental compile failure left stale artifact on disk: {stale}")

        # 6. Repair, rebuild, then incremental invariant failure MUST also remove all 4 published artifacts!
        lq26_path.write_text(orig_lq26)
        r_ok2 = _run(["make", "air"], tmp)
        if r_ok2.returncode != 0 or not (tmp / "build" / "air_verification.json").exists():
            raise RuntimeError(f"Repair rebuild failed:\n{r_ok2.stdout}\n{r_ok2.stderr}")
        lq26_path.write_text(
            orig_lq26 + "\n[[kernel]] void rogue_extra_kernel2(device uint* p [[buffer(0)]]) { p[0] = 2u; }\n"
        )
        future2 = stamp.stat().st_mtime + 2.0
        os.utime(lq26_path, (future2, future2))
        r_inv = _run(["make", "air"], tmp)
        if r_inv.returncode == 0:
            raise RuntimeError("Incremental invariant failure unexpectedly passed!")
        for stale in [m32, m40, stamp, tmp / "build" / "air_verification.json"]:
            if stale.exists():
                raise RuntimeError(f"Incremental invariant failure left stale artifact on disk: {stale}")


def main() -> int:
    test_ir_unit_mutations()
    test_real_metal_negative_and_atomic_makefile()
    print("PASS: test_air_verifier (IR mutations, real noinline helper mul, extra kernel, atomic Makefile & header dep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
