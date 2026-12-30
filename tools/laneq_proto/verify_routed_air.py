"""Offline AIR checks on the exact runtime LaneQ sources, with no device or queue."""
from pathlib import Path
from tempfile import TemporaryDirectory

from verify_air import (EXACT_LANEQ_SPEC, analyze_kernel, check_decode, parse_functions,
                        parse_kernel_entrypoints, run_cmd, static_tgsm)


def check(folder: Path, std: str, target: str, v2: bool) -> None:
    root = Path(__file__).resolve().parents[2] / "zig/kernels/metal/deepseek_v41"
    src, air, ll = (folder / f"routed.{ext}" for ext in ("metal", "air", "ll"))
    prefix = "tf_dsv41_lq26" if v2 else "tf_dsv41_lq3"
    codec = "laneq2p6" if v2 else "laneq3p0"
    src.write_text(("#define TF_LQ26 1\n" if v2 else "") +
                   (root / "laneq_routed.h").read_text() + (root / "laneq3p0_routed.metal").read_text())
    run_cmd(["xcrun", "-sdk", "macosx", "metal", f"-std=metal{std}", f"-mmacosx-version-min={target}",
             "-fmetal-math-mode=safe", "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(src), "-o", str(air)])
    run_cmd(["xcrun", "-sdk", "macosx", "metal-opt", "-O2", "-S", str(air), "-o", str(ll)])
    text = ll.read_text()
    funcs = parse_functions(text)
    tgsm = static_tgsm(text.replace('%"struct.metal::_atomic"] zeroinitializer', 'i32] undef'))
    decode = {k.replace(codec, prefix): spec for k, spec in EXACT_LANEQ_SPEC.items() if k.startswith(codec)}
    expected = set(decode) | {prefix + "_prefill_" + op + "_mma" for op in ("w13", "w2")}
    expected.add("tf_dsv41_lq3_plan")
    if not v2:
        expected.add(prefix + "_k_h128_bf16")
    if parse_kernel_entrypoints(text) != expected:
        raise RuntimeError(f"invalid kernel set: {parse_kernel_entrypoints(text) ^ expected}")
    for name in sorted(expected):
        info = analyze_kernel(name, funcs[name], funcs, tgsm)
        bad = []
        if info["allocas_whole_fn"]:
            bad.append("alloca in kernel or callee")
        if name in decode:
            check_decode(std, codec, name, info, decode[name], bad)
        print(std, name, "TG", info["static_tgsm_bytes"], bad or "OK")
        if bad:
            raise RuntimeError(f"{name}: {bad}")


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        for language, os_version in (("3.2", "15.0"), ("4.0", "26.0")):
            for is_v2 in (False, True):
                check(Path(scratch), language, os_version, is_v2)
