"""Audit upstream main / Arm D against the macOS base-branch test and Metal contract failures repaired by PR #8."""
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

PR8_REPAIR_SPECS = (
    {
        "id": "tfq5_splitk_backport",
        "name": "TFQ5 Split-K heuristic test (tfq5_metal.zig)",
        "origin": "upstream backport 447244190",
        "suite": "test",
        "patterns": ("pickSplitK", "tfq5_metal.zig"),
    },
    {
        "id": "qwen27_phase_trace_backport",
        "name": "Qwen27 retained-taps phase_trace re-export (residency_recording_metal.zig)",
        "origin": "upstream backport 2454e7d75",
        "suite": "test",
        "patterns": ("residency_recording_metal.zig", "phase_trace"),
    },
    {
        "id": "uocr_zeroes",
        "name": "uocr serve std.mem.zeroes non-nullable pointers (uocr/serve.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "patterns": ("uocr/serve.zig", "cannot zero initialize"),
    },
    {
        "id": "bf16_round_lfm3_shims",
        "name": "tensorfold bf16_round re-export & LFM3 shims (tensorfold.zig / metal_targets.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "patterns": ("no member named 'bf16_round'", "addLfm3Shims", "metal_runtime_inventory.zig:"),
    },
    {
        "id": "pair_error_log",
        "name": "PairPeerSilent expected error logs in test builds (pair.zig / pair_rows.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "patterns": ("PairPeerSilent", "pair_rows.zig", "pair.zig"),
    },
    {
        "id": "inkling2_caps_qwen27_budget",
        "name": "Inkling2 capabilities test & Qwen27 budget admission (inkling2_capabilities_test.zig / qwen27_reserve.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "patterns": ("inkling2_capabilities_test.zig", "qwen27_reserve.zig"),
    },
    {
        "id": "inkling2_prompt_baseline",
        "name": "Inkling2 frozen prompt-attention baseline thread qualifiers (inkling2_prompt_attention_main.metal.txt)",
        "origin": "fork-only PR #8",
        "suite": "contract",
        "patterns": ("ink_prompt_rh", "ink_fold", "reference type must have explicit address space qualifier"),
    },
    {
        "id": "contract_harness_lifetime_and_u11",
        "name": "Metal contract suite lifetimes, HeadT622 struct, InkConvDynSeg prepare(), and u11 overflow",
        "origin": "fork-only PR #8",
        "suite": "contract",
        "patterns": (
            "metal_q27",
            "q27_qk_reference",
            "metal_inkling2_glue",
            "metal_inkling2_depth",
            "integer overflow",
            "SIGSEGV",
        ),
    },
)


def _sanitize_text(text: str) -> str:
    return re.sub(r"/(?:Users|home)/[^/\s'\"]+", "<home>", text).strip()


def classify_pr8_upstream_gates(
    *,
    test_exit: Optional[int],
    test_output: str,
    contract_exit: Optional[int],
    contract_output: str,
    worktree_dir: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Classify upstream zig build test and tf-kernel-contract logs against PR #8's macOS repairs."""
    results: List[Dict[str, str]] = []
    for spec in PR8_REPAIR_SPECS:
        is_test = spec["suite"] == "test"
        rc = test_exit if is_test else contract_exit
        log = test_output if is_test else contract_output
        matched_lines = [
            ln.strip()
            for ln in log.splitlines()
            if not ln.lstrip().startswith("failed command:") and any(pat in ln for pat in spec["patterns"])
        ]
        if rc is None:
            status = "not_run"
            evidence = "gate skipped"
        elif matched_lines:
            status = "still_fails_upstream"
            evidence = _sanitize_text(matched_lines[0][:180])
        elif rc == 0:
            status = "fixed_upstream"
            evidence = "gate exited 0 with no matching failure"
        else:
            status = "unreached_due_to_earlier_failure"
            evidence = f"gate exited {rc} without reaching this signature"
            if spec["id"] == "inkling2_prompt_baseline" and worktree_dir is not None:
                base_file = worktree_dir / "zig/tests/contract/baselines/inkling2_prompt_attention_main.metal.txt"
                if base_file.is_file():
                    txt = base_file.read_text(encoding="utf-8", errors="replace")
                    if "const InkPromptSeg&" in txt or "ink_fold(float&" in txt:
                        status = "still_present_in_source"
                        evidence = "contract aborted earlier; baseline still omits `thread` qualifiers"
        results.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "origin": spec["origin"],
                "suite": spec["suite"],
                "status": status,
                "evidence": evidence,
            }
        )
    return results


def _run_bounded(cmd: Sequence[str], cwd: Path, timeout_s: float) -> Tuple[int, str]:
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return int(proc.returncode), out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            out, _ = proc.communicate(timeout=5.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
        return 124, out + f"\nERROR: timed out after {timeout_s:.0f}s\n"


def run_upstream_pr8_audit(
    worktree_dir: Path,
    upstream_sha: str,
    zig_bin: str,
    *,
    run_contract: bool = True,
    test_timeout_s: float = 900.0,
    contract_timeout_s: float = 7200.0,
) -> Dict[str, Any]:
    """Run base-branch zig build test and unfiltered tf-kernel-contract in Arm D's upstream worktree."""
    t_rc, t_out = _run_bounded([zig_bin, "build", "test", "-Dcpu=apple_m1"], worktree_dir, test_timeout_s)
    c_rc: Optional[int] = None
    c_out = ""
    summary_line = ""
    if run_contract:
        b_rc, b_out = _run_bounded(
            [zig_bin, "build", "tf-rotary-sweep", "tf-kernel-contract", "-Dcpu=apple_m1"],
            worktree_dir,
            test_timeout_s,
        )
        if b_rc != 0:
            c_rc, c_out = b_rc, b_out
        else:
            with tempfile.TemporaryDirectory(prefix="tf-pr8-rotary-") as rdir:
                rot_path = Path(rdir) / "rotary.json"
                s_rc, s_out = _run_bounded(
                    [str(worktree_dir / "zig-out" / "bin" / "tf-rotary-sweep"), "--out", str(rot_path)],
                    worktree_dir,
                    test_timeout_s,
                )
                if s_rc != 0:
                    c_rc, c_out = s_rc, s_out
                else:
                    c_rc, c_out = _run_bounded(
                        [
                            str(worktree_dir / "zig-out" / "bin" / "tf-kernel-contract"),
                            "--rotary-accuracy",
                            str(rot_path),
                        ],
                        worktree_dir,
                        contract_timeout_s,
                    )
        for ln in c_out.splitlines():
            if "SUMMARY " in ln:
                summary_line = ln.strip()
                break

    items = classify_pr8_upstream_gates(
        test_exit=t_rc,
        test_output=t_out,
        contract_exit=c_rc,
        contract_output=c_out,
        worktree_dir=worktree_dir,
    )
    return {
        "ran": True,
        "upstream_git_sha": upstream_sha,
        "zig_build_test": {
            "exit_code": t_rc,
            "tail": _sanitize_text("\n".join(t_out.splitlines()[-40:])),
        },
        "kernel_contract": {
            "ran": run_contract,
            "exit_code": c_rc,
            "summary_line": summary_line,
            "tail": _sanitize_text("\n".join(c_out.splitlines()[-40:])),
        },
        "pr8_items": items,
    }
