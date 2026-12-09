"""Audit upstream main / Arm D against the macOS base-branch test and Metal contract failures repaired by PR #8."""
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .runtime import run_bounded, sanitize_text

_BLOCK_START_RE = re.compile(
    r"^(?:"
    r"[^\s].*?:\d+(?::\d+)?: error:"
    r"|\d+/\d+\s+.*\bFAIL\b"
    r"|FAIL\b"
    r"|thread \d+ panic:"
    r"|Segmentation fault"
    r"|SIGSEGV"
    r"|error:"
    r")"
)
_NOISE_PREFIXES = ("failed command:", "PASS ")
_SUITE_SKIP_SUMMARY_RE = re.compile(r"Build Summary:[^\n]*\b[1-9]\d*\s+skipped\b", re.IGNORECASE)
_LINE_SKIP_RE = re.compile(r"(?:^\s*SKIP\b|\bskipped\b)", re.IGNORECASE)
_COUNT_SKIP_RE = re.compile(r"\b\d+\s+skipped\b", re.IGNORECASE)
_CONTRACT_STEP_SKIP_RE = re.compile(
    r"(?:^\s*SKIP\s+['\"]?tf-kernel-contract['\"]?(?![A-Za-z0-9_.-])|"
    r"(?:^|\bstep\s+)['\"]?tf-kernel-contract['\"]?[^:\n]*\bskipped\b)",
    re.IGNORECASE,
)
_GENERIC_SKIP_CONTEXTS = frozenset({"build.zig", "tensorfold.zig"})

# Each rule is (context_patterns, diagnostic_patterns); BOTH must match within the same diagnostic block.
PR8_REPAIR_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "tfq5_splitk_backport",
        "name": "TFQ5 Split-K heuristic test (tfq5_metal.zig)",
        "origin": "upstream backport 447244190",
        "suite": "test",
        "rules": (
            (("tfq5_metal.zig",), ("pickSplitK", "TestExpectedEqual")),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "qwen27_phase_trace_backport",
        "name": "Qwen27 retained-taps phase_trace re-export (residency_recording_metal.zig)",
        "origin": "upstream backport 2454e7d75",
        "suite": "test",
        "rules": (
            (
                ("residency_recording_metal.zig",),
                ("no member named 'phase_trace'", "has no member named 'phase_trace'", "undeclared identifier 'phase_trace'"),
            ),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "uocr_zeroes",
        "name": "uocr serve std.mem.zeroes non-nullable pointers (uocr/serve.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "rules": (
            (("uocr/serve.zig",), ("cannot zero initialize", "non-nullable pointer", "std.mem.zeroes")),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "bf16_round_lfm3_shims",
        "name": "tensorfold bf16_round re-export & LFM3 shims (tensorfold.zig / metal_targets.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "rules": (
            (
                ("tensorfold.zig", "metal_runtime_inventory.zig"),
                ("no member named 'bf16_round'", "has no member named 'bf16_round'"),
            ),
            (
                ("metal_targets.zig", "metal_prompt_sources.zig", "build.zig"),
                ("addLfm3Shims", "duplicate module"),
            ),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "pair_error_log",
        "name": "PairPeerSilent expected error logs in test builds (pair.zig / pair_rows.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "rules": (
            (
                ("pair.zig", "pair_rows.zig", "pair rank", "test.pair"),
                ("PairPeerSilent", "peer's beat stopped", "logged error"),
            ),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "inkling2_caps_qwen27_budget",
        "name": "Inkling2 capabilities test & Qwen27 budget admission (inkling2_capabilities_test.zig / qwen27_reserve.zig)",
        "origin": "fork-only PR #8",
        "suite": "test",
        "rules": (
            (
                ("inkling2_capabilities_test.zig", "inkling2_loop"),
                ("TestExpectedEqual", "expected 1, found 3", "formats.len"),
            ),
            (
                ("qwen27_reserve.zig", "qwen27_reserve"),
                ("TestExpectedError", "TestExpectedEqual", "Unsupported"),
            ),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "inkling2_prompt_baseline",
        "name": "Inkling2 frozen prompt-attention baseline thread qualifiers (inkling2_prompt_attention_main.metal.txt)",
        "origin": "fork-only PR #8",
        "suite": "contract",
        "rules": (
            (
                ("ink_prompt_rh", "ink_fold", "InkPromptSeg", "inkling2_prompt_attention"),
                ("reference type must have explicit address space qualifier", "address space qualifier"),
            ),
        ),
        "require_failure_marker": True,
    },
    {
        "id": "contract_harness_lifetime_and_u11",
        "name": "Metal contract suite lifetimes, HeadT622 struct, InkConvDynSeg prepare(), and u11 overflow",
        "origin": "fork-only PR #8",
        "suite": "contract",
        "rules": (
            (
                (
                    "metal_q27.zig",
                    "metal_q27_columns.zig",
                    "q27_qk_reference.zig",
                    "metal_inkling2_glue.zig",
                    "metal_inkling2_depth.zig",
                    "metal_lfm3_attention_sums.zig",
                    "Head_t622",
                    "HeadT622",
                    "InkConvDynSeg",
                ),
                ("integer overflow", "Segmentation fault", "SIGSEGV", "u11", "conv_dynamic_segs", "vtable", "no field named"),
            ),
        ),
        "require_failure_marker": True,
    },
)

_FAILURE_MARKERS = ("error:", "FAIL", "panic:", "Segmentation fault", "SIGSEGV", "TestExpected")


def split_diagnostic_blocks(log: str) -> List[str]:
    """Group compiler/test/Metal log lines into coherent diagnostic blocks while stripping command/PASS noise."""
    blocks: List[List[str]] = []
    cur: List[str] = []
    for raw_line in log.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        if raw_line.lstrip().startswith(_NOISE_PREFIXES):
            if cur:
                blocks.append(cur)
                cur = []
            continue
        if _BLOCK_START_RE.match(raw_line):
            # Keep trailing `error: LibraryLoad` attached only as its own standalone summary if not a continuation.
            if cur:
                blocks.append(cur)
            cur = [raw_line]
        elif cur:
            cur.append(raw_line)
        else:
            cur = [raw_line]
    if cur:
        blocks.append(cur)
    return ["\n".join(b) for b in blocks]


def first_relevant_diagnostic(log: str) -> str:
    """Return the first sanitized non-noise diagnostic header line from a failing gate log."""
    for block in split_diagnostic_blocks(log):
        first_line = block.splitlines()[0].strip()
        if any(m in block for m in _FAILURE_MARKERS):
            return sanitize_text(first_line[:220])
    for raw in log.splitlines():
        s = raw.strip()
        if s and not s.startswith(_NOISE_PREFIXES):
            return sanitize_text(s[:220])
    return ""


def _block_matches_spec(block: str, spec: Dict[str, Any]) -> bool:
    """Return True iff one diagnostic block satisfies both context and diagnostic anchors for spec."""
    if spec.get("require_failure_marker", True) and not any(m in block for m in _FAILURE_MARKERS):
        return False
    for ctx_pats, diag_pats in spec["rules"]:
        if any(c in block for c in ctx_pats) and any(d in block for d in diag_pats):
            return True
    return False


def extract_suite_skip_summary(log: str) -> str:
    """Return any gate-level Build Summary line reporting non-zero skipped steps (never attributed to named repairs)."""
    for raw in log.splitlines():
        if _SUITE_SKIP_SUMMARY_RE.search(raw):
            return sanitize_text(raw.strip()[:220])
    return ""


def _ident_matches_line(ident: str, line: str) -> bool:
    """Match a repair/file/symbol identifier on token/path boundaries so repair.zig cannot match pair.zig."""
    return re.search(rf"(?<![A-Za-z0-9_-]){re.escape(ident)}(?![A-Za-z0-9_.-])", line) is not None


def _match_named_skip(log: str, spec: Dict[str, Any]) -> Optional[str]:
    """Return a skip line only when it explicitly identifies this repair or a build step demonstrably covering it."""
    identifiers = {spec["id"]}
    for ctx_pats, _ in spec["rules"]:
        identifiers.update(c for c in ctx_pats if c not in _GENERIC_SKIP_CONTEXTS)
    for raw in log.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(("Build Summary:", "PASS ", "failed command:")):
            continue
        if _BLOCK_START_RE.match(raw) or any(m in stripped for m in _FAILURE_MARKERS):
            continue
        if not _LINE_SKIP_RE.search(stripped) or _COUNT_SKIP_RE.search(stripped):
            continue
        if spec["suite"] == "contract" and _CONTRACT_STEP_SKIP_RE.search(stripped):
            return sanitize_text(stripped[:220])
        if any(_ident_matches_line(ident, stripped) for ident in identifiers):
            return sanitize_text(stripped[:220])
    return None


def _format_block_evidence(block: str) -> str:
    """Collapse a matched multi-line diagnostic block into a concise single-line sanitized snippet."""
    parts = [ln.strip() for ln in block.splitlines()[:3] if ln.strip()]
    return sanitize_text(" | ".join(parts)[:220])


def classify_pr8_upstream_gates(
    *,
    test_exit: Optional[int],
    test_output: str,
    contract_exit: Optional[int],
    contract_output: str,
    worktree_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Classify upstream zig build test and tf-kernel-contract logs against PR #8's macOS repairs."""
    test_blocks = split_diagnostic_blocks(test_output)
    contract_blocks = split_diagnostic_blocks(contract_output)
    test_first = first_relevant_diagnostic(test_output)
    contract_first = first_relevant_diagnostic(contract_output)

    results: List[Dict[str, Any]] = []
    for spec in PR8_REPAIR_SPECS:
        is_test = spec["suite"] == "test"
        rc = test_exit if is_test else contract_exit
        log = test_output if is_test else contract_output
        blocks = test_blocks if is_test else contract_blocks
        first_diag = test_first if is_test else contract_first
        matched_blocks = [b for b in blocks if _block_matches_spec(b, spec)]

        if rc is None:
            status = "not_run"
            evidence = "gate skipped"
        elif rc == 0:
            status = "fixed_upstream"
            evidence = "gate exited 0 with no matching failure"
        elif matched_blocks:
            status = "still_fails_upstream"
            evidence = _format_block_evidence(matched_blocks[0])
        elif spec["id"] == "inkling2_prompt_baseline" and worktree_dir is not None and (
            (worktree_dir / "zig/tests/contract/baselines/inkling2_prompt_attention_main.metal.txt").is_file()
            and any(
                tok
                in (worktree_dir / "zig/tests/contract/baselines/inkling2_prompt_attention_main.metal.txt").read_text(
                    encoding="utf-8", errors="replace"
                )
                for tok in ("const InkPromptSeg&", "ink_fold(float&")
            )
        ):
            status = "still_present_in_source"
            evidence = "contract failed elsewhere; baseline source still omits `thread` qualifiers"
        elif (skip_ev := _match_named_skip(log, spec)) is not None:
            status = "skipped_due_to_earlier_failure"
            evidence = f"gate exited {rc}; named skip: {skip_ev}"
        else:
            status = "undetermined"
            evidence = f"gate exited {rc}; no anchored signature matched" + (
                f" (observed: {first_diag})" if first_diag else ""
            )

        results.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "origin": spec["origin"],
                "suite": spec["suite"],
                "gate_exit_code": rc,
                "status": status,
                "evidence": evidence,
            }
        )
    return results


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
    t_rc, t_out = run_bounded([zig_bin, "build", "test", "-Dcpu=apple_m1"], worktree_dir, test_timeout_s)
    c_rc: Optional[int] = None
    c_out = ""
    summary_line = ""
    if run_contract:
        b_rc, b_out = run_bounded(
            [zig_bin, "build", "tf-rotary-sweep", "tf-kernel-contract", "-Dcpu=apple_m1"],
            worktree_dir,
            test_timeout_s,
        )
        if b_rc != 0:
            c_rc, c_out = b_rc, b_out
        else:
            with tempfile.TemporaryDirectory(prefix="tf-pr8-rotary-") as rdir:
                rot_path = Path(rdir) / "rotary.json"
                s_rc, s_out = run_bounded(
                    [str(worktree_dir / "zig-out" / "bin" / "tf-rotary-sweep"), "--out", str(rot_path)],
                    worktree_dir,
                    test_timeout_s,
                )
                if s_rc != 0:
                    c_rc, c_out = s_rc, s_out
                else:
                    c_rc, c_out = run_bounded(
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
                summary_line = sanitize_text(ln.strip())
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
            "first_diagnostic": first_relevant_diagnostic(t_out) if t_rc != 0 else "",
            "suite_skip_summary": extract_suite_skip_summary(t_out),
            "tail": sanitize_text("\n".join(t_out.splitlines()[-40:])),
        },
        "kernel_contract": {
            "ran": run_contract,
            "exit_code": c_rc,
            "summary_line": summary_line,
            "first_diagnostic": first_relevant_diagnostic(c_out) if (c_rc is not None and c_rc != 0) else "",
            "suite_skip_summary": extract_suite_skip_summary(c_out) if c_rc is not None else "",
            "tail": sanitize_text("\n".join(c_out.splitlines()[-40:])),
        },
        "pr8_items": items,
    }
