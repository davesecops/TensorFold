"""Robust statistics, baseline deltas, Markdown report rendering, and re-exported canonical parity gates."""
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from .matrix import ARM_ORDER
from .parity import evaluate_parity_gates, first_token_diff, validate_receipt

__all__ = [
    "aggregate_metrics",
    "evaluate_parity_gates",
    "first_token_diff",
    "render_markdown_report",
    "summarize_series",
    "validate_receipt",
]


def _quantile(sorted_vals: Sequence[float], p: float) -> float:
    """Compute linear-interpolated quantile for non-empty sorted values."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * p
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_series(values: Sequence[Optional[float]]) -> Optional[Dict[str, float]]:
    """Return median, Q1, Q3, IQR, min, and max for finite numeric values, or None if empty."""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return None
    q1 = _quantile(clean, 0.25)
    med = _quantile(clean, 0.50)
    q3 = _quantile(clean, 0.75)
    return {
        "n": len(clean),
        "median": round(med, 6),
        "q1": round(q1, 6),
        "q3": round(q3, 6),
        "iqr": round(q3 - q1, 6),
        "min": round(clean[0], 6),
        "max": round(clean[-1], 6),
    }


def _safe_div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or float(den) <= 0.0:
        return None
    return float(num) / float(den)


def _compute_delta(arm_med: Optional[float], ref_med: Optional[float]) -> Optional[Dict[str, Optional[float]]]:
    if arm_med is None or ref_med is None:
        return None
    delta = arm_med - ref_med
    pct = (delta / ref_med * 100.0) if ref_med > 0.0 else None
    ratio = (arm_med / ref_med) if ref_med > 0.0 else None
    return {
        "delta": round(delta, 6),
        "pct": round(pct, 4) if pct is not None else None,
        "ratio": round(ratio, 6) if ratio is not None else None,
    }


def aggregate_metrics(trials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate measured (non-warmup) trials by cell and arm with medians, IQR, min-max, and baseline deltas."""
    measured = [t for t in trials if not t.get("warmup", False) and t.get("ok", False)]
    by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in measured:
        by_cell[str(t["cell_id"])].append(t)

    summary: Dict[str, Any] = {}
    for cell_id, c_trials in sorted(by_cell.items()):
        first = c_trials[0]
        by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for t in c_trials:
            by_arm[str(t["arm"])].append(t)

        arms_out: Dict[str, Any] = {}
        for arm in list(ARM_ORDER) + sorted(set(by_arm.keys()) - set(ARM_ORDER)):
            a_trials = by_arm.get(arm)
            if not a_trials:
                continue
            acc_rates = [_safe_div(t.get("drafts_accepted"), t.get("drafts_proposed")) for t in a_trials]
            tok_per_rnd = [_safe_div(t.get("completion_tokens"), t.get("rounds")) for t in a_trials]
            draft_per_rnd = [_safe_div(t.get("draft_ms"), t.get("rounds")) for t in a_trials]
            verify_per_rnd = [_safe_div(t.get("verify_ms"), t.get("rounds")) for t in a_trials]
            ingest_per_rnd = [_safe_div(t.get("ingest_ms"), t.get("rounds")) for t in a_trials]
            arms_out[arm] = {
                "n_trials": len(a_trials),
                "tok_per_sec": summarize_series([t.get("tok_per_sec") for t in a_trials]),
                "e2e_tok_per_sec": summarize_series([t.get("e2e_tok_per_sec") for t in a_trials]),
                "acceptance_rate": summarize_series(acc_rates),
                "tokens_per_round": summarize_series(tok_per_rnd),
                "draft_ms_per_round": summarize_series(draft_per_rnd),
                "verify_ms_per_round": summarize_series(verify_per_rnd),
                "ingest_ms_per_round": summarize_series(ingest_per_rnd),
                "prefill_ms": summarize_series([t.get("prefill_ms") for t in a_trials]),
                "decode_ms": summarize_series([t.get("decode_ms") for t in a_trials]),
                "wall_ms": summarize_series([t.get("wall_ms") for t in a_trials]),
                "total_drafts_accepted": sum(int(t.get("drafts_accepted") or 0) for t in a_trials),
                "total_drafts_proposed": sum(int(t.get("drafts_proposed") or 0) for t in a_trials),
                "deltas": {},
            }

        target_arm = arms_out.get("target-only")
        argmax_arm = arms_out.get("fork-argmax")
        for arm, stats in arms_out.items():
            arm_e2e = (stats["e2e_tok_per_sec"] or {}).get("median")
            arm_dec = (stats["tok_per_sec"] or {}).get("median")
            deltas: Dict[str, Any] = {}
            for ref_key, ref_obj in (("vs_target_only", target_arm), ("vs_fork_argmax", argmax_arm)):
                if ref_obj is None:
                    continue
                ref_e2e = (ref_obj["e2e_tok_per_sec"] or {}).get("median")
                ref_dec = (ref_obj["tok_per_sec"] or {}).get("median")
                e2e_d = _compute_delta(arm_e2e, ref_e2e)
                dec_d = _compute_delta(arm_dec, ref_dec)
                deltas[ref_key] = {
                    "e2e_tok_per_sec_delta": e2e_d["delta"] if e2e_d else None,
                    "e2e_tok_per_sec_pct": e2e_d["pct"] if e2e_d else None,
                    "e2e_tok_per_sec_ratio": e2e_d["ratio"] if e2e_d else None,
                    "decode_tok_per_sec_delta": dec_d["delta"] if dec_d else None,
                    "decode_tok_per_sec_pct": dec_d["pct"] if dec_d else None,
                    "decode_tok_per_sec_ratio": dec_d["ratio"] if dec_d else None,
                }
            stats["deltas"] = deltas

        summary[cell_id] = {
            "prompt_id": first["prompt_id"],
            "temperature": float(first["temperature"]),
            "top_p": float(first.get("top_p", 1.0)),
            "top_k": int(first.get("top_k", 0)),
            "min_p": float(first.get("min_p", 0.0)),
            "conf_thresh": float(first.get("conf_thresh", 0.0)),
            "arms": arms_out,
        }
    return summary


def _fmt_stat(stat: Optional[Dict[str, float]], digits: int = 2, pct: bool = False) -> str:
    if not stat:
        return "—"
    scale = 100.0 if pct else 1.0
    unit = "%" if pct else ""
    return (
        f"{stat['median'] * scale:.{digits}f}{unit} "
        f"(IQR {stat['iqr'] * scale:.{digits}f}, {stat['min'] * scale:.{digits}f}–{stat['max'] * scale:.{digits}f})"
    )


def _fmt_delta(delta_obj: Optional[Dict[str, Optional[float]]]) -> str:
    if not delta_obj or delta_obj.get("e2e_tok_per_sec_delta") is None:
        return "—"
    d = delta_obj["e2e_tok_per_sec_delta"]
    p = delta_obj.get("e2e_tok_per_sec_pct")
    if p is None:
        return f"{d:+.2f} tok/s"
    return f"{d:+.2f} tok/s ({p:+.1f}%)"


def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Render a complete reviewer-auditable Markdown summary from a structured sweep JSON payload."""
    prov = payload.get("provenance") or {}
    parity = payload.get("parity") or {}
    summary = payload.get("summary") or {}
    prompts = payload.get("prompts") or []
    pr8 = payload.get("upstream_pr8_gates") or {}

    lines: List[str] = [
        "# 4-Arm Ergo-dspark Temperature-Sweep Report",
        "",
        "## Provenance",
        "",
        f"- **Fork git SHA:** `{prov.get('fork_git_sha', 'unknown')}` (dirty={prov.get('fork_git_dirty', False)})",
        f"- **Upstream Arm D git SHA:** `{prov.get('upstream_git_sha', 'unknown')}` (ref=`{prov.get('upstream_ref', 'unknown')}`)",
        f"- **Metal 3.1 SIMD fallback (`--force-simd`):** `{prov.get('force_simd', False)}`",
        f"- **CLI flags:** `{' '.join(str(x) for x in prov.get('cli_args', []))}`",
        f"- **Exclusive accelerator lock:** `{prov.get('lock', {})}`",
    ]
    if prov.get("upstream_local_patches"):
        lines.append("- **Upstream isolated local patches (never pushed):**")
        for lp in prov["upstream_local_patches"]:
            lines.append(f"  - `{lp.get('name')}` on `{lp.get('file')}` (diff sha256=`{lp.get('diff_sha256')}`)")
    binaries = prov.get("binaries") or {}
    if binaries:
        lines.append("- **Binary SHA-256 digests:**")
        for k, v in sorted(binaries.items()):
            lines.append(f"  - `{k}`: `{v}`")
    ckpts = prov.get("checkpoints") or {}
    if ckpts:
        lines.append("- **Checkpoint digests:**")
        any_reduced = False
        for k, v in sorted(ckpts.items()):
            if isinstance(v, dict):
                auth = v.get("authoritative", True)
                mode = v.get("digest_mode", "full_sha256")
                if not auth:
                    any_reduced = True
                lines.append(
                    f"  - `{k}`: manifest=`{v.get('manifest_sha256')}` mode=`{mode}` "
                    f"authoritative=`{auth}` files={v.get('file_count')} bytes={v.get('total_bytes')}"
                )
            else:
                lines.append(f"  - `{k}`: `{v}`")
        if any_reduced or prov.get("checkpoint_digest_authoritative") is False:
            lines.append(
                "- **WARNING (reduced checkpoint provenance):** `--fast-checkpoint-fingerprint` sampled head/tail "
                "bytes only; interior weight bytes were NOT fully hashed."
            )
    if prov.get("host_before"):
        lines.append(f"- **Host (before):** `{prov['host_before']}`")
    if prov.get("host_after"):
        lines.append(f"- **Host (after):** `{prov['host_after']}`")

    scope = parity.get("scope", "unknown")
    full_ok = bool(parity.get("passed")) and bool(parity.get("full_4arm_qualified", scope == "full_4arm"))
    if not parity.get("passed"):
        verdict = "FAIL"
    elif full_ok:
        verdict = "PASS (full default 4-arm sweep)"
    else:
        verdict = "PASS (scoped 4-arm subset — not a full default sweep)"
    fork_verdict = "PASS" if parity.get("fork_3arm_passed") else "FAIL"
    exp_n = parity.get("expected_measured_trials", parity.get("measured_trials", 0))
    lines.extend(
        [
            "",
            "## Parity & Negative-Control Gates",
            "",
            f"- **Overall 4-arm verdict:** **{verdict}** (scope=`{scope}`, full_4arm_qualified=`{full_ok}`, "
            f"Fork 3-arm verdict: **{fork_verdict}**, "
            f"{parity.get('measured_trials', 0)}/{exp_n} measured trials across {parity.get('checked_tuples', 0)} tuples)",
            f"- **Controls checked:** `{parity.get('controls_checked', {})}`",
            f"- **Missing / duplicate / unexpected trials:** "
            f"{len(parity.get('missing_trials', []))} / {len(parity.get('duplicate_trials', []))} / {len(parity.get('unexpected_trials', []))}",
            f"- **Matrix / arm / prompt-pin spec errors:** "
            f"{len(parity.get('control_design_errors', []))} / {len(parity.get('arm_list_errors', []))} / {len(parity.get('prompt_pin_spec_errors', []))}",
            f"- **Parameter mismatches:** {len(parity.get('param_mismatches', []))}",
            f"- **Token / hash mismatches:** {len(parity.get('mismatches', []))}",
            f"- **Prompt-ID pin mismatches:** {len(parity.get('prompt_pin_failures', []))}",
            f"- **Seed / greedy divergence failures:** "
            f"{len(parity.get('seed_divergence_failures', []))} / {len(parity.get('greedy_divergence_failures', []))}",
            f"- **GPU timeouts / other trial errors:** "
            f"{len(parity.get('gpu_timeouts', []))} / {len(parity.get('trial_errors', []))}",
        ]
    )
    if parity.get("full_scope_missing"):
        missing_preview = ", ".join(str(x) for x in parity["full_scope_missing"][:12])
        extra = len(parity["full_scope_missing"]) - 12
        suffix = f" (+{extra} more)" if extra > 0 else ""
        lines.append(f"- **Unmet full-default-sweep requirements:** `{missing_preview}{suffix}`")
    for m in parity.get("mismatches", [])[:10]:
        lines.append(
            f"  - Mismatch ({m.get('kind')}) `{m.get('cell_id')}` seed={m.get('seed')} arm=`{m.get('arm')}` "
            f"vs `{m.get('reference_arm')}` at idx={m.get('first_diff_index')} "
            f"(ref={m.get('reference_token_id')} got={m.get('actual_token_id')})"
        )

    if prompts:
        lines.extend(
            [
                "",
                "## Verbatim Prompts & Prompt-ID Pinning",
                "",
                "| Prompt ID | Think | Pinned Tokens | Tokenizer Parity (Fork vs Upstream) | Prompt |",
                "|---|---|---|---|---|",
            ]
        )
        for p in prompts:
            txt = str(p.get("text", "")).replace("|", "\\|").replace("\n", " ")
            tok_par = p.get("native_tokenizer_match", "n/a")
            lines.append(
                f"| `{p.get('prompt_id')}` | `{p.get('think', False)}` | "
                f"{p.get('pinned_prompt_tokens', '—')} | `{tok_par}` | {txt} |"
            )

    lines.extend(
        [
            "",
            "## Matrix Summary (Medians, IQR, Min–Max; Warmup Excluded)",
            "",
            "| Cell | Arm | n | E2E tok/s | vs target-only | vs fork-argmax | Decode tok/s | Accept Rate | Tok/Rnd | Draft ms/rnd | Verify ms/rnd | Ingest ms/rnd |",
            "|---|---|---:|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for cell_id, cobj in summary.items():
        arms_map = cobj.get("arms") or {}
        for arm, stats in arms_map.items():
            d_t = (stats.get("deltas") or {}).get("vs_target_only")
            d_a = (stats.get("deltas") or {}).get("vs_fork_argmax")
            lines.append(
                f"| `{cell_id}` | `{arm}` | {stats.get('n_trials', 0)} | "
                f"{_fmt_stat(stats.get('e2e_tok_per_sec'), 1)} | "
                f"{_fmt_delta(d_t)} | {_fmt_delta(d_a)} | "
                f"{_fmt_stat(stats.get('tok_per_sec'), 1)} | "
                f"{_fmt_stat(stats.get('acceptance_rate'), 1, pct=True)} | "
                f"{_fmt_stat(stats.get('tokens_per_round'), 2)} | "
                f"{_fmt_stat(stats.get('draft_ms_per_round'), 3)} | "
                f"{_fmt_stat(stats.get('verify_ms_per_round'), 3)} | "
                f"{_fmt_stat(stats.get('ingest_ms_per_round'), 3)} |"
            )

    lines.extend(["", "## Upstream PR #8 macOS Gate Audit", ""])
    if not pr8.get("ran"):
        lines.append(f"- Not run (`{pr8.get('reason', 'not requested')}`).")
    else:
        t_gate = pr8.get("zig_build_test") or {}
        c_gate = pr8.get("kernel_contract") or {}
        lines.append(f"- **Upstream commit tested:** `{pr8.get('upstream_git_sha', 'unknown')}`")
        lines.append(
            f"- **`zig build test -Dcpu=apple_m1`:** exit `{t_gate.get('exit_code')}`"
            + (f" — `{t_gate.get('first_diagnostic')}`" if t_gate.get("first_diagnostic") else "")
            + (f" (suite skip summary: `{t_gate.get('suite_skip_summary')}`)" if t_gate.get("suite_skip_summary") else "")
        )
        lines.append(
            f"- **Unfiltered `tf-kernel-contract`:** exit `{c_gate.get('exit_code')}`"
            + (f" — `{c_gate.get('first_diagnostic')}`" if c_gate.get("first_diagnostic") else "")
            + (f" (suite skip summary: `{c_gate.get('suite_skip_summary')}`)" if c_gate.get("suite_skip_summary") else "")
        )
        if c_gate.get("summary_line"):
            lines.append(f"- **Contract SUMMARY:** `{c_gate['summary_line']}`")
        lines.extend(
            [
                "",
                "| PR #8 Repair Item | Origin | Gate Exit | Upstream Status | Evidence |",
                "|---|---|---:|---|---|",
            ]
        )
        for item in pr8.get("pr8_items", []):
            ev = str(item.get("evidence", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {item.get('name')} | {item.get('origin')} | `{item.get('gate_exit_code')}` | "
                f"`{item.get('status')}` | {ev} |"
            )

    lines.append("")
    return "\n".join(lines)
