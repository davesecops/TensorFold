"""Hard parity gates, negative-control divergence checks, robust statistics, and Markdown report rendering."""
from collections import defaultdict
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .matrix import ARM_ORDER, token_sha256

_SHA64 = re.compile(r"^[0-9a-f]{64}$")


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


def first_token_diff(ref_ids: Sequence[int], got_ids: Sequence[int]) -> Dict[str, Any]:
    """Locate the first index where two token sequences differ."""
    limit = min(len(ref_ids), len(got_ids))
    for idx in range(limit):
        if int(ref_ids[idx]) != int(got_ids[idx]):
            return {
                "first_diff_index": idx,
                "reference_token_id": int(ref_ids[idx]),
                "actual_token_id": int(got_ids[idx]),
                "reference_len": len(ref_ids),
                "actual_len": len(got_ids),
            }
    if len(ref_ids) != len(got_ids):
        return {
            "first_diff_index": limit,
            "reference_token_id": int(ref_ids[limit]) if limit < len(ref_ids) else None,
            "actual_token_id": int(got_ids[limit]) if limit < len(got_ids) else None,
            "reference_len": len(ref_ids),
            "actual_len": len(got_ids),
        }
    return {
        "first_diff_index": None,
        "reference_token_id": None,
        "actual_token_id": None,
        "reference_len": len(ref_ids),
        "actual_len": len(got_ids),
    }


def evaluate_parity_gates(
    trials: Sequence[Dict[str, Any]],
    *,
    expected_arms: Sequence[str] = ARM_ORDER,
    require_all_arms: bool = True,
) -> Dict[str, Any]:
    """Enforce 4-arm token_sha256 parity, prompt-ID pinning, GpuTimeout checks, and seed/greedy divergence."""
    measured = [t for t in trials if not t.get("warmup", False)]
    gpu_timeouts: List[Dict[str, Any]] = []
    trial_errors: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []
    prompt_pin_failures: List[Dict[str, Any]] = []
    missing_arms: List[Dict[str, Any]] = []

    by_tuple: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for t in measured:
        key = (str(t["prompt_id"]), str(t["cell_id"]), int(t["seed"]))
        if not t.get("ok", False):
            err = str(t.get("error") or "unknown_error")
            rec = {
                "arm": t.get("arm"),
                "prompt_id": key[0],
                "cell_id": key[1],
                "seed": key[2],
                "round_idx": t.get("round_idx"),
                "error": err,
                "error_detail": t.get("error_detail", ""),
            }
            if "GpuTimeout" in err or "GpuTimeout" in str(t.get("error_detail", "")):
                gpu_timeouts.append(rec)
            else:
                trial_errors.append(rec)
            continue
        by_tuple[key].append(t)

    # Canonical reference hash & token sequence per (prompt_id, cell_id, seed) and greedy anchor map per prompt_id.
    tuple_sha: Dict[Tuple[str, str, int], str] = {}
    greedy_anchor_by_prompt: Dict[str, Tuple[str, List[int]]] = {}
    pinned_prompt_by_id: Dict[str, List[int]] = {}
    cell_temp: Dict[Tuple[str, str], float] = {}
    cell_seeds: Dict[Tuple[str, str], Dict[int, Tuple[str, List[int]]]] = defaultdict(dict)
    cell_control_pair: Dict[Tuple[str, str], Optional[Tuple[int, int]]] = {}
    expected_arm_set = set(expected_arms)
    fork_arms = {"target-only", "fork-argmax", "fork-crn"}
    fork_mismatches: List[Dict[str, Any]] = []
    fork_missing_arms: List[Dict[str, Any]] = []

    for (prompt_id, cell_id, seed), group in sorted(by_tuple.items()):
        # Verify exact token_sha256 format and integrity on every trial (fail-closed).
        for t in group:
            got_sha = str(t.get("token_sha256") or "")
            if not _SHA64.fullmatch(got_sha):
                mismatches.append(
                    {
                        "kind": "invalid_sha256",
                        "prompt_id": prompt_id,
                        "cell_id": cell_id,
                        "seed": seed,
                        "arm": t["arm"],
                        "round_idx": t.get("round_idx"),
                        "actual_sha256": got_sha,
                    }
                )
                continue
            if "token_ids" in t and t["token_ids"] is not None:
                recomputed = token_sha256(t["token_ids"])
                if recomputed != got_sha:
                    mismatches.append(
                        {
                            "kind": "hash_integrity",
                            "prompt_id": prompt_id,
                            "cell_id": cell_id,
                            "seed": seed,
                            "arm": t["arm"],
                            "round_idx": t.get("round_idx"),
                            "reference_sha256": recomputed,
                            "actual_sha256": got_sha,
                        }
                    )

        # Pick reference trial (prefer target-only, else first expected arm present).
        ref = None
        for pref in expected_arms:
            matches = [t for t in group if t["arm"] == pref]
            if matches:
                ref = matches[0]
                break
        if ref is None:
            ref = group[0]

        seen_arms = {t["arm"] for t in group}
        if require_all_arms:
            absent = sorted(expected_arm_set - seen_arms)
            if absent:
                missing_arms.append(
                    {"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "missing_arms": absent}
                )
        fork_absent = sorted((fork_arms & expected_arm_set) - seen_arms)
        if fork_absent:
            fork_missing_arms.append(
                {"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "missing_arms": fork_absent}
            )
        fork_group = [t for t in group if t["arm"] in fork_arms]
        if fork_group:
            fref = next((t for t in fork_group if t["arm"] == "target-only"), fork_group[0])
            for ft in fork_group:
                if str(ft.get("token_sha256") or "") != str(fref.get("token_sha256") or ""):
                    fork_mismatches.append(
                        {"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": ft["arm"]}
                    )

        ref_sha = str(ref["token_sha256"])
        ref_ids = [int(x) for x in (ref.get("token_ids") or [])]
        ref_prompt_ids = ref.get("prompt_token_ids")
        if ref_prompt_ids and prompt_id not in pinned_prompt_by_id:
            pinned_prompt_by_id[prompt_id] = [int(x) for x in ref_prompt_ids]
        expected_prompt_ids = pinned_prompt_by_id.get(prompt_id)

        tuple_sha[(prompt_id, cell_id, seed)] = ref_sha
        temp = float(ref["temperature"])
        cell_temp[(prompt_id, cell_id)] = temp
        cell_seeds[(prompt_id, cell_id)][seed] = (ref_sha, ref_ids)
        if ref.get("control_seed_pair"):
            cp = ref["control_seed_pair"]
            cell_control_pair[(prompt_id, cell_id)] = (int(cp[0]), int(cp[1]))
        if temp <= 0.0 and prompt_id not in greedy_anchor_by_prompt:
            greedy_anchor_by_prompt[prompt_id] = (ref_sha, ref_ids)

        for t in group:
            t_pids = t.get("prompt_token_ids")
            if not t_pids or expected_prompt_ids is None or [int(x) for x in t_pids] != expected_prompt_ids:
                prompt_pin_failures.append(
                    {
                        "prompt_id": prompt_id,
                        "cell_id": cell_id,
                        "seed": seed,
                        "reference_arm": ref["arm"],
                        "arm": t["arm"],
                        "round_idx": t.get("round_idx"),
                        "reference_prompt_len": len(expected_prompt_ids) if expected_prompt_ids else 0,
                        "actual_prompt_len": len(t_pids) if t_pids else 0,
                    }
                )
            if str(t["token_sha256"]) != ref_sha:
                diff = first_token_diff(ref_ids, t.get("token_ids") or [])
                mismatches.append(
                    {
                        "kind": "token_mismatch",
                        "prompt_id": prompt_id,
                        "cell_id": cell_id,
                        "temperature": temp,
                        "seed": seed,
                        "reference_arm": ref["arm"],
                        "arm": t["arm"],
                        "round_idx": t.get("round_idx"),
                        "reference_sha256": ref_sha,
                        "actual_sha256": str(t["token_sha256"]),
                        **diff,
                    }
                )

    seed_divergence_failures: List[Dict[str, Any]] = []
    greedy_divergence_failures: List[Dict[str, Any]] = []
    for (prompt_id, cell_id), seed_map in sorted(cell_seeds.items()):
        temp = cell_temp[(prompt_id, cell_id)]
        if temp <= 0.0:
            continue
        distinct_shas = {sha for sha, _ in seed_map.values()}
        if len(seed_map) >= 2 and len(distinct_shas) < 2:
            seed_divergence_failures.append(
                {
                    "prompt_id": prompt_id,
                    "cell_id": cell_id,
                    "temperature": temp,
                    "seeds": sorted(seed_map.keys()),
                    "shared_sha256": next(iter(distinct_shas)),
                }
            )
        ctrl_pair = cell_control_pair.get((prompt_id, cell_id))
        if ctrl_pair is None and 424242 in seed_map and 989898 in seed_map:
            ctrl_pair = (424242, 989898)
        if ctrl_pair is not None and ctrl_pair[0] in seed_map and ctrl_pair[1] in seed_map:
            if seed_map[ctrl_pair[0]][0] == seed_map[ctrl_pair[1]][0]:
                seed_divergence_failures.append(
                    {
                        "prompt_id": prompt_id,
                        "cell_id": cell_id,
                        "temperature": temp,
                        "seeds": [ctrl_pair[0], ctrl_pair[1]],
                        "shared_sha256": seed_map[ctrl_pair[0]][0],
                        "control": "control_seed_pair",
                    }
                )
        greedy_anchor = greedy_anchor_by_prompt.get(prompt_id)
        if greedy_anchor is not None:
            g_sha, g_ids = greedy_anchor
            all_match_greedy = True
            for sha, s_ids in seed_map.values():
                if s_ids and g_ids:
                    n_cmp = min(len(s_ids), len(g_ids))
                    if s_ids[:n_cmp] != g_ids[:n_cmp]:
                        all_match_greedy = False
                        break
                elif sha != g_sha:
                    all_match_greedy = False
                    break
            if all_match_greedy:
                greedy_divergence_failures.append(
                    {
                        "prompt_id": prompt_id,
                        "cell_id": cell_id,
                        "temperature": temp,
                        "greedy_sha256": g_sha,
                    }
                )

    fork_measured = [t for t in measured if t.get("arm") in fork_arms]
    fork_3arm_passed = (
        len(fork_measured) > 0
        and not any(r.get("arm") in fork_arms for r in gpu_timeouts)
        and not any(r.get("arm") in fork_arms for r in trial_errors)
        and not fork_missing_arms
        and not fork_mismatches
        and not any(m.get("arm") in fork_arms and m.get("kind") in ("hash_integrity", "invalid_sha256") for m in mismatches)
        and not prompt_pin_failures
        and not seed_divergence_failures
        and not greedy_divergence_failures
    )
    passed = (
        len(measured) > 0
        and not gpu_timeouts
        and not trial_errors
        and not missing_arms
        and not mismatches
        and not prompt_pin_failures
        and not seed_divergence_failures
        and not greedy_divergence_failures
    )
    return {
        "passed": passed,
        "fork_3arm_passed": fork_3arm_passed,
        "measured_trials": len(measured),
        "checked_tuples": len(tuple_sha),
        "mismatches": mismatches,
        "prompt_pin_failures": prompt_pin_failures,
        "seed_divergence_failures": seed_divergence_failures,
        "greedy_divergence_failures": greedy_divergence_failures,
        "gpu_timeouts": gpu_timeouts,
        "trial_errors": trial_errors,
        "missing_arms": missing_arms,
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
        f"- **Fork git SHA:** `{prov.get('fork_git_sha', 'unknown')}`"
        f" (dirty={prov.get('fork_git_dirty', False)})",
        f"- **Upstream Arm D git SHA:** `{prov.get('upstream_git_sha', 'unknown')}`"
        f" (ref=`{prov.get('upstream_ref', 'unknown')}`)",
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
        for k, v in sorted(ckpts.items()):
            lines.append(f"  - `{k}`: `{v}`")
    if prov.get("host_before"):
        lines.append(f"- **Host (before):** `{prov['host_before']}`")
    if prov.get("host_after"):
        lines.append(f"- **Host (after):** `{prov['host_after']}`")

    verdict = "PASS" if parity.get("passed") else "FAIL"
    fork_verdict = "PASS" if parity.get("fork_3arm_passed") else "FAIL"
    lines.extend(
        [
            "",
            "## Parity & Negative-Control Gates",
            "",
            f"- **Overall 4-arm verdict:** **{verdict}** (Fork 3-arm verdict: **{fork_verdict}**, "
            f"{parity.get('measured_trials', 0)} measured trials across {parity.get('checked_tuples', 0)} tuples)",
            f"- **Token mismatches:** {len(parity.get('mismatches', []))}",
            f"- **Prompt-ID pin mismatches:** {len(parity.get('prompt_pin_failures', []))}",
            f"- **Seed divergence failures:** {len(parity.get('seed_divergence_failures', []))}",
            f"- **Greedy divergence failures:** {len(parity.get('greedy_divergence_failures', []))}",
            f"- **GPU timeouts (`GpuTimeout`):** {len(parity.get('gpu_timeouts', []))}",
            f"- **Other trial errors:** {len(parity.get('trial_errors', []))}",
            f"- **Missing arms:** {len(parity.get('missing_arms', []))}",
        ]
    )
    for m in parity.get("mismatches", [])[:10]:
        lines.append(
            f"  - Mismatch `{m.get('cell_id')}` seed={m.get('seed')} arm=`{m.get('arm')}` "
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
        lines.append(f"- **Upstream commit tested:** `{pr8.get('upstream_git_sha', 'unknown')}`")
        lines.append(f"- **`zig build test -Dcpu=apple_m1`:** exit `{pr8.get('zig_build_test', {}).get('exit_code')}`")
        lines.append(f"- **Unfiltered `tf-kernel-contract`:** exit `{pr8.get('kernel_contract', {}).get('exit_code')}`")
        if pr8.get("kernel_contract", {}).get("summary_line"):
            lines.append(f"- **Contract SUMMARY:** `{pr8['kernel_contract']['summary_line']}`")
        lines.extend(
            [
                "",
                "| PR #8 Repair Item | Origin | Upstream Status | Evidence |",
                "|---|---|---|---|",
            ]
        )
        for item in pr8.get("pr8_items", []):
            ev = str(item.get("evidence", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {item.get('name')} | {item.get('origin')} | `{item.get('status')}` | {ev} |"
            )

    lines.append("")
    return "\n".join(lines)
