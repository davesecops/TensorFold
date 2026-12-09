"""Canonical 4-arm receipt validation, parity gates, prompt-pin reconciliation, and negative-control checks."""
from collections import defaultdict
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .matrix import (
    ARM_ORDER, FORK_ARMS, SEED_MAX, SEED_MIN, check_cell_prompt_cap_consistency,
    conf_truncation_enabled, evaluate_full_scope_qualification, is_greedy_temperature,
    min_p_enabled, reconcile_effective_budgets, to_worker_f32, token_sha256,
    top_p_truncation_enabled, validate_seed,
)

_SHA64 = re.compile(r"^[0-9a-f]{64}$")
_CANONICAL_ARM_SET = set(ARM_ORDER)
_FORK_ARM_SET = set(FORK_ARMS)


def first_token_diff(ref_ids: Sequence[int], got_ids: Sequence[int]) -> Dict[str, Any]:
    """Locate the first index where two token sequences differ."""
    limit = min(len(ref_ids), len(got_ids))
    for idx in range(limit):
        if int(ref_ids[idx]) != int(got_ids[idx]):
            return {"first_diff_index": idx, "reference_token_id": int(ref_ids[idx]), "actual_token_id": int(got_ids[idx]), "reference_len": len(ref_ids), "actual_len": len(got_ids)}
    if len(ref_ids) != len(got_ids):
        return {"first_diff_index": limit, "reference_token_id": int(ref_ids[limit]) if limit < len(ref_ids) else None, "actual_token_id": int(got_ids[limit]) if limit < len(got_ids) else None, "reference_len": len(ref_ids), "actual_len": len(got_ids)}
    return {"first_diff_index": None, "reference_token_id": None, "actual_token_id": None, "reference_len": len(ref_ids), "actual_len": len(got_ids)}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_int_list(v: Any, *, allow_empty: bool = False) -> Optional[List[int]]:
    if not isinstance(v, list) or (not allow_empty and len(v) == 0):
        return None
    out: List[int] = []
    for item in v:
        if not _is_int(item) or item < 0:
            return None
        out.append(int(item))
    return out


def _finite_float(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _float_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    fa, fb = to_worker_f32(a), to_worker_f32(b)
    return fa is not None and fb is not None and abs(fa - fb) <= tol


def _parse_prompt_pins(
    prompts: Optional[Sequence[Dict[str, Any]]], required_prompt_ids: Set[str]
) -> Tuple[Dict[str, List[int]], List[Dict[str, Any]]]:
    """Validate saved prompt_token_ids pins and their SHA-256 digests from payload['prompts']."""
    pins: Dict[str, List[int]] = {}
    errors: List[Dict[str, Any]] = []
    if prompts is None:
        return pins, errors
    if not isinstance(prompts, Sequence) or isinstance(prompts, (str, bytes)):
        return pins, [{"error": "prompts_field_not_list"}]
    for entry in prompts:
        if not isinstance(entry, dict) or not entry.get("prompt_id"):
            errors.append({"error": "malformed_prompt_entry"})
            continue
        pid = str(entry["prompt_id"])
        if pid in pins:
            errors.append({"prompt_id": pid, "error": "duplicate_prompt_pin"})
            continue
        ids = _valid_int_list(entry.get("pinned_prompt_token_ids"), allow_empty=False)
        if ids is None:
            errors.append({"prompt_id": pid, "error": "missing_or_invalid_pinned_prompt_token_ids"})
        elif "pinned_prompt_tokens" in entry and entry["pinned_prompt_tokens"] != len(ids):
            errors.append({"prompt_id": pid, "error": "pinned_prompt_tokens_count_mismatch"})
        elif entry.get("pinned_prompt_sha256") is not None and str(entry["pinned_prompt_sha256"]) != token_sha256(ids):
            errors.append({"prompt_id": pid, "error": "pinned_prompt_sha256_mismatch"})
        else:
            pins[pid] = ids
    for pid in sorted(required_prompt_ids - set(pins.keys())):
        errors.append({"prompt_id": pid, "error": "missing_saved_prompt_pin"})
    return pins, errors


def _validate_matrix_design(
    matrix_spec: Dict[str, Any],
    payload_prompts: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], int, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Validate matrix.arms, repeats, cells, and negative-control design declarations."""
    arm_errors: List[Dict[str, Any]] = []
    control_errors: List[Dict[str, Any]] = []
    cells_by_id: Dict[str, Dict[str, Any]] = {}
    if not isinstance(matrix_spec, dict):
        return cells_by_id, 0, [{"error": "missing_or_invalid_matrix"}], control_errors, {}

    raw_arms = matrix_spec.get("arms")
    if not isinstance(raw_arms, list) or not all(isinstance(a, str) for a in raw_arms):
        arm_errors.append({"error": "invalid_arms_list", "arms": raw_arms})
    else:
        if len(raw_arms) != len(set(raw_arms)):
            arm_errors.append({"error": "duplicate_arms_in_matrix", "arms": raw_arms})
        missing_c = sorted(_CANONICAL_ARM_SET - set(raw_arms))
        extra_c = sorted(set(raw_arms) - _CANONICAL_ARM_SET)
        if missing_c or extra_c:
            arm_errors.append(
                {
                    "error": "non_canonical_arm_list",
                    "expected_arms": list(ARM_ORDER),
                    "actual_arms": list(raw_arms),
                    "missing_arms": missing_c,
                    "extra_arms": extra_c,
                }
            )

    raw_repeats = matrix_spec.get("repeats")
    repeats = int(raw_repeats) if _is_int(raw_repeats) and int(raw_repeats) >= 1 else 0
    if repeats < 1:
        control_errors.append({"error": "invalid_repeats", "repeats": raw_repeats})

    raw_cells = matrix_spec.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        control_errors.append({"error": "empty_or_invalid_matrix_cells"})
        return cells_by_id, repeats, arm_errors, control_errors, {}

    greedy_prompts: Set[str] = set()
    sampled_prompts: Set[str] = set()
    has_ctrl_pair = False

    for cell in raw_cells:
        if not isinstance(cell, dict) or not cell.get("cell_id") or not cell.get("prompt_id"):
            control_errors.append({"error": "malformed_cell"})
            continue
        cid, pid = str(cell["cell_id"]), str(cell["prompt_id"])
        if cid in cells_by_id:
            control_errors.append({"error": "duplicate_cell_id", "cell_id": cid})
            continue
        raw_seeds = cell.get("seeds")
        if not isinstance(raw_seeds, list) or not raw_seeds:
            control_errors.append({"error": "cell_missing_seeds", "cell_id": cid})
            continue
        valid_seeds: List[int] = []
        bad_seeds = False
        for s in raw_seeds:
            try:
                valid_seeds.append(validate_seed(s))
            except ValueError:
                bad_seeds = True
                control_errors.append({"error": "invalid_cell_seed", "cell_id": cid, "seed": s})
        if bad_seeds:
            continue
        if len(valid_seeds) != len(set(valid_seeds)):
            control_errors.append({"error": "duplicate_cell_seeds", "cell_id": cid, "seeds": valid_seeds})
            continue
        max_toks = cell.get("max_tokens")
        if not _is_int(max_toks) or int(max_toks) < 1:
            control_errors.append({"error": "invalid_cell_max_tokens", "cell_id": cid, "max_tokens": max_toks})
            continue

        temp_greedy = is_greedy_temperature(cell.get("temperature"))
        if temp_greedy is None:
            control_errors.append({"error": "invalid_cell_temperature", "cell_id": cid, "temperature": cell.get("temperature")})
            continue
        temp = float(cell["temperature"])
        conf = _finite_float(cell.get("conf_thresh", 0.0))
        if conf is None or conf < 0.0 or conf > 1.0:
            control_errors.append({"error": "invalid_cell_conf_thresh", "cell_id": cid, "conf_thresh": cell.get("conf_thresh")})
            continue
        if temp_greedy:
            greedy_prompts.add(pid)
        else:
            sampled_prompts.add(pid)
            if len(valid_seeds) < 2:
                control_errors.append({"error": "sampled_cell_requires_at_least_two_seeds", "cell_id": cid})

        ctrl_pair = cell.get("control_seed_pair")
        if pid == "prose_seeded" and round(temp, 4) == 0.8 and not ctrl_pair:
            control_errors.append({"error": "missing_prose_seeded_control_seed_pair", "cell_id": cid})
        if ctrl_pair is not None:
            has_ctrl_pair = True
            if not isinstance(ctrl_pair, list) or len(ctrl_pair) != 2:
                control_errors.append({"error": "invalid_control_seed_pair", "cell_id": cid, "pair": ctrl_pair})
            else:
                try:
                    c0, c1 = validate_seed(ctrl_pair[0]), validate_seed(ctrl_pair[1])
                except ValueError:
                    control_errors.append({"error": "invalid_control_seed_pair", "cell_id": cid, "pair": ctrl_pair})
                else:
                    if c0 == c1 or c0 not in valid_seeds or c1 not in valid_seeds:
                        control_errors.append(
                            {"error": "control_seed_pair_not_in_cell_seeds", "cell_id": cid, "pair": [c0, c1]}
                        )
        cells_by_id[cid] = {**cell, "seeds": valid_seeds, "temperature": temp, "conf_thresh": conf}

    control_errors.extend(
        check_cell_prompt_cap_consistency(cells_by_id, matrix_spec.get("prompts"), payload_prompts)
    )
    controls_checked = {
        "seed_divergence": "checked" if sampled_prompts else "not_applicable_no_sampled_cells",
        "control_seed_pair": "checked" if has_ctrl_pair else "not_applicable_no_control_pair",
        "greedy_divergence": (
            "not_applicable_no_sampled_cells"
            if not sampled_prompts
            else ("checked" if sampled_prompts.issubset(greedy_prompts) else "unavailable_scoped_no_greedy_cell")
        ),
    }
    return cells_by_id, repeats, arm_errors, control_errors, controls_checked


def _check_divergence_controls(
    cell_seeds: Dict[Tuple[str, str], Dict[int, Tuple[str, List[int]]]],
    cell_temp: Dict[Tuple[str, str], float],
    cell_control_pair: Dict[Tuple[str, str], Optional[Tuple[int, int]]],
    greedy_anchor_by_prompt: Dict[str, Tuple[str, List[int]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate seed-divergence, control-seed-pair, and greedy-vs-sampled divergence controls."""
    seed_failures: List[Dict[str, Any]] = []
    greedy_failures: List[Dict[str, Any]] = []
    for (prompt_id, cell_id), seed_map in sorted(cell_seeds.items()):
        temp = cell_temp[(prompt_id, cell_id)]
        if is_greedy_temperature(temp) is not False:
            continue
        distinct_shas = {sha for sha, _ in seed_map.values()}
        if len(seed_map) >= 2 and len(distinct_shas) < 2:
            seed_failures.append(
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
                seed_failures.append(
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
            all_match = True
            for sha, s_ids in seed_map.values():
                if s_ids and g_ids:
                    n_cmp = min(len(s_ids), len(g_ids))
                    if s_ids[:n_cmp] != g_ids[:n_cmp]:
                        all_match = False
                        break
                elif sha != g_sha:
                    all_match = False
                    break
            if all_match:
                greedy_failures.append(
                    {"prompt_id": prompt_id, "cell_id": cell_id, "temperature": temp, "greedy_sha256": g_sha}
                )
    return seed_failures, greedy_failures


def _check_trial_token_integrity(
    t: Dict[str, Any], prompt_id: str, cell_id: str, seed: int, max_tok_cap: Optional[int], out: List[Dict[str, Any]]
) -> None:
    """Verify non-null token_ids, completion_tokens count, SHA-256 format, and exact recomputed digest."""
    arm, r_idx = str(t["arm"]), t.get("round_idx")
    got_sha = str(t.get("token_sha256") or "")
    tok_ids = _valid_int_list(t.get("token_ids"), allow_empty=True)
    if tok_ids is None:
        out.append({"kind": "missing_token_ids", "prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": arm, "round_idx": r_idx})
        if not _SHA64.fullmatch(got_sha):
            out.append({"kind": "invalid_sha256", "prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": arm, "round_idx": r_idx, "actual_sha256": got_sha})
        return
    comp = t.get("completion_tokens")
    if not _is_int(comp) or int(comp) != len(tok_ids) or (max_tok_cap is not None and int(comp) > max_tok_cap):
        out.append({"kind": "completion_count_mismatch", "prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": arm, "round_idx": r_idx, "completion_tokens": comp, "token_ids_len": len(tok_ids), "max_tokens": max_tok_cap})
    if not _SHA64.fullmatch(got_sha):
        out.append({"kind": "invalid_sha256", "prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": arm, "round_idx": r_idx, "actual_sha256": got_sha})
        return
    recomputed = token_sha256(tok_ids)
    if recomputed != got_sha:
        out.append({"kind": "hash_integrity", "prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": arm, "round_idx": r_idx, "reference_sha256": recomputed, "actual_sha256": got_sha})


def _check_trial_params(
    t: Dict[str, Any], cell: Dict[str, Any], arm: str, cid: str, round_idx: int, seed: int, out: List[Dict[str, Any]]
) -> None:
    """Reconcile a measured trial's prompt_id and sampling parameters against its declared matrix cell."""
    if str(t.get("prompt_id") or "") != str(cell["prompt_id"]):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "prompt_id", "expected": cell["prompt_id"], "actual": t.get("prompt_id")})
    t_conf_on, c_conf_on = conf_truncation_enabled(t.get("conf_thresh")), conf_truncation_enabled(cell.get("conf_thresh", 0.0))
    if t_conf_on is None or c_conf_on is None or t_conf_on != c_conf_on or not _float_close(t.get("conf_thresh"), cell.get("conf_thresh", 0.0)):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "conf_thresh", "expected": cell.get("conf_thresh"), "actual": t.get("conf_thresh")})
    tg, cg = is_greedy_temperature(t.get("temperature")), is_greedy_temperature(cell.get("temperature", 0.0))
    if tg is None or cg is None or tg != cg or not _float_close(t.get("temperature"), cell.get("temperature", 0.0)):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "temperature", "expected": cell.get("temperature"), "actual": t.get("temperature")})
    tp_t, tp_c = top_p_truncation_enabled(t.get("top_p")), top_p_truncation_enabled(cell.get("top_p", 1.0))
    if tp_t is None or tp_c is None or tp_t != tp_c or not _float_close(t.get("top_p"), cell.get("top_p", 1.0)):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "top_p", "expected": cell.get("top_p"), "actual": t.get("top_p")})
    mp_t, mp_c = min_p_enabled(t.get("min_p", 0.0)), min_p_enabled(cell.get("min_p", 0.0))
    if mp_t is None or mp_c is None or mp_t != mp_c or not _float_close(t.get("min_p", 0.0), cell.get("min_p", 0.0)):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "min_p", "expected": cell.get("min_p"), "actual": t.get("min_p")})
    if not _is_int(t.get("top_k")) or int(t["top_k"]) != int(cell.get("top_k", 0)):
        out.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "top_k", "expected": cell.get("top_k"), "actual": t.get("top_k")})


def evaluate_parity_gates(
    trials: Sequence[Dict[str, Any]],
    *,
    expected_arms: Sequence[str] = ARM_ORDER,
    matrix_spec: Optional[Dict[str, Any]] = None,
    prompts: Optional[Sequence[Dict[str, Any]]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    require_all_arms: bool = True,
) -> Dict[str, Any]:
    """Enforce 4-arm completeness, parameter/token/prompt-pin integrity, parity, and negative-control gates."""
    measured = [t for t in trials if isinstance(t, dict) and not t.get("warmup", False)]
    gpu_timeouts: List[Dict[str, Any]] = []
    trial_errors: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []
    prompt_pin_failures: List[Dict[str, Any]] = []
    missing_arms: List[Dict[str, Any]] = []
    missing_trials: List[Dict[str, Any]] = []
    duplicate_trials: List[Dict[str, Any]] = []
    unexpected_trials: List[Dict[str, Any]] = []
    param_mismatches: List[Dict[str, Any]] = []
    arm_list_errors: List[Dict[str, Any]] = []
    control_design_errors: List[Dict[str, Any]] = []
    prompt_pin_spec_errors: List[Dict[str, Any]] = []

    cells_by_id: Dict[str, Dict[str, Any]] = {}
    expected_keys: Optional[Set[Tuple[int, str, int, str]]] = None
    scope = "adhoc"
    controls_checked: Dict[str, str] = {}
    full_scope_missing: List[str] = []
    pinned_prompt_by_id: Dict[str, List[int]] = {}

    if matrix_spec is not None:
        cells_by_id, repeats, arm_list_errors, control_design_errors, controls_checked = _validate_matrix_design(
            matrix_spec, prompts
        )
        req_prompts = {str(c["prompt_id"]) for c in cells_by_id.values()}
        pinned_prompt_by_id, prompt_pin_spec_errors = _parse_prompt_pins(prompts, req_prompts)
        eff_caps_by_cell, budget_errors = reconcile_effective_budgets(
            cells_by_id, pinned_prompt_by_id, measured, provenance
        )
        param_mismatches.extend(budget_errors)
        if not cells_by_id:
            full_scope_missing = ["empty_or_invalid_matrix_cells"]
            scope = "invalid"
        else:
            full_scope_missing = evaluate_full_scope_qualification(
                cells_by_id, repeats, profile=matrix_spec.get("profile"),
                matrix_prompts=matrix_spec.get("prompts"), payload_prompts=prompts,
                effective_caps_by_cell=eff_caps_by_cell,
            )
            scope = "full_4arm" if (not full_scope_missing and not arm_list_errors and not control_design_errors) else "scoped_4arm"
        expected_keys = {
            (r, cid, int(seed), arm)
            for r in range(repeats)
            for cid, cell in cells_by_id.items()
            for seed in cell["seeds"]
            for arm in ARM_ORDER
        }
        expected_arm_set, expected_arms_ordered = set(ARM_ORDER), ARM_ORDER
    else:
        expected_arm_set, expected_arms_ordered = set(expected_arms), tuple(expected_arms)
        if require_all_arms and expected_arm_set != _CANONICAL_ARM_SET:
            arm_list_errors.append({"error": "non_canonical_arm_list", "expected_arms": list(ARM_ORDER), "actual_arms": list(expected_arms)})
        if prompts is not None:
            pinned_prompt_by_id, prompt_pin_spec_errors = _parse_prompt_pins(prompts, set())

    seen_keys: Set[Tuple[int, str, int, str]] = set()
    by_tuple: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    by_round_tuple: Dict[Tuple[int, str, str, int], List[Dict[str, Any]]] = defaultdict(list)

    for idx, t in enumerate(measured):
        arm, pid, cid = str(t.get("arm") or ""), str(t.get("prompt_id") or ""), str(t.get("cell_id") or "")
        raw_round, raw_seed = t.get("round_idx"), t.get("seed")
        if not _is_int(raw_round) or int(raw_round) < 0 or not _is_int(raw_seed):
            unexpected_trials.append({"index": idx, "arm": arm, "cell_id": cid, "round_idx": raw_round, "seed": raw_seed, "reason": "malformed_key"})
            continue
        round_idx, seed = int(raw_round), int(raw_seed)
        if seed < SEED_MIN or seed > SEED_MAX:
            param_mismatches.append({"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "seed", "reason": "out_of_u64_range"})
        full_key = (round_idx, cid, seed, arm)
        if full_key in seen_keys:
            duplicate_trials.append({"round_idx": round_idx, "cell_id": cid, "seed": seed, "arm": arm})
            continue
        seen_keys.add(full_key)
        if expected_keys is not None and full_key not in expected_keys:
            unexpected_trials.append({"round_idx": round_idx, "cell_id": cid, "seed": seed, "arm": arm, "reason": "undeclared_key"})
            continue
        if not t.get("ok", False):
            err = str(t.get("error") or "unknown_error")
            rec = {"arm": arm, "prompt_id": pid, "cell_id": cid, "seed": seed, "round_idx": round_idx, "error": err, "error_detail": t.get("error_detail", "")}
            (gpu_timeouts if ("GpuTimeout" in err or "GpuTimeout" in str(t.get("error_detail", ""))) else trial_errors).append(rec)
            continue
        if cid in cells_by_id:
            _check_trial_params(t, cells_by_id[cid], arm, cid, round_idx, seed, param_mismatches)
        by_tuple[(pid, cid, seed)].append(t)
        by_round_tuple[(round_idx, pid, cid, seed)].append(t)

    if expected_keys is not None:
        miss_by_rt: Dict[Tuple[int, str, str, int], List[str]] = defaultdict(list)
        for r, cid, seed, arm in sorted(expected_keys - seen_keys):
            pid = str(cells_by_id[cid]["prompt_id"]) if cid in cells_by_id else ""
            missing_trials.append({"round_idx": r, "prompt_id": pid, "cell_id": cid, "seed": seed, "arm": arm})
            miss_by_rt[(r, pid, cid, seed)].append(arm)
        for (r, pid, cid, seed), absent in sorted(miss_by_rt.items()):
            missing_arms.append({"round_idx": r, "prompt_id": pid, "cell_id": cid, "seed": seed, "missing_arms": sorted(absent)})
    elif require_all_arms:
        for (r, pid, cid, seed), group in sorted(by_round_tuple.items()):
            absent = sorted(expected_arm_set - {str(t["arm"]) for t in group})
            if absent:
                missing_arms.append({"round_idx": r, "prompt_id": pid, "cell_id": cid, "seed": seed, "missing_arms": absent})

    tuple_sha: Dict[Tuple[str, str, int], str] = {}
    greedy_anchor_by_prompt: Dict[str, Tuple[str, List[int]]] = {}
    fork_greedy_anchor_by_prompt: Dict[str, Tuple[str, List[int]]] = {}
    cell_temp: Dict[Tuple[str, str], float] = {}
    cell_seeds: Dict[Tuple[str, str], Dict[int, Tuple[str, List[int]]]] = defaultdict(dict)
    fork_cell_seeds: Dict[Tuple[str, str], Dict[int, Tuple[str, List[int]]]] = defaultdict(dict)
    cell_control_pair: Dict[Tuple[str, str], Optional[Tuple[int, int]]] = {}
    fork_mismatches: List[Dict[str, Any]] = []
    fork_missing_arms: List[Dict[str, Any]] = []

    for (prompt_id, cell_id, seed), group in sorted(by_tuple.items()):
        group_sorted = sorted(group, key=lambda x: (int(x.get("round_idx", 0)), str(x.get("arm", ""))))
        max_tok_cap = int(cells_by_id[cell_id]["max_tokens"]) if cell_id in cells_by_id else None
        for t in group_sorted:
            _check_trial_token_integrity(t, prompt_id, cell_id, seed, max_tok_cap, mismatches)

        ref = next((m[0] for pref in expected_arms_ordered if (m := [t for t in group_sorted if t["arm"] == pref])), group_sorted[0])
        seen_arms = {str(t["arm"]) for t in group_sorted}
        fork_absent = sorted((_FORK_ARM_SET & expected_arm_set) - seen_arms)
        if fork_absent:
            fork_missing_arms.append({"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "missing_arms": fork_absent})

        fork_group = [t for t in group_sorted if t["arm"] in _FORK_ARM_SET]
        if fork_group:
            fref = next((t for t in fork_group if t["arm"] == "target-only"), fork_group[0])
            fref_sha, fref_ids = str(fref.get("token_sha256") or ""), (_valid_int_list(fref.get("token_ids"), allow_empty=True) or [])
            fork_cell_seeds[(prompt_id, cell_id)][seed] = (fref_sha, fref_ids)
            ftemp = _finite_float(fref.get("temperature"))
            if ftemp is None and cell_id in cells_by_id:
                ftemp = float(cells_by_id[cell_id]["temperature"])
            if is_greedy_temperature(ftemp) is True and prompt_id not in fork_greedy_anchor_by_prompt:
                fork_greedy_anchor_by_prompt[prompt_id] = (fref_sha, fref_ids)
            for ft in fork_group:
                if str(ft.get("token_sha256") or "") != fref_sha:
                    fork_mismatches.append({"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "arm": ft["arm"], "round_idx": ft.get("round_idx")})

        ref_sha, ref_ids = str(ref.get("token_sha256") or ""), (_valid_int_list(ref.get("token_ids"), allow_empty=True) or [])
        if matrix_spec is None and prompts is None and prompt_id not in pinned_prompt_by_id:
            ref_pids = _valid_int_list(ref.get("prompt_token_ids"), allow_empty=False)
            if ref_pids is not None:
                pinned_prompt_by_id[prompt_id] = ref_pids
        expected_prompt_ids = pinned_prompt_by_id.get(prompt_id)

        tuple_sha[(prompt_id, cell_id, seed)] = ref_sha
        temp = _finite_float(ref.get("temperature"))
        if temp is None:
            temp = float(cells_by_id[cell_id]["temperature"]) if cell_id in cells_by_id else None
        cell_temp[(prompt_id, cell_id)] = temp if temp is not None else -1.0
        cell_seeds[(prompt_id, cell_id)][seed] = (ref_sha, ref_ids)
        cp = cells_by_id[cell_id].get("control_seed_pair") if cell_id in cells_by_id else ref.get("control_seed_pair")
        if cp:
            cell_control_pair[(prompt_id, cell_id)] = (int(cp[0]), int(cp[1]))
        if is_greedy_temperature(temp) is True and prompt_id not in greedy_anchor_by_prompt:
            greedy_anchor_by_prompt[prompt_id] = (ref_sha, ref_ids)

        for t in group_sorted:
            arm = str(t["arm"])
            t_pids = _valid_int_list(t.get("prompt_token_ids"), allow_empty=False)
            p_toks = t.get("prompt_tokens")
            if t_pids is None or expected_prompt_ids is None or t_pids != expected_prompt_ids or (p_toks is not None and (not _is_int(p_toks) or int(p_toks) != len(t_pids))):
                prompt_pin_failures.append({"prompt_id": prompt_id, "cell_id": cell_id, "seed": seed, "reference_arm": ref["arm"], "arm": arm, "round_idx": t.get("round_idx"), "reference_prompt_len": len(expected_prompt_ids) if expected_prompt_ids else 0, "actual_prompt_len": len(t_pids) if t_pids else 0})
            if str(t.get("token_sha256") or "") != ref_sha:
                diff = first_token_diff(ref_ids, _valid_int_list(t.get("token_ids"), allow_empty=True) or [])
                mismatches.append({"kind": "token_mismatch", "prompt_id": prompt_id, "cell_id": cell_id, "temperature": temp, "seed": seed, "reference_arm": ref["arm"], "arm": arm, "round_idx": t.get("round_idx"), "reference_sha256": ref_sha, "actual_sha256": str(t.get("token_sha256") or ""), **diff})

    seed_divergence_failures, greedy_divergence_failures = _check_divergence_controls(
        cell_seeds, cell_temp, cell_control_pair, greedy_anchor_by_prompt
    )
    fork_seed_failures, fork_greedy_failures = _check_divergence_controls(
        fork_cell_seeds, cell_temp, cell_control_pair, fork_greedy_anchor_by_prompt
    )

    raw_mat_arms = matrix_spec.get("arms") if isinstance(matrix_spec, dict) else None
    fork_arms_declared = (
        True
        if matrix_spec is None
        else (isinstance(raw_mat_arms, list) and all(isinstance(a, str) for a in raw_mat_arms) and _FORK_ARM_SET.issubset(set(raw_mat_arms)))
    )
    fork_integrity_kinds = ("hash_integrity", "invalid_sha256", "missing_token_ids", "completion_count_mismatch")
    fork_3arm_passed = (
        any(t.get("arm") in _FORK_ARM_SET for t in measured)
        and fork_arms_declared
        and not control_design_errors
        and not prompt_pin_spec_errors
        and not any(r.get("arm") in _FORK_ARM_SET for r in missing_trials)
        and not any(set(m.get("missing_arms") or []) & _FORK_ARM_SET for m in missing_arms)
        and not any(r.get("arm") in _FORK_ARM_SET for r in duplicate_trials)
        and not any(r.get("arm") in _FORK_ARM_SET for r in unexpected_trials)
        and not any((r.get("arm") is None or r.get("arm") in _FORK_ARM_SET) for r in param_mismatches)
        and not any(r.get("arm") in _FORK_ARM_SET for r in gpu_timeouts)
        and not any(r.get("arm") in _FORK_ARM_SET for r in trial_errors)
        and not fork_missing_arms
        and not fork_mismatches
        and not any(m.get("arm") in _FORK_ARM_SET and m.get("kind") in fork_integrity_kinds for m in mismatches)
        and not any(f.get("arm") in _FORK_ARM_SET for f in prompt_pin_failures)
        and not fork_seed_failures
        and not fork_greedy_failures
    )
    passed = (
        len(measured) > 0
        and not arm_list_errors
        and not control_design_errors
        and not prompt_pin_spec_errors
        and not missing_trials
        and not duplicate_trials
        and not unexpected_trials
        and not param_mismatches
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
        "full_4arm_qualified": bool(passed and scope == "full_4arm"),
        "fork_3arm_passed": fork_3arm_passed,
        "scope": scope,
        "full_scope_missing": full_scope_missing,
        "controls_checked": controls_checked,
        "expected_measured_trials": len(expected_keys) if expected_keys is not None else len(measured),
        "measured_trials": len(measured),
        "checked_tuples": len(tuple_sha),
        "arm_list_errors": arm_list_errors,
        "control_design_errors": control_design_errors,
        "prompt_pin_spec_errors": prompt_pin_spec_errors,
        "missing_trials": missing_trials,
        "duplicate_trials": duplicate_trials,
        "unexpected_trials": unexpected_trials,
        "param_mismatches": param_mismatches,
        "mismatches": mismatches,
        "prompt_pin_failures": prompt_pin_failures,
        "seed_divergence_failures": seed_divergence_failures,
        "greedy_divergence_failures": greedy_divergence_failures,
        "gpu_timeouts": gpu_timeouts,
        "trial_errors": trial_errors,
        "missing_arms": missing_arms,
    }


def validate_receipt(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Single canonical receipt validator shared by `run` and `verify`."""
    if not isinstance(payload, dict):
        return evaluate_parity_gates([], matrix_spec={}, prompts=[])
    raw_matrix = payload.get("matrix")
    raw_prompts = payload.get("prompts")
    raw_trials = payload.get("trials")
    raw_prov = payload.get("provenance")
    return evaluate_parity_gates(
        raw_trials if isinstance(raw_trials, list) else [],
        expected_arms=ARM_ORDER,
        matrix_spec=raw_matrix if isinstance(raw_matrix, dict) else {},
        prompts=raw_prompts if isinstance(raw_prompts, list) else [],
        provenance=raw_prov,
        require_all_arms=True,
    )
