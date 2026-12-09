"""Worker f32 mode discriminators, effective context-budget recovery, and canonical full-sweep qualification."""
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MAX_CONTEXT: int = 2048
FULL_MIN_SAMPLED_SEEDS: int = 3
FULL_MIN_REPEATS: int = 3
PROFILE_BASE_MAX_TOKENS: Dict[str, int] = {"full": 128, "smoke": 16}
WORKER_GREEDY_TEMP_F32: float = struct.unpack("<f", struct.pack("<f", 1e-6))[0]
RUN_VALUE_OPTS = frozenset(
    {
        "--conf-thresh", "--draft", "--draft-quant", "--lock-file", "--lock-timeout",
        "--long-reasoning-tokens", "--max-context", "--max-tokens", "--mode", "--model",
        "--out-json", "--out-md", "--profile", "--prompts", "--repeats",
        "--rotation-granularity", "--seeds", "--synth-dir", "--temperatures",
        "--upstream-draft-quant", "--upstream-ref", "--upstream-wait-timeout-ms", "--zig-bin",
    }
)
RUN_FLAG_OPTS = frozenset(
    {
        "--build-force-simd", "--check-upstream-pr8-gates", "--fast-checkpoint-fingerprint",
        "--force-simd", "--hash-full-weights", "--help", "--keep-worktree",
        "--skip-upstream-contract", "--upstream-ergo-barrier-fix",
    }
)
_RUN_ALL_OPTS = RUN_VALUE_OPTS | RUN_FLAG_OPTS


def _finite_f64(value: object) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f64 = float(value)
    except (TypeError, ValueError):
        return None
    return f64 if math.isfinite(f64) else None


def to_worker_f32(value: object) -> Optional[float]:
    """Convert a JSON/CLI number to the exact IEEE-754 binary32 value parsed by both Zig workers."""
    f64 = _finite_f64(value)
    if f64 is None:
        return None
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError:
        return None
    if not math.isfinite(f32):
        return None
    return 0.0 if f32 == 0.0 else f32


def conf_truncation_enabled(value: object) -> Optional[bool]:
    """Return exact worker f32 confidence-truncation mode (f32(value) > 0.0), or None if invalid/out of [0, 1]."""
    f64 = _finite_f64(value)
    if f64 is None or f64 < 0.0 or f64 > 1.0:
        return None
    cf = to_worker_f32(f64)
    if cf is None or cf < 0.0 or cf > 1.0:
        return None
    return cf > 0.0


def is_greedy_temperature(value: object) -> Optional[bool]:
    """Return exact worker f32 greedy-vs-sampled mode (f32(value) <= f32(1e-6)), or None if invalid/negative."""
    f64 = _finite_f64(value)
    if f64 is None or f64 < 0.0:
        return None
    tf = to_worker_f32(f64)
    if tf is None or tf < 0.0:
        return None
    return tf <= WORKER_GREEDY_TEMP_F32


def min_p_enabled(value: object) -> Optional[bool]:
    """Return exact worker f32 min_p filter mode (f32(value) > 0.0), or None if invalid/out of [0, 1]."""
    f64 = _finite_f64(value)
    if f64 is None or f64 < 0.0 or f64 > 1.0:
        return None
    mf = to_worker_f32(f64)
    if mf is None or mf < 0.0 or mf > 1.0:
        return None
    return mf > 0.0


def top_p_truncation_enabled(value: object) -> Optional[bool]:
    """Return exact worker f32 nucleus top_p truncation mode (f32(value) < 1.0), or None if invalid/out of (0, 1]."""
    f64 = _finite_f64(value)
    if f64 is None or f64 <= 0.0 or f64 > 1.0:
        return None
    pf = to_worker_f32(f64)
    if pf is None or pf <= 0.0 or pf > 1.0:
        return None
    return pf < 1.0


def _approx_eq(a: object, b: float, tol: float = 1e-6) -> bool:
    fa = to_worker_f32(a)
    fb = to_worker_f32(b)
    return fa is not None and fb is not None and abs(fa - fb) <= tol


def _resolve_run_long_opt(token: str) -> Tuple[Optional[str], List[str]]:
    """Resolve a long CLI option token using argparse unambiguous-prefix semantics for `run`."""
    if not token.startswith("--") or len(token) < 3:
        return None, []
    if token in _RUN_ALL_OPTS:
        return token, [token]
    matches = sorted(o for o in _RUN_ALL_OPTS if o.startswith(token))
    if len(matches) == 1:
        return matches[0], matches
    return None, matches


def _parse_cli_max_context(cli_args: object) -> Tuple[Optional[int], List[Dict[str, Any]]]:
    """Recover the last --max-context from provenance cli_args using argparse unambiguous-prefix semantics."""
    if cli_args is None:
        return None, []
    if not isinstance(cli_args, list):
        return None, [{"field": "cli_args", "actual_type": type(cli_args).__name__}]
    found: Optional[int] = None
    errors: List[Dict[str, Any]] = []
    if len(cli_args) >= 2 and str(cli_args[0]) == "--" and str(cli_args[1]) == "run":
        i = 2
    elif cli_args and str(cli_args[0]) == "run":
        i = 1
    else:
        i = 0
    while i < len(cli_args):
        s = str(cli_args[i])
        if s == "--":
            break
        if s.startswith("--="):
            errors.append({"field": "cli_args_max_context", "actual": s})
            i += 1
            continue
        if not s.startswith("--") or len(s) < 3:
            i += 1
            continue
        if "=" in s:
            opt_tok, inline_val = s.split("=", 1)
            has_inline = True
        else:
            opt_tok, inline_val = s, None
            has_inline = False
        resolved, matches = _resolve_run_long_opt(opt_tok)
        if resolved == "--max-context":
            if has_inline:
                raw_val = inline_val
                step = 1
            else:
                if i + 1 >= len(cli_args):
                    errors.append({"field": "cli_args_max_context", "actual": None})
                    break
                raw_val = str(cli_args[i + 1])
                step = 2
            try:
                v = int(raw_val, 10)
                if v >= 1:
                    found = v
                else:
                    errors.append({"field": "cli_args_max_context", "actual": raw_val})
            except ValueError:
                errors.append({"field": "cli_args_max_context", "actual": raw_val})
            i += step
            continue
        if len(matches) > 1 and "--max-context" in matches:
            errors.append({"field": "cli_args_max_context", "actual": s})
            i += 1
            continue
        if resolved in RUN_VALUE_OPTS and not has_inline:
            if i + 1 < len(cli_args) and not str(cli_args[i + 1]).startswith("--"):
                i += 2
                continue
        i += 1
    return found, errors


def recover_context_limits(
    provenance: object,
) -> Tuple[Optional[int], Dict[str, int], List[Dict[str, Any]]]:
    """Recover configured CLI max_context, per-arm worker max_context, and any provenance consistency errors."""
    if provenance is None:
        return DEFAULT_MAX_CONTEXT, {}, []
    if not isinstance(provenance, dict):
        return DEFAULT_MAX_CONTEXT, {}, [{"field": "provenance", "actual_type": type(provenance).__name__}]
    errors: List[Dict[str, Any]] = []
    arm_limits: Dict[str, int] = {}
    arm_startup = provenance.get("arm_startup")
    if isinstance(arm_startup, dict):
        for arm, info in arm_startup.items():
            if isinstance(info, dict) and "max_context" in info:
                mc = info.get("max_context")
                if not isinstance(mc, bool) and isinstance(mc, int) and mc >= 1:
                    arm_limits[str(arm)] = mc
                else:
                    errors.append({"arm": str(arm), "field": "arm_startup_max_context", "actual": mc})

    parsed_cli, cli_errs = _parse_cli_max_context(provenance.get("cli_args"))
    errors.extend(cli_errs)
    cli_mc: Optional[int] = None
    if "max_context" in provenance and provenance.get("max_context") is not None:
        raw_mc = provenance.get("max_context")
        if not isinstance(raw_mc, bool) and isinstance(raw_mc, int) and raw_mc >= 1:
            cli_mc = raw_mc
            if parsed_cli is not None and parsed_cli != raw_mc:
                errors.append({"field": "provenance_max_context_mismatch", "max_context": raw_mc, "cli_args_max_context": parsed_cli})
                cli_mc = min(raw_mc, parsed_cli)
        else:
            errors.append({"field": "provenance_max_context", "actual": raw_mc})
            cli_mc = parsed_cli if parsed_cli is not None else DEFAULT_MAX_CONTEXT
    elif parsed_cli is not None:
        cli_mc = parsed_cli
    else:
        cli_mc = DEFAULT_MAX_CONTEXT

    if cli_mc is not None:
        for arm, mc in sorted(arm_limits.items()):
            if mc > cli_mc:
                errors.append({"arm": arm, "field": "arm_startup_max_context_exceeds_cli", "expected_max": cli_mc, "actual": mc})
    return cli_mc, arm_limits, errors


def reconcile_effective_budgets(
    cells_by_id: Dict[str, Dict[str, Any]],
    pinned_prompt_by_id: Dict[str, List[int]],
    measured_trials: Sequence[Dict[str, Any]],
    provenance: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Reconcile per-trial and per-cell effective max_tokens caps from pinned prompt lengths and worker context limits."""
    cli_mc, arm_limits, param_errors = recover_context_limits(provenance)
    known_ctxs = [c for c in ([cli_mc] + list(arm_limits.values())) if c is not None]
    eff_caps_by_cell: Dict[str, int] = {}

    for cid, cell in cells_by_id.items():
        declared_cap = int(cell["max_tokens"])
        pid = str(cell["prompt_id"])
        pin_len = len(pinned_prompt_by_id[pid]) if pid in pinned_prompt_by_id else None
        if pin_len is not None and known_ctxs:
            eff_caps_by_cell[cid] = min(declared_cap, min(max(0, ctx - pin_len) for ctx in known_ctxs))
        else:
            eff_caps_by_cell[cid] = declared_cap

    obs_by_cell_arm: Dict[str, Dict[str, set]] = {}
    for t in measured_trials:
        if not t.get("ok", False):
            continue
        cid = str(t.get("cell_id") or "")
        if cid not in cells_by_id:
            continue
        cell = cells_by_id[cid]
        declared_cap = int(cell["max_tokens"])
        pid = str(cell["prompt_id"])
        arm = str(t.get("arm") or "")
        round_idx, seed = t.get("round_idx"), t.get("seed")
        raw_pids = t.get("prompt_token_ids")
        pin_len = len(pinned_prompt_by_id[pid]) if pid in pinned_prompt_by_id else (len(raw_pids) if isinstance(raw_pids, list) else 0)

        req_mt = t.get("requested_max_tokens")
        if req_mt is not None and (isinstance(req_mt, bool) or not isinstance(req_mt, int) or req_mt != declared_cap):
            param_errors.append(
                {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "requested_max_tokens", "expected": declared_cap, "actual": req_mt}
            )

        raw_tctx = t.get("max_context")
        if raw_tctx is not None:
            if isinstance(raw_tctx, bool) or not isinstance(raw_tctx, int) or raw_tctx < 1:
                param_errors.append(
                    {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "max_context", "actual": raw_tctx}
                )
                t_ctx = arm_limits.get(arm, cli_mc)
            else:
                t_ctx = raw_tctx
                if arm in arm_limits and t_ctx != arm_limits[arm]:
                    param_errors.append(
                        {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "max_context_arm_startup_mismatch", "expected": arm_limits[arm], "actual": t_ctx}
                    )
                if cli_mc is not None and t_ctx > cli_mc:
                    param_errors.append(
                        {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "max_context", "expected_max": cli_mc, "actual": t_ctx}
                    )
        else:
            t_ctx = arm_limits.get(arm, cli_mc)

        derived_eff = min(declared_cap, max(0, t_ctx - pin_len)) if t_ctx is not None else declared_cap
        raw_eff = t.get("effective_max_tokens")
        if raw_eff is not None:
            bad_eff = (
                isinstance(raw_eff, bool)
                or not isinstance(raw_eff, int)
                or raw_eff < 0
                or raw_eff > declared_cap
                or (t_ctx is not None and raw_eff != derived_eff)
            )
            if bad_eff:
                param_errors.append(
                    {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "effective_max_tokens", "expected": derived_eff, "actual": raw_eff}
                )
                eff = derived_eff
            else:
                eff = raw_eff
        else:
            eff = derived_eff

        comp = t.get("completion_tokens")
        if not isinstance(comp, bool) and isinstance(comp, int) and comp > eff:
            param_errors.append(
                {"arm": arm, "cell_id": cid, "round_idx": round_idx, "seed": seed, "field": "completion_tokens_exceeds_effective_cap", "effective_max_tokens": eff, "actual": comp}
            )
        obs_by_cell_arm.setdefault(cid, {}).setdefault(arm, set()).add(eff)
        eff_caps_by_cell[cid] = min(eff_caps_by_cell.get(cid, declared_cap), eff)

    for cid, arm_map in sorted(obs_by_cell_arm.items()):
        ref_arm = "target-only" if "target-only" in arm_map else next(iter(arm_map))
        ref_vals = arm_map[ref_arm]
        ref_val = min(ref_vals)
        for arm, vals in sorted(arm_map.items()):
            if len(vals) > 1 or vals != {ref_val}:
                param_errors.append(
                    {"arm": arm, "cell_id": cid, "field": "effective_max_tokens_arm_mismatch", "reference_arm": ref_arm, "expected": ref_val, "actual": sorted(vals)}
                )
    return eff_caps_by_cell, param_errors


def _canonical_builtin_prompts(profile: str, receipt_pack_path: Path) -> Dict[str, Dict[str, Any]]:
    from . import matrix as m

    prose_text, receipt_max_tokens, _, _ = m.load_receipt_prose_seeded(receipt_pack_path)
    base_cap = PROFILE_BASE_MAX_TOKENS[profile]
    prose_cap = min(base_cap, receipt_max_tokens) if profile == "smoke" else base_cap
    return {
        "dijkstra_code": {"text": m.DIJKSTRA_PROMPT, "use_chat": True, "think": False, "max_tokens": base_cap},
        "roofline_prose": {"text": m.ROOFLINE_PROMPT, "use_chat": True, "think": False, "max_tokens": base_cap},
        "prose_seeded": {"text": prose_text, "use_chat": True, "think": False, "max_tokens": prose_cap},
        "reasoning_think": {"text": m.REASONING_PROMPT, "use_chat": True, "think": True, "max_tokens": base_cap},
    }


def _check_prompt_list(raw_prompts: object, expected: Dict[str, Dict[str, Any]], label: str, missing: List[str]) -> Dict[str, int]:
    """Validate canonical builtin prompt fields and caps plus non-builtin caps; return prompt max_tokens map."""
    if not isinstance(raw_prompts, list):
        missing.append(f"invalid_prompts:{label}")
        return {}
    by_id = {str(p.get("prompt_id")): p for p in raw_prompts if isinstance(p, dict) and p.get("prompt_id")}
    caps: Dict[str, int] = {}
    for pid, got in by_id.items():
        mt = got.get("max_tokens")
        if not isinstance(mt, bool) and isinstance(mt, int) and mt >= 1:
            caps[pid] = mt
        elif pid not in expected:
            missing.append(f"invalid_prompt_max_tokens:{label}:{pid}:{mt}")
    for pid, spec in expected.items():
        got = by_id.get(pid)
        if got is None:
            missing.append(f"missing_prompt:{label}:{pid}")
            continue
        if str(got.get("text", "")) != spec["text"]:
            missing.append(f"prompt_mismatch:{label}:{pid}:text")
        if got.get("use_chat") is not spec["use_chat"]:
            missing.append(f"prompt_mismatch:{label}:{pid}:use_chat")
        if got.get("think") is not spec["think"]:
            missing.append(f"prompt_mismatch:{label}:{pid}:think")
        if caps.get(pid) != spec["max_tokens"]:
            missing.append(f"prompt_budget_mismatch:{label}:{pid}:{got.get('max_tokens')}!={spec['max_tokens']}")
    return caps


def check_cell_prompt_cap_consistency(
    cells_by_id: Dict[str, Dict[str, Any]],
    matrix_prompts: object,
    payload_prompts: object,
) -> List[Dict[str, Any]]:
    """Verify every cell's max_tokens matches its declared prompt cap (preserving prose_seeded__t0.8_receipt)."""
    errors: List[Dict[str, Any]] = []
    prompt_caps: Dict[str, int] = {}
    for label, raw in (("matrix", matrix_prompts), ("prompts", payload_prompts)):
        if not isinstance(raw, list):
            continue
        for p in raw:
            if not isinstance(p, dict) or not p.get("prompt_id"):
                continue
            pid = str(p["prompt_id"])
            mt = p.get("max_tokens")
            if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
                if "max_tokens" in p:
                    errors.append({"error": "invalid_prompt_max_tokens", "source": label, "prompt_id": pid, "max_tokens": mt})
                continue
            if pid in prompt_caps and prompt_caps[pid] != mt:
                errors.append({"error": "prompt_cap_mismatch", "prompt_id": pid, "matrix_cap": prompt_caps[pid], "prompts_cap": mt})
            else:
                prompt_caps[pid] = mt
    for cid, cell in sorted(cells_by_id.items()):
        pid = str(cell.get("prompt_id"))
        if pid not in prompt_caps:
            continue
        p_cap = prompt_caps[pid]
        c_cap = cell.get("max_tokens")
        if cid == "prose_seeded__t0.8_receipt":
            if isinstance(c_cap, bool) or not isinstance(c_cap, int) or c_cap < 1 or c_cap > p_cap:
                errors.append({"error": "cell_prompt_cap_mismatch", "cell_id": cid, "prompt_id": pid, "expected_max": p_cap, "actual": c_cap})
        elif isinstance(c_cap, bool) or not isinstance(c_cap, int) or c_cap != p_cap:
            errors.append({"error": "cell_prompt_cap_mismatch", "cell_id": cid, "prompt_id": pid, "expected": p_cap, "actual": c_cap})
    return errors


def evaluate_full_scope_qualification(
    cells_by_id: Dict[str, Dict[str, Any]],
    repeats: int,
    *,
    profile: object = None,
    matrix_prompts: object = None,
    payload_prompts: object = None,
    effective_caps_by_cell: Optional[Dict[str, int]] = None,
    receipt_pack_path: Optional[Path] = None,
) -> List[str]:
    """Return unmet requirements for a complete default 4-arm sweep from regimes, f32 modes, and effective caps."""
    from . import matrix as m

    pack = receipt_pack_path if receipt_pack_path is not None else m.RECEIPT_PROMPTS_PATH
    missing: List[str] = []
    if repeats < FULL_MIN_REPEATS:
        missing.append(f"repeats={repeats} < {FULL_MIN_REPEATS}")

    eff_profile = profile if profile in PROFILE_BASE_MAX_TOKENS else None
    if eff_profile is None:
        missing.append(f"invalid_profile:{profile!r}")
        eff_profile = "full"

    canon_prompts = _canonical_builtin_prompts(eff_profile, pack)
    m_caps = _check_prompt_list(matrix_prompts, canon_prompts, "matrix", missing)
    p_caps = _check_prompt_list(payload_prompts, canon_prompts, "prompts", missing)
    for pid in sorted(set(m_caps) | set(p_caps)):
        if m_caps.get(pid) != p_caps.get(pid):
            missing.append(f"prompt_budget_mismatch:matrix_vs_prompts:{pid}:{m_caps.get(pid)}!={p_caps.get(pid)}")
    prompt_caps = {pid: m_caps[pid] for pid in set(m_caps) & set(p_caps) if m_caps[pid] == p_caps[pid]}

    _, receipt_max_tokens, receipt_seed, receipt_ctrl_seed = m.load_receipt_prose_seeded(pack)
    base_cap = PROFILE_BASE_MAX_TOKENS[eff_profile]
    receipt_cell_cap = min(base_cap, receipt_max_tokens) if eff_profile == "smoke" else receipt_max_tokens
    req_regimes = m._temperature_regimes(m.DEFAULT_CONF_THRESH, None)
    required_cells: List[Dict[str, Any]] = []
    for pid in m.BUILTIN_PROMPT_IDS:
        for reg in req_regimes:
            is_prose_t08 = pid == "prose_seeded" and reg["key"] == "t0.8"
            required_cells.append(
                {
                    "cell_id": f"{pid}__{reg['key']}",
                    "prompt_id": pid,
                    "temperature": float(reg["temperature"]),
                    "top_p": float(reg["top_p"]),
                    "top_k": int(reg["top_k"]),
                    "min_p": float(reg["min_p"]),
                    "max_tokens": canon_prompts[pid]["max_tokens"],
                    "require_positive_conf": (reg["key"] == "t1.0_conf"),
                    "control_pair": (receipt_seed, receipt_ctrl_seed) if is_prose_t08 else None,
                }
            )
    required_cells.append(
        {
            "cell_id": "prose_seeded__t0.8_receipt",
            "prompt_id": "prose_seeded",
            "temperature": 0.8,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "max_tokens": receipt_cell_cap,
            "require_positive_conf": False,
            "control_pair": (receipt_seed, receipt_ctrl_seed),
        }
    )

    eff_caps = effective_caps_by_cell or {}
    req_ids = set()
    for req in required_cells:
        cid = req["cell_id"]
        req_ids.add(cid)
        cell = cells_by_id.get(cid)
        if cell is None:
            missing.append(f"missing_cell:{cid}")
            continue
        if str(cell.get("prompt_id")) != req["prompt_id"]:
            missing.append(f"param_mismatch:{cid}:prompt_id")
            continue
        for fname in ("temperature", "top_p", "min_p"):
            if not _approx_eq(cell.get(fname), req[fname]):
                missing.append(f"param_mismatch:{cid}:{fname}")
        if is_greedy_temperature(cell.get("temperature")) != is_greedy_temperature(req["temperature"]):
            missing.append(f"param_mismatch:{cid}:temperature_mode")
        if top_p_truncation_enabled(cell.get("top_p")) != top_p_truncation_enabled(req["top_p"]):
            missing.append(f"param_mismatch:{cid}:top_p_mode")
        if min_p_enabled(cell.get("min_p", 0.0)) != min_p_enabled(req["min_p"]):
            missing.append(f"param_mismatch:{cid}:min_p_mode")
        top_k = cell.get("top_k")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k != req["top_k"]:
            missing.append(f"param_mismatch:{cid}:top_k")
        # Enforce exact worker f32 zero/positive confidence-truncation discriminator.
        conf_on = conf_truncation_enabled(cell.get("conf_thresh", 0.0))
        if req["require_positive_conf"]:
            if conf_on is not True:
                missing.append(f"param_mismatch:{cid}:conf_thresh_expected_positive")
        elif conf_on is not False:
            missing.append(f"param_mismatch:{cid}:conf_thresh_expected_0")
        cell_cap = cell.get("max_tokens")
        if isinstance(cell_cap, bool) or not isinstance(cell_cap, int) or cell_cap != req["max_tokens"]:
            missing.append(f"cell_budget_mismatch:{cid}:{cell_cap}!={req['max_tokens']}")
        elif cid in eff_caps and eff_caps[cid] < req["max_tokens"]:
            missing.append(f"context_clamped_budget:{cid}:effective={eff_caps[cid]}<required={req['max_tokens']}")
        seeds = cell.get("seeds") or []
        if req["temperature"] > 0.0 and len(set(seeds)) < FULL_MIN_SAMPLED_SEEDS:
            missing.append(f"insufficient_seeds:{cid}:{len(set(seeds))}<{FULL_MIN_SAMPLED_SEEDS}")
        if req["control_pair"] is not None:
            c0, c1 = req["control_pair"]
            cp = cell.get("control_seed_pair")
            if not isinstance(cp, list) or len(cp) != 2 or tuple(cp) != (c0, c1) or c0 not in seeds or c1 not in seeds:
                missing.append(f"missing_receipt_control_seeds:{cid}:{c0},{c1}")

    for cid, cell in sorted(cells_by_id.items()):
        pid = str(cell.get("prompt_id"))
        c_cap = cell.get("max_tokens")
        if cid != "prose_seeded__t0.8_receipt":
            if pid not in prompt_caps:
                missing.append(f"missing_prompt_cap:{cid}:{pid}")
            elif isinstance(c_cap, bool) or not isinstance(c_cap, int) or c_cap != prompt_caps[pid]:
                missing.append(f"cell_prompt_cap_mismatch:{cid}:{c_cap}!={prompt_caps[pid]}")
        if cid not in req_ids and isinstance(c_cap, int) and not isinstance(c_cap, bool):
            if cid in eff_caps and eff_caps[cid] < c_cap:
                missing.append(f"context_clamped_budget:{cid}:effective={eff_caps[cid]}<declared={c_cap}")

    greedy_prompts = {str(c["prompt_id"]) for c in cells_by_id.values() if is_greedy_temperature(c.get("temperature")) is True}
    sampled_prompts = {str(c["prompt_id"]) for c in cells_by_id.values() if is_greedy_temperature(c.get("temperature")) is False}
    for pid in sorted(sampled_prompts - greedy_prompts):
        missing.append(f"missing_greedy_anchor:{pid}")
    return missing
