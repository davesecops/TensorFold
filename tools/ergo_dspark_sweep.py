#!/usr/bin/env python3
"""Reproducible 4-arm Ergo-dspark temperature-sweep benchmark and parity harness."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bench.ergo_dspark_sweep import analysis, matrix, runtime, synth


def _sanitize_arg(arg: str) -> str:
    return re.sub(r"/(?:Users|home)/[^/\s'\"]+", "<home>", arg)


def _worker_cmd(
    arm: str,
    *,
    fork_worker_bin: Path,
    upstream_worker_bin: Path,
    model_dir: Path,
    draft_dir: Path,
    draft_quant: str,
    upstream_bf16_draft: bool,
    max_context: int,
    force_simd: bool,
) -> List[str]:
    if arm == "upstream-6322":
        cmd = [
            str(upstream_worker_bin),
            "--model",
            str(model_dir),
            "--draft",
            str(draft_dir),
            "--max-context",
            str(max_context),
        ]
        if upstream_bf16_draft:
            cmd.append("--bf16-draft")
    else:
        cmd = [
            str(fork_worker_bin),
            "--mode",
            arm,
            "--model",
            str(model_dir),
            "--max-context",
            str(max_context),
        ]
        if arm != "target-only":
            cmd.extend(["--draft", str(draft_dir), "--draft-quant", draft_quant])
    if force_simd:
        cmd.append("--force-simd")
    return cmd


def _pin_prompts(
    prompts: Sequence[matrix.PromptSpec],
    *,
    fork_cmd: Sequence[str],
    upstream_cmd: Sequence[str],
) -> List[Dict[str, Any]]:
    """Tokenize all prompts on both fork and upstream to pin shared prompt_token_ids and audit tokenizer drift."""
    fork_ids: Dict[str, List[int]] = {}
    upstream_ids: Dict[str, List[int]] = {}
    with runtime.ArmWorkerSession(fork_cmd) as fw:
        for p in prompts:
            resp = fw.request({"cmd": "tokenize", "prompt": p.text, "use_chat": p.use_chat, "think": p.think})
            if not resp.get("ok"):
                raise RuntimeError(f"fork tokenize failed for {p.prompt_id}: {resp}")
            fork_ids[p.prompt_id] = [int(x) for x in resp["prompt_token_ids"]]

    with runtime.ArmWorkerSession(upstream_cmd) as uw:
        for p in prompts:
            resp = uw.request({"cmd": "tokenize", "prompt": p.text, "use_chat": p.use_chat, "think": p.think})
            if not resp.get("ok"):
                raise RuntimeError(f"upstream tokenize failed for {p.prompt_id}: {resp}")
            upstream_ids[p.prompt_id] = [int(x) for x in resp["prompt_token_ids"]]

    pinned: List[Dict[str, Any]] = []
    for p in prompts:
        f_ids = fork_ids[p.prompt_id]
        u_ids = upstream_ids[p.prompt_id]
        pinned.append(
            {
                **p.to_dict(),
                "pinned_prompt_token_ids": f_ids,
                "pinned_prompt_tokens": len(f_ids),
                "pinned_prompt_sha256": matrix.token_sha256(f_ids),
                "upstream_prompt_token_ids": u_ids,
                "upstream_prompt_sha256": matrix.token_sha256(u_ids),
                "native_tokenizer_match": (f_ids == u_ids),
            }
        )
    return pinned


def _run_trial(
    worker: runtime.ArmWorkerSession,
    *,
    arm: str,
    arm_order: Sequence[str],
    round_idx: int,
    cell: matrix.SweepCell,
    seed: int,
    prompt_ids: Sequence[int],
    warmup: bool,
    max_tokens_override: Optional[int] = None,
) -> Dict[str, Any]:
    req = {
        "cmd": "run",
        "prompt_token_ids": list(prompt_ids),
        "max_tokens": int(max_tokens_override if max_tokens_override is not None else cell.max_tokens),
        "temperature": float(cell.temperature),
        "top_p": float(cell.top_p),
        "top_k": int(cell.top_k),
        "min_p": float(cell.min_p),
        "seed": int(seed),
        "conf_thresh": float(cell.conf_thresh),
        "stop_on_eos": True,
    }
    resp = worker.request(req)
    ok = bool(resp.get("ok"))
    return {
        "ok": ok,
        "error": "" if ok else str(resp.get("error") or "unknown_error"),
        "error_detail": "" if ok else str(resp.get("error_detail") or ""),
        "warmup": warmup,
        "arm": arm,
        "arm_order": list(arm_order),
        "round_idx": round_idx,
        "prompt_id": cell.prompt_id,
        "cell_id": cell.cell_id,
        "temperature": cell.temperature,
        "top_p": cell.top_p,
        "top_k": cell.top_k,
        "min_p": cell.min_p,
        "conf_thresh": cell.conf_thresh,
        "seed": int(seed),
        "prompt_token_ids": list(prompt_ids),
        "prompt_tokens": int(resp.get("prompt_tokens", len(prompt_ids))),
        "completion_tokens": int(resp.get("completion_tokens", 0)),
        "rounds": int(resp.get("rounds", 0)),
        "drafts_accepted": int(resp.get("drafts_accepted", 0)),
        "drafts_proposed": int(resp.get("drafts_proposed", 0)),
        "prefill_ms": resp.get("prefill_ms"),
        "decode_ms": resp.get("decode_ms"),
        "wall_ms": resp.get("wall_ms"),
        "tok_per_sec": resp.get("tok_per_sec"),
        "e2e_tok_per_sec": resp.get("e2e_tok_per_sec"),
        "draft_ms": resp.get("draft_ms"),
        "verify_ms": resp.get("verify_ms"),
        "ingest_ms": resp.get("ingest_ms"),
        "token_sha256": str(resp.get("token_sha256") or ""),
        "token_ids": resp.get("token_ids") or [],
    }


def _execute_sweep(
    spec: matrix.MatrixSpec,
    pinned_prompts: Sequence[Dict[str, Any]],
    *,
    cmd_for_arm,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Run paired rotating 4-arm trials strictly one process at a time with explicit warmup exclusion."""
    prompt_ids_by_id = {p["prompt_id"]: p["pinned_prompt_token_ids"] for p in pinned_prompts}
    trials: List[Dict[str, Any]] = []
    arm_ready: Dict[str, Dict[str, Any]] = {}

    if spec.rotation_granularity == "round":
        for round_idx in range(spec.repeats):
            order = matrix.rotated_arms(round_idx, spec.arms)
            for arm in order:
                with runtime.ArmWorkerSession(cmd_for_arm(arm)) as worker:
                    arm_ready[arm] = dict(worker.ready_info)
                    first_cell = spec.cells[0]
                    trials.append(
                        _run_trial(
                            worker,
                            arm=arm,
                            arm_order=order,
                            round_idx=round_idx,
                            cell=first_cell,
                            seed=first_cell.seeds[0],
                            prompt_ids=prompt_ids_by_id[first_cell.prompt_id],
                            warmup=True,
                            max_tokens_override=spec.warmup_tokens,
                        )
                    )
                    for cell in spec.cells:
                        pids = prompt_ids_by_id[cell.prompt_id]
                        for seed in cell.seeds:
                            trials.append(
                                _run_trial(
                                    worker,
                                    arm=arm,
                                    arm_order=order,
                                    round_idx=round_idx,
                                    cell=cell,
                                    seed=seed,
                                    prompt_ids=pids,
                                    warmup=False,
                                )
                            )
    else:
        for cell_idx, cell in enumerate(spec.cells):
            pids = prompt_ids_by_id[cell.prompt_id]
            for round_idx in range(spec.repeats):
                order = matrix.rotated_arms(round_idx + cell_idx, spec.arms)
                for arm in order:
                    with runtime.ArmWorkerSession(cmd_for_arm(arm)) as worker:
                        arm_ready[arm] = dict(worker.ready_info)
                        trials.append(
                            _run_trial(
                                worker,
                                arm=arm,
                                arm_order=order,
                                round_idx=round_idx,
                                cell=cell,
                                seed=cell.seeds[0],
                                prompt_ids=pids,
                                warmup=True,
                                max_tokens_override=spec.warmup_tokens,
                            )
                        )
                        for seed in cell.seeds:
                            trials.append(
                                _run_trial(
                                    worker,
                                    arm=arm,
                                    arm_order=order,
                                    round_idx=round_idx,
                                    cell=cell,
                                    seed=seed,
                                    prompt_ids=pids,
                                    warmup=False,
                                )
                            )
    return trials, arm_ready


def _parse_float_list(raw: Optional[str]) -> Optional[List[float]]:
    if not raw:
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_list(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    return [x.strip() for x in raw.split(",") if x.strip()]


def _cmd_run(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    zig_bin = runtime.resolve_zig_bin(args.zig_bin)
    fork_sha, fork_dirty = runtime.git_info(REPO_ROOT, "HEAD")

    spec = matrix.build_matrix_spec(
        profile=args.profile,
        temperatures=_parse_float_list(args.temperatures),
        prompt_filter=_parse_str_list(args.prompts),
        seeds=_parse_int_list(args.seeds),
        repeats=args.repeats,
        max_tokens=args.max_tokens,
        conf_thresh=args.conf_thresh,
        long_reasoning_tokens=args.long_reasoning_tokens,
        rotation_granularity=args.rotation_granularity,
    )

    lock_env = os.environ.get("TF_GPU_LOCK")
    lock_path_str = args.lock_file or lock_env
    ephemeral_lock_dir = None
    if lock_path_str:
        lock_path = Path(lock_path_str)
        lock_kind = "configured"
    else:
        ephemeral_lock_dir = tempfile.TemporaryDirectory(prefix="tf-sweep-lock-")
        lock_path = Path(ephemeral_lock_dir.name) / "accel.lock"
        lock_kind = "ephemeral"

    synth_tmp = None
    try:
        if args.mode == "synthetic":
            if args.synth_dir:
                synth_root = Path(args.synth_dir)
            else:
                synth_tmp = tempfile.TemporaryDirectory(prefix="tf-sweep-synth-")
                synth_root = Path(synth_tmp.name)
            model_dir, draft_dir = synth.write_synthetic_pair(synth_root)
        else:
            if not args.model or not args.draft:
                raise SystemExit("--model and --draft are required when --mode live")
            model_dir = Path(args.model)
            draft_dir = Path(args.draft)

        with runtime.ExclusiveAccelLock(lock_path, timeout_s=args.lock_timeout) as lock:
            host_before = runtime.collect_host_snapshot()
            fork_arts = runtime.build_fork_artifacts(REPO_ROOT, zig_bin)
            if args.build_force_simd:
                subprocess.run(
                    [zig_bin, "build", "test-dspark", "-Dforce-simd=true"],
                    cwd=REPO_ROOT / "engines" / "mlx_tf",
                    check=True,
                )

            with runtime.UpstreamWorktree(
                REPO_ROOT,
                args.upstream_ref,
                zig_bin,
                wait_timeout_ms=args.upstream_wait_timeout_ms,
                ergo_barrier_fix=args.upstream_ergo_barrier_fix,
                keep_worktree=args.keep_worktree,
            ) as up_wt:
                assert up_wt.worker_bin is not None

                def cmd_for_arm(arm: str) -> List[str]:
                    return _worker_cmd(
                        arm,
                        fork_worker_bin=fork_arts["worker_bin"],
                        upstream_worker_bin=up_wt.worker_bin,
                        model_dir=model_dir,
                        draft_dir=draft_dir,
                        draft_quant=args.draft_quant,
                        upstream_bf16_draft=args.upstream_bf16_draft,
                        max_context=args.max_context,
                        force_simd=args.force_simd,
                    )

                pinned_prompts = _pin_prompts(
                    spec.prompts,
                    fork_cmd=cmd_for_arm("target-only"),
                    upstream_cmd=cmd_for_arm("upstream-6322"),
                )
                trials, arm_ready = _execute_sweep(spec, pinned_prompts, cmd_for_arm=cmd_for_arm)

                if args.check_upstream_pr8_gates:
                    assert up_wt.worktree_dir is not None
                    pr8_audit = runtime.run_upstream_pr8_audit(
                        up_wt.worktree_dir,
                        up_wt.git_sha,
                        zig_bin,
                        run_contract=not args.skip_upstream_contract,
                    )
                else:
                    pr8_audit = {"ran": False, "reason": "not requested (pass --check-upstream-pr8-gates)"}

                host_after = runtime.collect_host_snapshot()

                parity = analysis.evaluate_parity_gates(trials, expected_arms=spec.arms)
                summary = analysis.aggregate_metrics(trials)
                payload: Dict[str, Any] = {
                    "schema": 1,
                    "mode": args.mode,
                    "matrix": spec.to_dict(),
                    "provenance": {
                        "fork_git_sha": fork_sha,
                        "fork_git_dirty": fork_dirty,
                        "upstream_ref": args.upstream_ref,
                        "upstream_git_sha": up_wt.git_sha,
                        "upstream_local_patches": up_wt.local_patches,
                        "draft_quant": args.draft_quant,
                        "upstream_bf16_draft": bool(args.upstream_bf16_draft),
                        "force_simd": bool(args.force_simd),
                        "build_force_simd_checked": bool(args.build_force_simd),
                        "cli_args": [_sanitize_arg(a) for a in raw_argv],
                        "lock": {
                            "exclusive": True,
                            "acquired": lock.acquired,
                            "kind": lock_kind,
                            "path": _sanitize_arg(str(lock_path)) if lock_kind == "configured" else "<ephemeral>",
                        },
                        "binaries": {
                            "fork_mlx_tf_sha256": fork_arts["mlx_tf_sha256"],
                            "fork_sweep_worker_sha256": fork_arts["worker_sha256"],
                            "upstream_mlx_tf_sha256": up_wt.mlx_tf_sha256,
                            "upstream_sweep_worker_sha256": up_wt.worker_sha256,
                        },
                        "checkpoints": {
                            "target": synth.checkpoint_digest(model_dir, hash_full_weights=args.hash_full_weights),
                            "drafter": synth.checkpoint_digest(draft_dir, hash_full_weights=args.hash_full_weights),
                        },
                        "arm_startup": arm_ready,
                        "host_before": host_before,
                        "host_after": host_after,
                    },
                    "prompts": pinned_prompts,
                    "parity": parity,
                    "summary": summary,
                    "upstream_pr8_gates": pr8_audit,
                    "trials": trials,
                }
    finally:
        if synth_tmp is not None:
            synth_tmp.cleanup()
        if ephemeral_lock_dir is not None:
            ephemeral_lock_dir.cleanup()

    md_text = analysis.render_markdown_report(payload)
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_text, encoding="utf-8")
    else:
        print(md_text)

    if not payload["parity"]["passed"]:
        print("PARITY GATE FAILED:", json.dumps(payload["parity"], indent=2), file=sys.stderr)
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    arms = tuple((payload.get("matrix") or {}).get("arms") or matrix.ARM_ORDER)
    parity = analysis.evaluate_parity_gates(payload.get("trials") or [], expected_arms=arms)
    if args.out_md:
        payload["parity"] = parity
        payload["summary"] = analysis.aggregate_metrics(payload.get("trials") or [])
        Path(args.out_md).write_text(analysis.render_markdown_report(payload), encoding="utf-8")
    if not parity["passed"]:
        print(json.dumps(parity, indent=2), file=sys.stderr)
        return 1
    print(f"OK: {parity['measured_trials']} measured trials across {parity['checked_tuples']} tuples passed all gates.")
    return 0


def _cmd_upstream_gates(args: argparse.Namespace) -> int:
    zig_bin = runtime.resolve_zig_bin(args.zig_bin)
    lock_path = Path(args.lock_file) if args.lock_file else None
    with runtime.ExclusiveAccelLock(lock_path, timeout_s=args.lock_timeout):
        with runtime.UpstreamWorktree(
            REPO_ROOT, args.upstream_ref, zig_bin, keep_worktree=args.keep_worktree
        ) as up_wt:
            assert up_wt.worktree_dir is not None
            audit = runtime.run_upstream_pr8_audit(
                up_wt.worktree_dir,
                up_wt.git_sha,
                zig_bin,
                run_contract=not args.skip_contract,
            )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(audit, indent=2))
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    target_dir, draft_dir = synth.write_synthetic_pair(Path(args.out_dir))
    print(json.dumps({"target_dir": str(target_dir), "draft_dir": str(draft_dir)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the 4-arm Ergo-dspark temperature-sweep harness")
    r.add_argument("--mode", choices=("synthetic", "live"), default="synthetic")
    r.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    r.add_argument("--model", help="target Ergo checkpoint directory (required for --mode live)")
    r.add_argument("--draft", help="Ergo-dspark drafter checkpoint directory (required for --mode live)")
    r.add_argument("--synth-dir", help="directory for generated synthetic weights (defaults to tempdir)")
    r.add_argument("--draft-quant", choices=("bf16", "qk4"), default="bf16")
    r.add_argument("--upstream-ref", default="80f66f0c6", help="upstream commit/ref for Arm D (#6322)")
    r.add_argument("--upstream-bf16-draft", action="store_true", help="enable bf16_weights=true on Arm D")
    r.add_argument("--upstream-wait-timeout-ms", type=int, default=None, help="optional local Arm D waitIdle ms override")
    r.add_argument(
        "--upstream-ergo-barrier-fix",
        action="store_true",
        help="apply isolated ergo_tg_sum_256 trailing barrier fix in Arm D worktree and log diff in provenance",
    )
    r.add_argument("--max-context", type=int, default=2048)
    r.add_argument("--lock-file", help="path to exclusive accelerator flock file (defaults to TF_GPU_LOCK or ephemeral)")
    r.add_argument("--lock-timeout", type=float, default=60.0)
    r.add_argument("--force-simd", action="store_true", help="pass --force-simd (Metal 3.1 SIMD fallback) to all arms")
    r.add_argument("--build-force-simd", action="store_true", help="also run zig build test-dspark -Dforce-simd=true")
    r.add_argument("--temperatures", help="comma-separated temperature subset, e.g. 0.0,0.2,0.6,0.8,1.0")
    r.add_argument("--prompts", help="comma-separated prompt ID subset")
    r.add_argument("--seeds", help="comma-separated seed list (at least 2 distinct)")
    r.add_argument("--repeats", type=int, default=None, help="paired rotating repeats per cell (default: 3)")
    r.add_argument("--max-tokens", type=int, default=None)
    r.add_argument("--conf-thresh", type=float, default=matrix.DEFAULT_CONF_THRESH)
    r.add_argument("--long-reasoning-tokens", type=int, default=0, help="optional 256-512 token --think cell")
    r.add_argument("--rotation-granularity", choices=("round", "cell"), default="round")
    r.add_argument("--hash-full-weights", action="store_true")
    r.add_argument("--check-upstream-pr8-gates", action="store_true")
    r.add_argument("--skip-upstream-contract", action="store_true")
    r.add_argument("--out-json", help="output JSON path")
    r.add_argument("--out-md", help="output Markdown report path")
    r.add_argument("--zig-bin", help="path to Zig 0.17.0 binary")
    r.add_argument("--keep-worktree", action="store_true")

    v = sub.add_parser("verify", help="re-verify parity and negative controls on a saved sweep JSON")
    v.add_argument("json_path")
    v.add_argument("--out-md", help="optional path to re-render Markdown report")

    u = sub.add_parser("upstream-gates", help="run PR #8 macOS base-branch test and contract audit on upstream Arm D")
    u.add_argument("--upstream-ref", default="80f66f0c6")
    u.add_argument("--skip-contract", action="store_true")
    u.add_argument("--lock-file", help="optional exclusive accelerator lock path")
    u.add_argument("--lock-timeout", type=float, default=60.0)
    u.add_argument("--out-json", help="output JSON path")
    u.add_argument("--zig-bin", help="path to Zig 0.17.0 binary")
    u.add_argument("--keep-worktree", action="store_true")

    s = sub.add_parser("synth", help="write deterministic synthetic Ergo + Ergo-dspark checkpoints")
    s.add_argument("--out-dir", required=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)
    if args.cmd == "run":
        return _cmd_run(args, raw)
    if args.cmd == "verify":
        return _cmd_verify(args)
    if args.cmd == "upstream-gates":
        return _cmd_upstream_gates(args)
    if args.cmd == "synth":
        return _cmd_synth(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
