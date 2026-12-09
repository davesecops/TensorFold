#!/usr/bin/env python3
"""Reproducible 4-arm Ergo-dspark temperature-sweep benchmark and parity harness."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.bench.ergo_dspark_sweep import analysis, matrix, pr8_audit, runtime, synth


@dataclass(frozen=True)
class WorkerConfig:
    """Bundled paths and runtime flags for launching one arm's isolated sweep worker."""

    fork_worker_bin: Path
    upstream_worker_bin: Path
    model_dir: Path
    draft_dir: Path
    fork_draft_quant: str
    upstream_draft_quant: str
    max_context: int
    force_simd: bool

    def cmd_for_arm(self, arm: str) -> List[str]:
        if arm == "upstream-6322":
            cmd = [str(self.upstream_worker_bin), "--model", str(self.model_dir), "--draft", str(self.draft_dir), "--max-context", str(self.max_context)]
            if self.upstream_draft_quant == "bf16":
                cmd.append("--bf16-draft")
        else:
            cmd = [str(self.fork_worker_bin), "--mode", arm, "--model", str(self.model_dir), "--max-context", str(self.max_context)]
            if arm != "target-only":
                cmd.extend(["--draft", str(self.draft_dir), "--draft-quant", self.fork_draft_quant])
        if self.force_simd:
            cmd.append("--force-simd")
        return cmd


    def tokenize_cmd(self, which: str) -> List[str]:
        if which == "upstream":
            return [str(self.upstream_worker_bin), "--model", str(self.model_dir), "--tokenize-only"]
        return [str(self.fork_worker_bin), "--mode", "target-only", "--model", str(self.model_dir), "--tokenize-only"]


def _tokenize_all(cmd: Sequence[str], prompts: Sequence[matrix.PromptSpec], label: str) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    with runtime.ArmWorkerSession(cmd) as worker:
        for p in prompts:
            resp = worker.request({"cmd": "tokenize", "prompt": p.text, "use_chat": p.use_chat, "think": p.think})
            if not resp.get("ok"):
                raise RuntimeError(f"{label} tokenize failed for {p.prompt_id}: {resp}")
            out[p.prompt_id] = [int(x) for x in resp["prompt_token_ids"]]
    return out


def _pin_prompts(prompts: Sequence[matrix.PromptSpec], cfg: WorkerConfig) -> List[Dict[str, Any]]:
    """Tokenize all prompts on both fork and upstream (CPU-only) to pin shared prompt_token_ids."""
    fork_ids = _tokenize_all(cfg.tokenize_cmd("fork"), prompts, "fork")
    upstream_ids = _tokenize_all(cfg.tokenize_cmd("upstream"), prompts, "upstream")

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


def _trial_record(
    resp: Dict[str, Any],
    *,
    arm: str,
    arm_order: Sequence[str],
    round_idx: int,
    cell: matrix.SweepCell,
    seed: int,
    prompt_ids: Sequence[int],
    warmup: bool,
) -> Dict[str, Any]:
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
        "control_seed_pair": list(cell.control_seed_pair) if cell.control_seed_pair else None,
        "seed": int(seed),
        "prompt_token_ids": list(prompt_ids),
        "prompt_tokens": int(resp.get("prompt_tokens", len(prompt_ids))),
        "max_context": resp.get("max_context"),
        "requested_max_tokens": resp.get("requested_max_tokens"),
        "effective_max_tokens": resp.get("effective_max_tokens"),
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
    return _trial_record(
        resp,
        arm=arm,
        arm_order=arm_order,
        round_idx=round_idx,
        cell=cell,
        seed=seed,
        prompt_ids=prompt_ids,
        warmup=warmup,
    )


def _run_arm_session(
    cmd: Sequence[str],
    *,
    arm: str,
    arm_order: Sequence[str],
    round_idx: int,
    cells: Sequence[matrix.SweepCell],
    prompt_ids_by_id: Dict[str, List[int]],
    warmup_tokens: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one single-process arm session, cleanly recording startup or mid-run GpuTimeout failures."""
    out: List[Dict[str, Any]] = []
    try:
        with runtime.ArmWorkerSession(cmd) as worker:
            ready = dict(worker.ready_info)
            first_cell = cells[0]
            out.append(
                _run_trial(
                    worker,
                    arm=arm,
                    arm_order=arm_order,
                    round_idx=round_idx,
                    cell=first_cell,
                    seed=first_cell.seeds[0],
                    prompt_ids=prompt_ids_by_id[first_cell.prompt_id],
                    warmup=True,
                    max_tokens_override=warmup_tokens,
                )
            )
            for cell in cells:
                pids = prompt_ids_by_id[cell.prompt_id]
                for seed in cell.seeds:
                    if not worker.alive:
                        fail = {"ok": False, "error": "SkippedAfterWorkerExit", "error_detail": f"preceded by {worker.last_error or 'WorkerExited'}"}
                        out.append(_trial_record(fail, arm=arm, arm_order=arm_order, round_idx=round_idx, cell=cell, seed=seed, prompt_ids=pids, warmup=False))
                        continue
                    out.append(_run_trial(worker, arm=arm, arm_order=arm_order, round_idx=round_idx, cell=cell, seed=seed, prompt_ids=pids, warmup=False))
            return out, ready
    except RuntimeError as exc:
        err_msg = str(exc)
        err_code = "GpuTimeout" if "GpuTimeout" in err_msg else "StartupFailed"
        fail_resp = {"ok": False, "error": err_code, "error_detail": runtime.sanitize_text(err_msg)}
        for cell in cells:
            pids = prompt_ids_by_id[cell.prompt_id]
            for seed in cell.seeds:
                out.append(_trial_record(fail_resp, arm=arm, arm_order=arm_order, round_idx=round_idx, cell=cell, seed=seed, prompt_ids=pids, warmup=False))
        return out, {"ready": False, "error": err_code, "error_detail": runtime.sanitize_text(err_msg)}


def _execute_sweep(
    spec: matrix.MatrixSpec,
    pinned_prompts: Sequence[Dict[str, Any]],
    cfg: WorkerConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Run paired rotating 4-arm trials strictly one process at a time with explicit warmup exclusion."""
    prompt_ids_by_id = {p["prompt_id"]: p["pinned_prompt_token_ids"] for p in pinned_prompts}
    trials: List[Dict[str, Any]] = []
    arm_ready: Dict[str, Dict[str, Any]] = {}

    if spec.rotation_granularity == "round":
        batches = [(r, matrix.rotated_arms(r, spec.arms), spec.cells) for r in range(spec.repeats)]
    else:
        batches = [
            (r, matrix.rotated_arms(r + ci, spec.arms), (cell,))
            for ci, cell in enumerate(spec.cells)
            for r in range(spec.repeats)
        ]

    for round_idx, order, cells in batches:
        for arm in order:
            arm_trials, ready = _run_arm_session(
                cfg.cmd_for_arm(arm),
                arm=arm,
                arm_order=order,
                round_idx=round_idx,
                cells=cells,
                prompt_ids_by_id=prompt_ids_by_id,
                warmup_tokens=spec.warmup_tokens,
            )
            trials.extend(arm_trials)
            arm_ready[arm] = ready
    return trials, arm_ready


def _parse_float_list(raw: Optional[str]) -> Optional[List[float]]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()] if raw else None


def _parse_seed_list(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    out: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            val = int(tok, 10)
        except ValueError as exc:
            raise ValueError(f"invalid integer seed: {tok!r}") from exc
        out.append(matrix.validate_seed(val))
    return out


def _parse_str_list(raw: Optional[str]) -> Optional[List[str]]:
    return [x.strip() for x in raw.split(",") if x.strip()] if raw else None


def _cmd_run(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    # Validate CLI arguments and matrix/seed bounds upfront before acquiring locks or launching builds.
    try:
        parsed_seeds = _parse_seed_list(args.seeds)
        spec = matrix.build_matrix_spec(
            profile=args.profile,
            temperatures=_parse_float_list(args.temperatures),
            prompt_filter=_parse_str_list(args.prompts),
            seeds=parsed_seeds,
            repeats=args.repeats,
            max_tokens=args.max_tokens,
            conf_thresh=args.conf_thresh,
            long_reasoning_tokens=args.long_reasoning_tokens,
            rotation_granularity=args.rotation_granularity,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.max_context < 1:
        print("ERROR: --max-context must be >= 1", file=sys.stderr)
        return 2
    if args.mode == "live" and (not args.model or not args.draft):
        print("ERROR: --model and --draft are required when --mode live", file=sys.stderr)
        return 2

    zig_bin = runtime.resolve_zig_bin(args.zig_bin)
    fork_sha, fork_dirty = runtime.git_info(REPO_ROOT, "HEAD")
    lock_path, lock_kind = runtime.resolve_lock_path(args.lock_file)
    upstream_draft_quant = args.draft_quant if args.upstream_draft_quant == "match" else args.upstream_draft_quant
    hash_full = not args.fast_checkpoint_fingerprint

    synth_tmp = None
    try:
        with runtime.ExclusiveAccelLock(lock_path, timeout_s=args.lock_timeout) as lock:
            if args.mode == "synthetic":
                if args.synth_dir:
                    synth_root = Path(args.synth_dir)
                else:
                    synth_tmp = tempfile.TemporaryDirectory(prefix="tf-sweep-synth-")
                    synth_root = Path(synth_tmp.name)
                try:
                    model_dir, draft_dir = synth.write_synthetic_pair(synth_root)
                except FileExistsError as exc:
                    print(f"ERROR: {exc}", file=sys.stderr)
                    return 1
            else:
                model_dir = Path(args.model)
                draft_dir = Path(args.draft)

            host_before = runtime.collect_host_snapshot()
            fork_arts = runtime.build_fork_artifacts(REPO_ROOT, zig_bin)
            if args.build_force_simd:
                runtime.run_bounded(
                    [zig_bin, "build", "test-dspark", "-Dforce-simd=true"],
                    REPO_ROOT / "engines" / "mlx_tf",
                    900.0,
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
                wcfg = WorkerConfig(
                    fork_worker_bin=fork_arts["worker_bin"],
                    upstream_worker_bin=up_wt.worker_bin,
                    model_dir=model_dir,
                    draft_dir=draft_dir,
                    fork_draft_quant=args.draft_quant,
                    upstream_draft_quant=upstream_draft_quant,
                    max_context=args.max_context,
                    force_simd=args.force_simd,
                )
                pinned_prompts = _pin_prompts(spec.prompts, wcfg)
                trials, arm_ready = _execute_sweep(spec, pinned_prompts, wcfg)

                if args.check_upstream_pr8_gates:
                    assert up_wt.worktree_dir is not None
                    up_wt.revert_local_patches()
                    pr8_result = pr8_audit.run_upstream_pr8_audit(
                        up_wt.worktree_dir,
                        up_wt.git_sha,
                        zig_bin,
                        run_contract=not args.skip_upstream_contract,
                    )
                else:
                    pr8_result = {"ran": False, "reason": "not requested (pass --check-upstream-pr8-gates)"}

                host_after = runtime.collect_host_snapshot()
                target_digest = synth.checkpoint_digest(model_dir, hash_full_weights=hash_full)
                drafter_digest = synth.checkpoint_digest(draft_dir, hash_full_weights=hash_full)
                ckpt_authoritative = bool(target_digest["authoritative"] and drafter_digest["authoritative"])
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
                        "fork_draft_quant": args.draft_quant,
                        "upstream_draft_quant": upstream_draft_quant,
                        "force_simd": bool(args.force_simd),
                        "max_context": int(args.max_context),
                        "build_force_simd_checked": bool(args.build_force_simd),
                        "cli_args": [runtime.sanitize_text(a) for a in raw_argv],
                        "lock": {
                            "exclusive": True,
                            "acquired": lock.acquired,
                            "kind": lock_kind,
                            "path": runtime.sanitize_text(str(lock_path)),
                        },
                        "binaries": {
                            "fork_mlx_tf_sha256": fork_arts["mlx_tf_sha256"],
                            "fork_sweep_worker_sha256": fork_arts["worker_sha256"],
                            "upstream_mlx_tf_sha256": up_wt.mlx_tf_sha256,
                            "upstream_sweep_worker_sha256": up_wt.worker_sha256,
                        },
                        "checkpoint_digest_authoritative": ckpt_authoritative,
                        "checkpoints": {
                            "target": target_digest,
                            "drafter": drafter_digest,
                        },
                        "arm_startup": arm_ready,
                        "host_before": host_before,
                        "host_after": host_after,
                    },
                    "prompts": pinned_prompts,
                    "parity": {},
                    "summary": summary,
                    "upstream_pr8_gates": pr8_result,
                    "trials": trials,
                }
                payload["parity"] = analysis.validate_receipt(payload)
    finally:
        if synth_tmp is not None:
            synth_tmp.cleanup()

    md_text = analysis.render_markdown_report(payload)
    if args.out_json:
        runtime.write_text_atomic(Path(args.out_json), json.dumps(payload, indent=2) + "\n")
    if args.out_md:
        runtime.write_text_atomic(Path(args.out_md), md_text)
    else:
        print(md_text)

    if not payload["parity"]["passed"]:
        print("PARITY GATE FAILED:", json.dumps(payload["parity"], indent=2), file=sys.stderr)
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    parity = analysis.validate_receipt(payload)
    if args.out_md:
        payload["parity"] = parity
        payload["summary"] = analysis.aggregate_metrics(payload.get("trials") or [])
        runtime.write_text_atomic(Path(args.out_md), analysis.render_markdown_report(payload))
    if not parity["passed"]:
        print(json.dumps(parity, indent=2), file=sys.stderr)
        return 1
    if args.require_full and not parity.get("full_4arm_qualified"):
        print("FAILED: receipt is a scoped subset, not a complete full default 4-arm sweep.", file=sys.stderr)
        print(json.dumps(parity, indent=2), file=sys.stderr)
        return 1
    if parity.get("full_4arm_qualified"):
        print(
            f"OK [full_4arm]: {parity['measured_trials']}/{parity['expected_measured_trials']} measured trials "
            f"across {parity['checked_tuples']} tuples passed all gates (complete default 4-arm sweep)."
        )
    else:
        raw_missing = parity.get("full_scope_missing") or []
        missing = ", ".join(raw_missing[:6]) + (f" (+{len(raw_missing) - 6} more)" if len(raw_missing) > 6 else "")
        print(
            f"OK [scoped_4arm]: {parity['measured_trials']}/{parity['expected_measured_trials']} measured trials "
            f"across {parity['checked_tuples']} tuples passed subset gates "
            f"(not a full default 4-arm sweep; unmet: {missing})."
        )
    return 0


def _cmd_upstream_gates(args: argparse.Namespace) -> int:
    zig_bin = runtime.resolve_zig_bin(args.zig_bin)
    lock_path, _ = runtime.resolve_lock_path(args.lock_file)
    with runtime.ExclusiveAccelLock(lock_path, timeout_s=args.lock_timeout):
        with runtime.UpstreamWorktree(
            REPO_ROOT, args.upstream_ref, zig_bin, keep_worktree=args.keep_worktree, build_worker=False
        ) as up_wt:
            assert up_wt.worktree_dir is not None
            audit = pr8_audit.run_upstream_pr8_audit(
                up_wt.worktree_dir,
                up_wt.git_sha,
                zig_bin,
                run_contract=not args.skip_contract,
            )
    if args.out_json:
        runtime.write_text_atomic(Path(args.out_json), json.dumps(audit, indent=2) + "\n")
    else:
        print(json.dumps(audit, indent=2))
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    try:
        target_dir, draft_dir = synth.write_synthetic_pair(Path(args.out_dir))
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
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
    r.add_argument("--upstream-draft-quant", choices=("match", "bf16", "qk4"), default="match")
    r.add_argument("--upstream-wait-timeout-ms", type=int, default=None, help="optional local Arm D waitIdle ms override")
    r.add_argument(
        "--upstream-ergo-barrier-fix",
        action="store_true",
        help="apply isolated ergo_tg_sum_256 trailing barrier fix in Arm D worktree and log diff in provenance",
    )
    r.add_argument("--max-context", type=int, default=2048)
    r.add_argument("--lock-file", help="exclusive accelerator flock path (defaults to TF_GPU_LOCK or shared temp lock)")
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
    r.add_argument(
        "--hash-full-weights",
        action="store_true",
        default=True,
        help="compute authoritative full-byte SHA-256 checkpoint digests (default)",
    )
    r.add_argument(
        "--fast-checkpoint-fingerprint",
        action="store_true",
        help="opt into non-authoritative head/tail 1 MiB shard fingerprinting (flagged in JSON and Markdown reports)",
    )
    r.add_argument("--check-upstream-pr8-gates", action="store_true")
    r.add_argument("--skip-upstream-contract", action="store_true")
    r.add_argument("--out-json", help="output JSON path")
    r.add_argument("--out-md", help="output Markdown report path")
    r.add_argument("--zig-bin", help="path to Zig 0.17.0 binary")
    r.add_argument("--keep-worktree", action="store_true")

    v = sub.add_parser("verify", help="re-verify parity and negative controls on a saved sweep JSON")
    v.add_argument("json_path")
    v.add_argument("--out-md", help="optional path to re-render Markdown report")
    v.add_argument("--require-full", action="store_true", help="exit nonzero unless receipt qualifies as full_4arm")

    u = sub.add_parser("upstream-gates", help="run PR #8 macOS base-branch test and contract audit on upstream Arm D")
    u.add_argument("--upstream-ref", default="80f66f0c6")
    u.add_argument("--skip-contract", action="store_true")
    u.add_argument("--lock-file", help="exclusive accelerator lock path (defaults to TF_GPU_LOCK or shared temp lock)")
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
    try:
        with runtime.CancellationGuard():
            if args.cmd == "run":
                return _cmd_run(args, raw)
            if args.cmd == "verify":
                return _cmd_verify(args)
            if args.cmd == "upstream-gates":
                return _cmd_upstream_gates(args)
            if args.cmd == "synth":
                return _cmd_synth(args)
            return 2
    except runtime.TerminationSignal as exc:
        return 128 + exc.signum


if __name__ == "__main__":
    sys.exit(main())
