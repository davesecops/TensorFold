#!/usr/bin/env python3
"""QA regression tests for receipt parity, signal reaping, synth safety, seeds, digests, Arm D phases, and PR #8."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from tools import ergo_dspark_sweep as cli
from tools.bench.ergo_dspark_sweep import analysis, matrix, pr8_audit, runtime, synth

REPO_ROOT = Path(__file__).resolve().parents[1]
FORK_WORKER_BIN = REPO_ROOT / "engines" / "mlx_tf" / "zig-out" / "bin" / "mlx_tf_sweep_worker"


def _build_full_receipt(spec: matrix.MatrixSpec) -> dict:
    """Build a valid canonical 4-arm receipt payload matching spec."""
    pins = {p.prompt_id: [65 + i, 66 + i, 67 + i] for i, p in enumerate(spec.prompts)}
    prompts_payload = [
        {
            **p.to_dict(),
            "pinned_prompt_token_ids": pins[p.prompt_id],
            "pinned_prompt_tokens": len(pins[p.prompt_id]),
            "pinned_prompt_sha256": matrix.token_sha256(pins[p.prompt_id]),
            "upstream_prompt_token_ids": pins[p.prompt_id],
            "upstream_prompt_sha256": matrix.token_sha256(pins[p.prompt_id]),
            "native_tokenizer_match": True,
        }
        for p in spec.prompts
    ]
    trials = []
    for r in range(spec.repeats):
        for cell in spec.cells:
            for si, seed in enumerate(cell.seeds):
                toks = [1, 2, 3, 4] if cell.temperature == 0.0 else [20 + si * 3, 21 + si * 3, 22, 23]
                sha = matrix.token_sha256(toks)
                for arm in spec.arms:
                    trials.append(
                        {
                            "ok": True, "error": "", "warmup": False, "arm": arm,
                            "arm_order": list(matrix.rotated_arms(r, spec.arms)), "round_idx": r,
                            "prompt_id": cell.prompt_id, "cell_id": cell.cell_id,
                            "temperature": cell.temperature, "top_p": cell.top_p, "top_k": cell.top_k,
                            "min_p": cell.min_p, "conf_thresh": cell.conf_thresh,
                            "control_seed_pair": list(cell.control_seed_pair) if cell.control_seed_pair else None,
                            "seed": seed, "prompt_token_ids": list(pins[cell.prompt_id]),
                            "prompt_tokens": len(pins[cell.prompt_id]), "completion_tokens": len(toks),
                            "rounds": 2, "drafts_accepted": 0 if arm == "target-only" else 2,
                            "drafts_proposed": 0 if arm == "target-only" else 3,
                            "prefill_ms": 10.0, "decode_ms": 50.0, "wall_ms": 60.0,
                            "tok_per_sec": 80.0, "e2e_tok_per_sec": 66.67,
                            "draft_ms": None if arm == "target-only" else 4.0,
                            "verify_ms": None if arm == "target-only" else 30.0,
                            "ingest_ms": None if arm == "target-only" else 1.5,
                            "token_sha256": sha, "token_ids": list(toks),
                        }
                    )
    payload = {
        "schema": 1,
        "mode": "synthetic",
        "matrix": spec.to_dict(),
        "prompts": prompts_payload,
        "provenance": {"checkpoints": {"target": {"authoritative": True, "digest_mode": "full_sha256"}}},
        "trials": trials,
    }
    payload["parity"] = analysis.validate_receipt(payload)
    payload["summary"] = analysis.aggregate_metrics(trials)
    return payload


class ReceiptValidationQATests(unittest.TestCase):
    def _verify_cli(self, payload: dict) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "ergo_dspark_sweep.py"), "verify", str(p)],
                capture_output=True,
                text=True,
            )

    def test_intact_full_and_scoped_receipts_pass_with_scope_and_control_status(self):
        full_spec = matrix.build_matrix_spec(profile="smoke", repeats=3)
        full_payload = _build_full_receipt(full_spec)
        self.assertTrue(full_payload["parity"]["passed"])
        self.assertTrue(full_payload["parity"]["fork_3arm_passed"])
        self.assertEqual(full_payload["parity"]["scope"], "full_4arm")
        self.assertEqual(full_payload["parity"]["controls_checked"]["greedy_divergence"], "checked")
        self.assertEqual(self._verify_cli(full_payload).returncode, 0)

        scoped_spec = matrix.build_matrix_spec(
            profile="smoke", temperatures=[0.8], prompt_filter=["prose_seeded"], repeats=1
        )
        scoped_payload = _build_full_receipt(scoped_spec)
        self.assertTrue(scoped_payload["parity"]["passed"])
        self.assertEqual(scoped_payload["parity"]["scope"], "scoped_4arm")
        self.assertEqual(
            scoped_payload["parity"]["controls_checked"]["greedy_divergence"],
            "unavailable_scoped_no_greedy_cell",
        )
        self.assertEqual(self._verify_cli(scoped_payload).returncode, 0)

    def test_corrupted_receipts_fail_closed_across_every_tamper_mode(self):
        spec = matrix.build_matrix_spec(
            profile="smoke", temperatures=[0.0, 0.8], prompt_filter=["prose_seeded"], repeats=2
        )
        base = _build_full_receipt(spec)

        # 1. Remove a single row.
        p1 = copy.deepcopy(base)
        p1["trials"].pop(0)
        r1 = analysis.validate_receipt(p1)
        self.assertFalse(r1["passed"])
        self.assertTrue(r1["missing_trials"])
        self.assertNotEqual(self._verify_cli(p1).returncode, 0)

        # 2. Remove an entire repeat and all sampled rows (mirrors reviewer jq repro).
        p2 = copy.deepcopy(base)
        p2["trials"] = [t for t in p2["trials"] if t["round_idx"] == 0 and t["temperature"] == 0.0]
        r2 = analysis.validate_receipt(p2)
        self.assertFalse(r2["passed"])
        self.assertTrue(r2["missing_trials"])
        self.assertNotEqual(self._verify_cli(p2).returncode, 0)

        # 3. Remove an entire tuple (one cell_id + seed across all arms/rounds).
        p3 = copy.deepcopy(base)
        p3["trials"] = [t for t in p3["trials"] if not (t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 424242)]
        r3 = analysis.validate_receipt(p3)
        self.assertFalse(r3["passed"])
        self.assertTrue(r3["missing_trials"])

        # 4. Remove a control seed from matrix.cells and trials.
        p4 = copy.deepcopy(base)
        for c in p4["matrix"]["cells"]:
            if c["cell_id"] == "prose_seeded__t0.8":
                c["seeds"] = [s for s in c["seeds"] if s != 989898]
        p4["trials"] = [t for t in p4["trials"] if not (t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 989898)]
        r4 = analysis.validate_receipt(p4)
        self.assertFalse(r4["passed"])
        self.assertTrue(r4["control_design_errors"])

        # 5. Remove token_ids array from a trial.
        p5 = copy.deepcopy(base)
        del p5["trials"][0]["token_ids"]
        r5 = analysis.validate_receipt(p5)
        self.assertFalse(r5["passed"])
        self.assertTrue(any(m["kind"] == "missing_token_ids" for m in r5["mismatches"]))

        # 6. Duplicate a row.
        p6 = copy.deepcopy(base)
        p6["trials"].append(copy.deepcopy(p6["trials"][0]))
        r6 = analysis.validate_receipt(p6)
        self.assertFalse(r6["passed"])
        self.assertTrue(r6["duplicate_trials"])

        # 7. Change all copies of a prompt's prompt_token_ids in trials (must fail against saved prompt pin).
        p7 = copy.deepcopy(base)
        for t in p7["trials"]:
            t["prompt_token_ids"] = [9, 9, 9]
        r7 = analysis.validate_receipt(p7)
        self.assertFalse(r7["passed"])
        self.assertTrue(r7["prompt_pin_failures"])

        # 8. Narrow matrix.arms to target-only with 1 row.
        p8 = copy.deepcopy(base)
        p8["matrix"]["arms"] = ["target-only"]
        p8["trials"] = [t for t in p8["trials"] if t["arm"] == "target-only"][:1]
        r8 = analysis.validate_receipt(p8)
        self.assertFalse(r8["passed"])
        self.assertFalse(r8["fork_3arm_passed"])
        self.assertTrue(r8["arm_list_errors"])
        self.assertNotEqual(self._verify_cli(p8).returncode, 0)

        # 9. Tamper sampling parameters, completion_tokens, and malformed null temperature.
        p9 = copy.deepcopy(base)
        p9["trials"][0]["temperature"] = 0.99
        p9["trials"][1]["completion_tokens"] = 999
        r9 = analysis.validate_receipt(p9)
        self.assertFalse(r9["passed"])
        self.assertTrue(r9["param_mismatches"])
        self.assertTrue(any(m["kind"] == "completion_count_mismatch" for m in r9["mismatches"]))

        p10 = copy.deepcopy(base)
        p10["matrix"]["cells"][0]["temperature"] = None
        p10["matrix"]["arms"] = 123
        r10 = analysis.validate_receipt(p10)
        self.assertFalse(r10["passed"])
        self.assertTrue(r10["arm_list_errors"])
        self.assertTrue(r10["control_design_errors"])

    def test_upstream_only_prompt_pin_corruption_keeps_fork_3arm_verdict_passing(self):
        spec = matrix.build_matrix_spec(
            profile="smoke", temperatures=[0.0, 0.8], prompt_filter=["prose_seeded"], repeats=2
        )
        payload = _build_full_receipt(spec)
        for t in payload["trials"]:
            if t["arm"] == "upstream-6322":
                t["prompt_token_ids"] = [1, 1, 1]
                break
        rep = analysis.validate_receipt(payload)
        self.assertFalse(rep["passed"])
        self.assertTrue(rep["fork_3arm_passed"], rep)
        self.assertEqual(len(rep["prompt_pin_failures"]), 1)
        self.assertEqual(rep["prompt_pin_failures"][0]["arm"], "upstream-6322")


class CancellationAndReapingQATests(unittest.TestCase):
    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def _run_sigterm_scenario(self, stage: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_path = td_path / "gpu.lock"
            pid_file = td_path / "worker.pid"
            grand_pid_file = td_path / "grand.pid"
            worker_py = td_path / "worker.py"
            if stage == "startup":
                worker_py.write_text(
                    "import os, time\n"
                    f"from pathlib import Path\n"
                    f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                    "time.sleep(40)\n",
                    encoding="utf-8",
                )
                parent_body = (
                    f"with runtime.ExclusiveAccelLock(Path({str(lock_path)!r}), timeout_s=5.0):\n"
                    f"    with runtime.ArmWorkerSession([sys.executable, {str(worker_py)!r}], startup_timeout_s=50.0):\n"
                    "        pass\n"
                )
            elif stage == "mid_request":
                worker_py.write_text(
                    "import json, os, subprocess, sys, time\n"
                    "from pathlib import Path\n"
                    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(40)'])\n"
                    f"Path({str(grand_pid_file)!r}).write_text(str(g.pid))\n"
                    f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                    "sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush()\n"
                    "_ = sys.stdin.readline()\n"
                    "time.sleep(40)\n",
                    encoding="utf-8",
                )
                parent_body = (
                    f"with runtime.ExclusiveAccelLock(Path({str(lock_path)!r}), timeout_s=5.0):\n"
                    f"    with runtime.ArmWorkerSession([sys.executable, {str(worker_py)!r}], startup_timeout_s=5.0, request_timeout_s=50.0) as w:\n"
                    "        sys.stdout.write('IN_REQUEST\\n'); sys.stdout.flush()\n"
                    "        w.request({'cmd': 'run'})\n"
                )
            else:
                worker_py.write_text(
                    "import os, time\n"
                    "from pathlib import Path\n"
                    f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                    "time.sleep(40)\n",
                    encoding="utf-8",
                )
                parent_body = (
                    f"with runtime.ExclusiveAccelLock(Path({str(lock_path)!r}), timeout_s=5.0):\n"
                    f"    runtime.run_bounded([sys.executable, {str(worker_py)!r}], Path({str(td_path)!r}), 50.0)\n"
                )

            parent_py = td_path / "parent.py"
            parent_py.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from tools.bench.ergo_dspark_sweep import runtime\n"
                "try:\n"
                "    with runtime.CancellationGuard():\n"
                + "\n".join("        " + ln for ln in parent_body.splitlines())
                + "\nexcept runtime.TerminationSignal as exc:\n"
                "    sys.exit(128 + exc.signum)\n",
                encoding="utf-8",
            )

            proc = subprocess.Popen(
                [sys.executable, str(parent_py)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(pid_file.exists(), f"child pid file never appeared in stage={stage}")
            if stage == "mid_request":
                self.assertEqual(proc.stdout.readline().strip(), "IN_REQUEST")
                time.sleep(0.1)
            worker_pid = int(pid_file.read_text(encoding="utf-8").strip())
            grand_pid = int(grand_pid_file.read_text(encoding="utf-8").strip()) if grand_pid_file.exists() else None

            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=10.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            self.assertEqual(rc, 128 + signal.SIGTERM)

            # Immediately acquire the lock as a competing process; old child (and grandchild) must already be gone.
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=0.2) as lk:
                self.assertTrue(lk.acquired)
                self.assertFalse(self._pid_alive(worker_pid), f"worker {worker_pid} still alive after lock release")
                if grand_pid is not None:
                    self.assertFalse(self._pid_alive(grand_pid), f"grandchild {grand_pid} still alive after lock release")

            # A subsequent normal run under the same lock must succeed cleanly.
            ok_worker = "import json, sys; sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush(); _ = sys.stdin.readline(); sys.stdout.write(json.dumps({'ok': True}) + '\\n'); sys.stdout.flush()"
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=1.0) as lk2:
                self.assertTrue(lk2.acquired)
                with runtime.ArmWorkerSession([sys.executable, "-c", ok_worker], startup_timeout_s=5.0) as w2:
                    self.assertTrue(w2.request({"cmd": "run"})["ok"])

    def test_sigterm_at_startup_reaps_worker_before_lock_release(self):
        self._run_sigterm_scenario("startup")

    def test_sigterm_mid_request_reaps_worker_and_grandchild_before_lock_release(self):
        self._run_sigterm_scenario("mid_request")

    def test_sigterm_during_run_bounded_reaps_group_before_lock_release(self):
        self._run_sigterm_scenario("run_bounded")

    def test_sigterm_during_child_registration_window_still_reaps_child(self):
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "win.pid"
            script = (
                "import os, signal, subprocess, sys, time\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from tools.bench.ergo_dspark_sweep import process_guard\n"
                "real_popen = subprocess.Popen\n"
                "def popen_with_signal(*a, **kw):\n"
                "    p = real_popen(*a, **kw)\n"
                f"    open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                "    os.kill(os.getpid(), signal.SIGTERM)\n"
                "    return p\n"
                "subprocess.Popen = popen_with_signal\n"
                "try:\n"
                "    with process_guard.CancellationGuard():\n"
                "        process_guard.spawn_tracked_group([sys.executable, '-c', 'import time; time.sleep(40)'])\n"
                "except process_guard.TerminationSignal as exc:\n"
                "    sys.exit(128 + exc.signum)\n"
            )
            res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10.0)
            self.assertEqual(res.returncode, 128 + signal.SIGTERM)
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            self.assertFalse(self._pid_alive(child_pid), f"child {child_pid} leaked across registration window")


class SynthOwnershipQATests(unittest.TestCase):
    def test_lock_denied_run_does_not_touch_or_overwrite_synth_dir(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            scratch = td_path / "scratch"
            (scratch / "ergo_target").mkdir(parents=True)
            sentinel = scratch / "ergo_target" / "model.safetensors"
            sentinel.write_bytes(b"SENTINEL")
            lock_path = td_path / "gpu.lock"
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=1.0):
                res = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "tools" / "ergo_dspark_sweep.py"),
                        "run",
                        "--mode",
                        "synthetic",
                        "--synth-dir",
                        str(scratch),
                        "--lock-file",
                        str(lock_path),
                        "--lock-timeout",
                        "0.05",
                        "--zig-bin",
                        sys.executable,
                    ],
                    capture_output=True,
                    text=True,
                )
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"SENTINEL")

    def test_collision_in_second_dir_and_midway_failure_preserve_disk_state(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Collision in second directory (ergo_dspark exists, ergo_target does not).
            d_col = td_path / "col2"
            (d_col / "ergo_dspark").mkdir(parents=True)
            sentinel = d_col / "ergo_dspark" / "model.safetensors"
            sentinel.write_bytes(b"KEEPME99")
            res = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "ergo_dspark_sweep.py"), "synth", "--out-dir", str(d_col)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse((d_col / "ergo_target").exists())
            self.assertEqual(sentinel.read_bytes(), b"KEEPME99")

            # Failure midway through generation cleans staging and publishes neither directory.
            d_mid = td_path / "midfail"
            with mock.patch.object(synth, "write_synthetic_dspark_drafter", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    synth.write_synthetic_pair(d_mid)
            self.assertFalse((d_mid / "ergo_target").exists())
            self.assertFalse((d_mid / "ergo_dspark").exists())
            self.assertEqual(list(d_mid.iterdir()) if d_mid.exists() else [], [])

    def test_simultaneous_synth_requests_for_same_destination_serialize_without_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "shared_synth"
            ref_dest = Path(td) / "ref_synth"
            ref_t, ref_d = synth.write_synthetic_pair(ref_dest)
            cmd = [sys.executable, str(REPO_ROOT / "tools" / "ergo_dspark_sweep.py"), "synth", "--out-dir", str(dest)]
            p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p1.communicate(timeout=30.0)
            p2.communicate(timeout=30.0)
            rc1, rc2 = p1.returncode, p2.returncode
            self.assertEqual(sorted([rc1, rc2]), [0, 1])
            self.assertEqual(synth.checkpoint_digest(dest / "ergo_target"), synth.checkpoint_digest(ref_t))
            self.assertEqual(synth.checkpoint_digest(dest / "ergo_dspark"), synth.checkpoint_digest(ref_d))


class SeedValidationQATests(unittest.TestCase):
    def test_cli_and_matrix_reject_negative_oversized_and_malformed_seeds_before_builds(self):
        for bad in ([-1, 42, 9001], [matrix.SEED_MAX + 1, 42], [True, 42]):
            with self.assertRaises(ValueError):
                matrix.build_matrix_spec(profile="full", temperatures=[0.2], seeds=bad)
        # Valid edge seeds: 0, ordinary, and u64::MAX.
        ok = matrix.build_matrix_spec(profile="full", temperatures=[0.2], seeds=[0, 42, matrix.SEED_MAX])
        self.assertEqual(ok.cells[0].seeds, (0, 42, matrix.SEED_MAX))

        # CLI must fail fast with exit 2 BEFORE calling build_fork_artifacts or acquiring lock.
        for raw_seeds in ("-1,42,9001", f"{matrix.SEED_MAX + 1},42", "abc,42"):
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "ergo_dspark_sweep.py"),
                    "run",
                    "--seeds",
                    raw_seeds,
                    "--zig-bin",
                    "/nonexistent/zig",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

    @unittest.skipUnless(FORK_WORKER_BIN.is_file(), "fork sweep-worker binary not built")
    def test_zig_worker_rejects_invalid_seeds_and_preserves_valid_u64_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            tdir, _ = synth.write_synthetic_pair(Path(td))
            cmd = [str(FORK_WORKER_BIN), "--mode", "target-only", "--model", str(tdir), "--max-context", "256"]
            with runtime.ArmWorkerSession(cmd, startup_timeout_s=60.0, request_timeout_s=60.0) as w:
                base = {"cmd": "run", "prompt_token_ids": [65, 66, 67], "max_tokens": 12, "temperature": 5.0, "top_p": 0.99}
                for bad_seed in (-1, matrix.SEED_MAX + 1, "42", 1.5, None, True):
                    resp = w.request({**base, "seed": bad_seed})
                    self.assertFalse(resp["ok"], f"seed={bad_seed!r} should have been rejected")
                    self.assertEqual(resp["error"], "InvalidSeed")

                r0 = w.request({**base, "seed": 0})
                r42 = w.request({**base, "seed": 42})
                r9001 = w.request({**base, "seed": 9001})
                rmax = w.request({**base, "seed": matrix.SEED_MAX})
                for expected_s, resp in ((0, r0), (42, r42), (9001, r9001), (matrix.SEED_MAX, rmax)):
                    self.assertTrue(resp["ok"], resp)
                    self.assertEqual(resp["seed"], expected_s)
                # All 4 accepted seeds must reach the sampler distinctly (not collapse to seed 42).
                self.assertEqual(len({r0["token_sha256"], r42["token_sha256"], r9001["token_sha256"], rmax["token_sha256"]}), 4)


class CheckpointDigestAndPhaseAndPr8QATests(unittest.TestCase):
    def test_default_checkpoint_digest_detects_interior_mutation_and_fast_mode_marks_reduced_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for role in ("target", "drafter"):
                d = td_path / role
                d.mkdir()
                shard = d / "model.safetensors"
                with shard.open("wb") as fh:
                    fh.truncate(65 * 1024 * 1024)
                before_auth = synth.checkpoint_digest(d)
                before_fast = synth.checkpoint_digest(d, hash_full_weights=False)
                self.assertTrue(before_auth["authoritative"])
                self.assertEqual(before_auth["digest_mode"], "full_sha256")
                self.assertFalse(before_fast["authoritative"])
                self.assertEqual(before_fast["digest_mode"], "sampled_head_tail_non_authoritative")

                # Flip one byte at interior offset 2 MiB (same file size).
                with shard.open("r+b") as fh:
                    fh.seek(2 * 1024 * 1024)
                    fh.write(b"\xab")
                after_auth = synth.checkpoint_digest(d)
                self.assertNotEqual(before_auth["manifest_sha256"], after_auth["manifest_sha256"])

            md = analysis.render_markdown_report(
                {
                    "provenance": {
                        "checkpoint_digest_authoritative": False,
                        "checkpoints": {"target": before_fast, "drafter": before_fast},
                    },
                    "parity": {"passed": True, "fork_3arm_passed": True},
                    "summary": {},
                }
            )
            self.assertIn("sampled_head_tail_non_authoritative", md)
            self.assertIn("reduced checkpoint provenance", md)

    def test_upstream_phase_timing_patch_anchors_cleanly_on_upstream_ref(self):
        ds_src = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", "80f66f0c6:engines/mlx_tf/src/ergo_dspark.zig"], text=True
        )
        dec_src = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", "80f66f0c6:engines/mlx_tf/src/ergo_dspark_decode.zig"], text=True
        )
        p_ds, p_dec, metas = runtime.apply_upstream_phase_timing_patch_texts(ds_src, dec_src)
        self.assertIn("last_draft_ms: f64 = 0.0,", p_ds)
        self.assertEqual(p_dec.count("self.last_draft_ms += nowMs() - t_dr0;"), 2)
        self.assertEqual(p_dec.count("self.last_verify_ms += nowMs() - t_vr0;"), 2)
        self.assertEqual(p_dec.count("self.last_ingest_ms += nowMs() - t_in0;"), 2)
        self.assertEqual(len(metas), 2)
        for m in metas:
            self.assertEqual(len(m["diff_sha256"]), 64)

    def test_pr8_classifier_requires_same_block_context_and_diagnostic_and_preserves_raw_gate_info(self):
        # 1. Different error in the same file (reviewer's exact repro) -> undetermined, NOT still_fails_upstream.
        r_same_file = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output="zig/src/families/uocr/serve.zig:247:13: error: missing struct field: grouped_prompt",
            contract_exit=None,
            contract_output="",
        )
        by_id = {it["id"]: it for it in r_same_file}
        self.assertEqual(by_id["uocr_zeroes"]["status"], "undetermined")
        self.assertEqual(by_id["uocr_zeroes"]["gate_exit_code"], 1)
        self.assertIn("grouped_prompt", by_id["uocr_zeroes"]["evidence"])

        # 2. Correct error string from an unrelated file -> undetermined, NOT still_fails_upstream.
        r_other_file = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output="zig/src/families/other/foo.zig:12:5: error: cannot zero initialize non-nullable pointer",
            contract_exit=None,
            contract_output="",
        )
        by_id2 = {it["id"]: it for it in r_other_file}
        self.assertEqual(by_id2["uocr_zeroes"]["status"], "undetermined")

        # 3. True anchored repair signature inside a mixed failing log -> still_fails_upstream only for matched repair.
        mixed = (
            "zig/src/families/uocr/serve.zig:247:13: error: missing struct field: grouped_prompt\n\n"
            "zig/src/families/other/foo.zig:12:5: error: cannot zero initialize non-nullable pointer\n\n"
            "zig/src/families/uocr/serve.zig:99:18: error: cannot zero initialize non-nullable pointer\n"
            "    var s = std.mem.zeroes(State);\n"
        )
        r_mixed = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output=mixed,
            contract_exit=1,
            contract_output="Build Summary: 0/2 steps succeeded; 1 failed; 1 skipped\nerror: unrelated\n",
        )
        by_id3 = {it["id"]: it for it in r_mixed}
        self.assertEqual(by_id3["uocr_zeroes"]["status"], "still_fails_upstream")
        self.assertIn("uocr/serve.zig:99:18", by_id3["uocr_zeroes"]["evidence"])
        self.assertEqual(by_id3["tfq5_splitk_backport"]["status"], "undetermined")
        self.assertEqual(by_id3["inkling2_prompt_baseline"]["status"], "skipped_due_to_earlier_failure")
        # 4. "0 skipped" must NOT falsely trigger skipped_due_to_earlier_failure.
        r_zero = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1, test_output="123 passed; 0 skipped; 1 failed.\nerror: unrelated\n", contract_exit=None, contract_output=""
        )
        self.assertEqual(next(it for it in r_zero if it["id"] == "uocr_zeroes")["status"], "undetermined")


if __name__ == "__main__":
    unittest.main()
