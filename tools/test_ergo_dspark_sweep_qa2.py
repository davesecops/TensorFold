#!/usr/bin/env python3
"""Round 2 QA regression tests for full-scope qualification, cancellation-safe synth publish, and PR #8 named skips."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools.bench.ergo_dspark_sweep import analysis, matrix, pr8_audit, runtime, synth
from tools.test_ergo_dspark_sweep_qa import _build_full_receipt

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "ergo_dspark_sweep.py"


class FullScopeQualificationR2Tests(unittest.TestCase):
    def _verify_cli(self, payload: dict, *, require_full: bool = False) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [sys.executable, str(CLI_PATH), "verify", str(p)]
            if require_full:
                cmd.append("--require-full")
            return subprocess.run(cmd, capture_output=True, text=True)

    def test_intact_smoke_matrix_earns_full_scope_across_cli_json_and_markdown(self):
        spec = matrix.build_matrix_spec(profile="smoke", repeats=3)
        payload = _build_full_receipt(spec)
        par = payload["parity"]
        self.assertTrue(par["passed"])
        self.assertTrue(par["full_4arm_qualified"])
        self.assertEqual(par["scope"], "full_4arm")
        self.assertEqual(par["full_scope_missing"], [])

        res = self._verify_cli(payload)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("OK [full_4arm]", res.stdout)
        self.assertEqual(self._verify_cli(payload, require_full=True).returncode, 0)

        md = analysis.render_markdown_report(payload)
        self.assertIn("PASS (full default 4-arm sweep)", md)
        self.assertNotIn("Unmet full-default-sweep requirements", md)

    def test_deleting_each_required_regime_independently_downgrades_to_scoped(self):
        base = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        required_suffixes = ("__t0.0", "__t0.2", "__t0.6", "__t0.8", "__t1.0_noconf", "__t1.0_conf", "__t0.8_receipt")
        for suffix in required_suffixes:
            reduced = copy.deepcopy(base)
            reduced["matrix"]["cells"] = [c for c in reduced["matrix"]["cells"] if not c["cell_id"].endswith(suffix)]
            reduced["trials"] = [t for t in reduced["trials"] if not t["cell_id"].endswith(suffix)]
            par = analysis.validate_receipt(reduced)
            self.assertTrue(par["passed"], f"intact subset deleting {suffix} should pass subset gates: {par}")
            self.assertEqual(par["scope"], "scoped_4arm", f"deleting {suffix} must not earn full_4arm")
            self.assertFalse(par["full_4arm_qualified"])
            self.assertTrue(
                any(suffix in item for item in par["full_scope_missing"]),
                f"expected missing entry naming {suffix}, got {par['full_scope_missing']}",
            )

        # Reviewer's exact jq repro: remove t1.0_noconf and t0.8_receipt from both plan and rows (624 rows).
        jq_red = copy.deepcopy(base)
        jq_red["matrix"]["cells"] = [
            c for c in jq_red["matrix"]["cells"] if not c["cell_id"].endswith(("t1.0_noconf", "t0.8_receipt"))
        ]
        jq_red["trials"] = [
            t for t in jq_red["trials"] if not t["cell_id"].endswith(("t1.0_noconf", "t0.8_receipt"))
        ]
        jq_red["parity"] = analysis.validate_receipt(jq_red)
        self.assertEqual(jq_red["parity"]["measured_trials"], 624)
        self.assertEqual(jq_red["parity"]["scope"], "scoped_4arm")
        self.assertFalse(jq_red["parity"]["full_4arm_qualified"])
        res_sub = self._verify_cli(jq_red)
        self.assertEqual(res_sub.returncode, 0)
        self.assertIn("OK [scoped_4arm]", res_sub.stdout)
        self.assertIn("not a full default 4-arm sweep", res_sub.stdout)
        self.assertNotEqual(self._verify_cli(jq_red, require_full=True).returncode, 0)
        md = analysis.render_markdown_report(jq_red)
        self.assertIn("PASS (scoped 4-arm subset — not a full default sweep)", md)
        self.assertIn("Unmet full-default-sweep requirements", md)

    def test_replacing_regime_parameters_or_reducing_seeds_or_repeats_downgrades_to_scoped(self):
        base = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))

        # Replace top_k on t0.8 while retaining temperature=0.8 (matching both plan and trials).
        p_param = copy.deepcopy(base)
        for c in p_param["matrix"]["cells"]:
            if c["cell_id"] == "dijkstra_code__t0.8":
                c["top_k"] = 0
        for t in p_param["trials"]:
            if t["cell_id"] == "dijkstra_code__t0.8":
                t["top_k"] = 0
        par_param = analysis.validate_receipt(p_param)
        self.assertTrue(par_param["passed"])
        self.assertEqual(par_param["scope"], "scoped_4arm")
        self.assertIn("param_mismatch:dijkstra_code__t0.8:top_k", par_param["full_scope_missing"])

        # Replace conf_thresh on t1.0_noconf to positive while retaining temperature=1.0.
        p_conf = copy.deepcopy(base)
        for c in p_conf["matrix"]["cells"]:
            if c["cell_id"] == "roofline_prose__t1.0_noconf":
                c["conf_thresh"] = 0.5
        for t in p_conf["trials"]:
            if t["cell_id"] == "roofline_prose__t1.0_noconf":
                t["conf_thresh"] = 0.5
        par_conf = analysis.validate_receipt(p_conf)
        self.assertTrue(par_conf["passed"])
        self.assertEqual(par_conf["scope"], "scoped_4arm")
        self.assertIn("param_mismatch:roofline_prose__t1.0_noconf:conf_thresh_expected_0", par_conf["full_scope_missing"])

        # Reducing seeds to 2 (--seeds 42,1337) downgrades to scoped_4arm.
        p_seeds = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3, seeds=[42, 1337]))
        self.assertTrue(p_seeds["parity"]["passed"])
        self.assertEqual(p_seeds["parity"]["scope"], "scoped_4arm")
        self.assertTrue(any(m.startswith("insufficient_seeds:") for m in p_seeds["parity"]["full_scope_missing"]))

        # Reducing repeats to 2 downgrades to scoped_4arm.
        p_rep = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=2))
        self.assertTrue(p_rep["parity"]["passed"])
        self.assertEqual(p_rep["parity"]["scope"], "scoped_4arm")
        self.assertIn("repeats=2 < 3", p_rep["parity"]["full_scope_missing"])

        # Removing rows from a declared cell still fails verification outright.
        p_missing = copy.deepcopy(base)
        p_missing["trials"] = [t for t in p_missing["trials"] if t["cell_id"] != "dijkstra_code__t1.0_noconf"]
        par_missing = analysis.validate_receipt(p_missing)
        self.assertFalse(par_missing["passed"])
        self.assertFalse(par_missing["full_4arm_qualified"])
        self.assertNotEqual(self._verify_cli(p_missing).returncode, 0)

        # Tampering prompt text / think flag / matrix.prompts also prevents full_4arm qualification.
        p_think = copy.deepcopy(base)
        for p in p_think["matrix"]["prompts"]:
            if p["prompt_id"] == "reasoning_think":
                p["think"] = False
        par_think = analysis.validate_receipt(p_think)
        self.assertEqual(par_think["scope"], "scoped_4arm")
        self.assertIn("prompt_mismatch:matrix:reasoning_think:think", par_think["full_scope_missing"])

        p_empty = copy.deepcopy(base)
        p_empty["matrix"]["prompts"] = []
        par_empty = analysis.validate_receipt(p_empty)
        self.assertEqual(par_empty["scope"], "scoped_4arm")
        self.assertTrue(any(m.startswith("missing_prompt:matrix:") for m in par_empty["full_scope_missing"]))


class SynthPublicationCancellationR2Tests(unittest.TestCase):
    def _run_interrupted_cli(self, cli_args_template: list, inject_on_rename: int) -> tuple:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dest = td_path / "dest"
            lock_path = td_path / "gpu.lock"
            cli_args = [a.replace("{DEST}", str(dest)).replace("{LOCK}", str(lock_path)) for a in cli_args_template]
            script = (
                "import os, signal, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from tools import ergo_dspark_sweep as cli\n"
                "real_rename = os.rename\n"
                "count = 0\n"
                "def wrapped(src, dst):\n"
                "    global count\n"
                "    count += 1\n"
                "    real_rename(src, dst)\n"
                f"    if count == {inject_on_rename}:\n"
                "        os.kill(os.getpid(), signal.SIGTERM)\n"
                "os.rename = wrapped\n"
                f"sys.exit(cli.main({cli_args!r}))\n"
            )
            res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20.0)
            leftover = sorted(p.name for p in dest.iterdir()) if dest.exists() else []
            # Lock must be released and destination immediately retryable.
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=0.2) as lk:
                self.assertTrue(lk.acquired)
            retry = subprocess.run(
                [sys.executable, str(CLI_PATH), "synth", "--out-dir", str(dest)],
                capture_output=True,
                text=True,
                timeout=20.0,
            )
            ref = td_path / "ref"
            ref_t, ref_d = synth.write_synthetic_pair(ref)
            retry_ok = (
                retry.returncode == 0
                and synth.checkpoint_digest(dest / "ergo_target") == synth.checkpoint_digest(ref_t)
                and synth.checkpoint_digest(dest / "ergo_dspark") == synth.checkpoint_digest(ref_d)
            )
            return res.returncode, leftover, retry_ok

    def test_synth_cli_sigterm_after_each_rename_leaves_destination_retryable(self):
        for inject_on in (1, 2):
            rc, leftover, retry_ok = self._run_interrupted_cli(["synth", "--out-dir", "{DEST}"], inject_on)
            self.assertEqual(rc, 128 + signal.SIGTERM, f"rename={inject_on}")
            self.assertEqual(leftover, [], f"half-pair or staging leaked on rename={inject_on}: {leftover}")
            self.assertTrue(retry_ok, f"retry failed after interruption on rename={inject_on}")

    def test_run_synth_dir_sigterm_after_each_rename_leaves_destination_retryable_and_releases_lock(self):
        for inject_on in (1, 2):
            rc, leftover, retry_ok = self._run_interrupted_cli(
                [
                    "run",
                    "--mode",
                    "synthetic",
                    "--synth-dir",
                    "{DEST}",
                    "--lock-file",
                    "{LOCK}",
                    "--zig-bin",
                    sys.executable,
                ],
                inject_on,
            )
            self.assertEqual(rc, 128 + signal.SIGTERM, f"run rename={inject_on}")
            self.assertEqual(leftover, [], f"run half-pair leaked on rename={inject_on}: {leftover}")
            self.assertTrue(retry_ok, f"retry failed after run interruption on rename={inject_on}")

    def test_second_rename_oserror_rolls_back_first_rename_and_preserves_preexisting_files(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Second-rename failure on fresh dir rolls back first rename cleanly.
            dest = td_path / "fail_r2"
            real_rename = os.rename
            calls = {"n": 0}

            def fail_second(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated rename failure")
                return real_rename(src, dst)

            with mock.patch("os.rename", side_effect=fail_second):
                with self.assertRaises(OSError):
                    synth.write_synthetic_pair(dest)
            self.assertEqual(list(dest.iterdir()) if dest.exists() else [], [])
            # Immediate retry succeeds.
            tdir, ddir = synth.write_synthetic_pair(dest)
            self.assertTrue((tdir / "model.safetensors").is_file() and (ddir / "model.safetensors").is_file())

            # Pre-existing sentinel bytes in either directory are never modified.
            keep_dir = td_path / "keep"
            (keep_dir / "ergo_target").mkdir(parents=True)
            sentinel = keep_dir / "ergo_target" / "model.safetensors"
            sentinel.write_bytes(b"KEEP8BYT")
            with self.assertRaises(FileExistsError):
                synth.write_synthetic_pair(keep_dir)
            self.assertEqual(sentinel.read_bytes(), b"KEEP8BYT")


class Pr8NamedSkipAttributionR2Tests(unittest.TestCase):
    def test_suite_wide_skip_count_does_not_attribute_to_unmatched_repairs(self):
        log = (
            "SKIP unrelated_x\n"
            "Build Summary: 13/15 steps succeeded; 1 failed; 1 skipped\n"
            "foo.zig:8:9: error: unrelated\n"
        )
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1, test_output=log, contract_exit=None, contract_output=""
        )
        for it in items:
            if it["suite"] == "test":
                self.assertEqual(it["status"], "undetermined", it)
        self.assertEqual(
            pr8_audit.extract_suite_skip_summary(log),
            "Build Summary: 13/15 steps succeeded; 1 failed; 1 skipped",
        )

    def test_combined_log_separates_named_skip_unrelated_skip_and_anchored_failure_in_json_and_markdown(self):
        combined = (
            "SKIP unrelated_x\n"
            "SKIP pair_error_log (zig/src/core/pair.zig skipped due to earlier failure)\n"
            "Build Summary: 13/15 steps succeeded; 1 failed; 2 skipped\n"
            "zig/src/families/uocr/serve.zig:99:18: error: cannot zero initialize non-nullable pointer\n"
            "    var s = std.mem.zeroes(State);\n"
        )
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output=combined,
            contract_exit=1,
            contract_output="Build Summary: 0/2 steps succeeded; 1 failed; 1 skipped\nerror: unrelated\n",
        )
        by_id = {it["id"]: it for it in items}
        self.assertEqual(by_id["uocr_zeroes"]["status"], "still_fails_upstream")
        self.assertEqual(by_id["pair_error_log"]["status"], "skipped_due_to_earlier_failure")
        for other in ("tfq5_splitk_backport", "qwen27_phase_trace_backport", "bf16_round_lfm3_shims", "inkling2_caps_qwen27_budget"):
            self.assertEqual(by_id[other]["status"], "undetermined", other)
        # Generic contract Build Summary skip without naming tf-kernel-contract also stays undetermined.
        self.assertEqual(by_id["inkling2_prompt_baseline"]["status"], "undetermined")

        pr8_payload = {
            "ran": True,
            "upstream_git_sha": "80f66f0c6",
            "zig_build_test": {
                "exit_code": 1,
                "first_diagnostic": pr8_audit.first_relevant_diagnostic(combined),
                "suite_skip_summary": pr8_audit.extract_suite_skip_summary(combined),
            },
            "kernel_contract": {
                "ran": True,
                "exit_code": 1,
                "first_diagnostic": "error: unrelated",
                "suite_skip_summary": "Build Summary: 0/2 steps succeeded; 1 failed; 1 skipped",
            },
            "pr8_items": items,
        }
        md = analysis.render_markdown_report(
            {"provenance": {}, "parity": {"passed": True, "full_4arm_qualified": True}, "summary": {}, "upstream_pr8_gates": pr8_payload}
        )
        self.assertIn("Build Summary: 13/15 steps succeeded; 1 failed; 2 skipped", md)
        self.assertIn("`still_fails_upstream`", md)
        self.assertIn("`skipped_due_to_earlier_failure`", md)
        self.assertIn("`undetermined`", md)

    def test_skip_matcher_rejects_error_lines_substring_collisions_and_prefixed_unrelated_skips(self):
        tricky_test = (
            "zig/src/families/uocr/serve.zig:247:13: error: skipped field initialization\n"
            "SKIP repair.zig\n"
            "SKIP build.zig\n"
            "SKIP test.pair_unrelated\n"
        )
        tricky_contract = (
            "tf-kernel-contract: SKIP unrelated_kernel\n"
            "tf-kernel-contract: 10 passed; 1 skipped; 1 failed\n"
            "error: unrelated\n"
        )
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1, test_output=tricky_test, contract_exit=1, contract_output=tricky_contract
        )
        for it in items:
            self.assertEqual(it["status"], "undetermined", it)


class Round3ConfBoundaryAndBudgetQATests(unittest.TestCase):
    def _verify_cli(self, payload: dict, *, require_full: bool = False) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [sys.executable, str(CLI_PATH), "verify", str(p)]
            if require_full:
                cmd.append("--require-full")
            return subprocess.run(cmd, capture_output=True, text=True)

    def test_conf_thresh_zero_vs_1e7_boundary_in_both_directions(self):
        base = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))

        # 1. Consistently setting t1.0_noconf to 1e-7 (enabling truncation) loses full_4arm status.
        no_off = copy.deepcopy(base)
        for c in no_off["matrix"]["cells"]:
            if c["cell_id"].endswith("__t1.0_noconf"):
                c["conf_thresh"] = 1e-7
        for t in no_off["trials"]:
            if t["cell_id"].endswith("__t1.0_noconf"):
                t["conf_thresh"] = 1e-7
        no_off["parity"] = analysis.validate_receipt(no_off)
        self.assertTrue(no_off["parity"]["passed"])
        self.assertEqual(no_off["parity"]["scope"], "scoped_4arm")
        self.assertFalse(no_off["parity"]["full_4arm_qualified"])
        self.assertTrue(any("conf_thresh_expected_0" in m for m in no_off["parity"]["full_scope_missing"]))
        self.assertEqual(self._verify_cli(no_off).returncode, 0)
        self.assertIn("OK [scoped_4arm]", self._verify_cli(no_off).stdout)
        self.assertNotEqual(self._verify_cli(no_off, require_full=True).returncode, 0)
        self.assertIn("scoped 4-arm subset", analysis.render_markdown_report(no_off))

        # 2. Declaring conf_thresh=1e-7 in matrix while executing trials at 0.0 fails even scoped verification.
        mis_on_off = copy.deepcopy(base)
        for c in mis_on_off["matrix"]["cells"]:
            if c["cell_id"].endswith("__t1.0_conf"):
                c["conf_thresh"] = 1e-7
        for t in mis_on_off["trials"]:
            if t["cell_id"].endswith("__t1.0_conf"):
                t["conf_thresh"] = 0.0
        par_b = analysis.validate_receipt(mis_on_off)
        self.assertFalse(par_b["passed"])
        self.assertTrue(par_b["param_mismatches"])
        self.assertNotEqual(self._verify_cli(mis_on_off).returncode, 0)

        # 3. Reverse direction: declaring 0.0 in matrix while executing trials at 1e-7 also fails scoped verification.
        mis_off_on = copy.deepcopy(base)
        for t in mis_off_on["trials"]:
            if t["cell_id"].endswith("__t1.0_noconf"):
                t["conf_thresh"] = 1e-7
        par_c = analysis.validate_receipt(mis_off_on)
        self.assertFalse(par_c["passed"])
        self.assertTrue(par_c["param_mismatches"])
        self.assertNotEqual(self._verify_cli(mis_off_on).returncode, 0)

        # 4. Valid matching positive conf_thresh=1e-7 on t1.0_conf (with 0.0 on t1.0_noconf) stays full_4arm.
        pos_small = copy.deepcopy(base)
        for c in pos_small["matrix"]["cells"]:
            if c["cell_id"].endswith("__t1.0_conf"):
                c["conf_thresh"] = 1e-7
        for t in pos_small["trials"]:
            if t["cell_id"].endswith("__t1.0_conf"):
                t["conf_thresh"] = 1e-7
        par_ok = analysis.validate_receipt(pos_small)
        self.assertTrue(par_ok["passed"] and par_ok["full_4arm_qualified"])
        self.assertEqual(self._verify_cli(pos_small, require_full=True).returncode, 0)

    def test_profile_token_budgets_enforce_canonical_full_and_receipt_caps_while_preserving_valid_cases(self):
        # 1. Ten-token full profile run passes scoped parity but fails strict --require-full.
        ten_payload = _build_full_receipt(matrix.build_matrix_spec(profile="full", max_tokens=10, repeats=3))
        self.assertTrue(ten_payload["parity"]["passed"])
        self.assertEqual(ten_payload["parity"]["scope"], "scoped_4arm")
        self.assertFalse(ten_payload["parity"]["full_4arm_qualified"])
        self.assertTrue(any("10!=128" in m for m in ten_payload["parity"]["full_scope_missing"]))
        self.assertTrue(any("prose_seeded__t0.8_receipt:10!=64" in m for m in ten_payload["parity"]["full_scope_missing"]))
        self.assertEqual(self._verify_cli(ten_payload).returncode, 0)
        self.assertIn("OK [scoped_4arm]", self._verify_cli(ten_payload).stdout)
        self.assertNotEqual(self._verify_cli(ten_payload, require_full=True).returncode, 0)
        self.assertIn("scoped 4-arm subset", analysis.render_markdown_report(ten_payload))

        # 2. Intact default full profile (128 ordinary, 64 receipt) + early EOS + optional extra cells earn full_4arm.
        full_spec = matrix.build_matrix_spec(profile="full", repeats=3, long_reasoning_tokens=256)
        full_payload = _build_full_receipt(full_spec)
        # Note _build_full_receipt generates 4-token outputs (legitimate early EOS well below 128/64/256 caps).
        self.assertTrue(full_payload["parity"]["passed"])
        self.assertTrue(full_payload["parity"]["full_4arm_qualified"])
        self.assertEqual(full_payload["parity"]["scope"], "full_4arm")
        self.assertEqual(self._verify_cli(full_payload, require_full=True).returncode, 0)
        self.assertIn("PASS (full default 4-arm sweep)", analysis.render_markdown_report(full_payload))

        # 3. Independently lowering only reasoning_think cap (64 != 128) loses full_4arm.
        low_reason = copy.deepcopy(full_payload)
        for p in low_reason["matrix"]["prompts"] + low_reason["prompts"]:
            if p["prompt_id"] == "reasoning_think":
                p["max_tokens"] = 64
        for c in low_reason["matrix"]["cells"]:
            if c["prompt_id"] == "reasoning_think":
                c["max_tokens"] = 64
        par_r = analysis.validate_receipt(low_reason)
        self.assertTrue(par_r["passed"])
        self.assertFalse(par_r["full_4arm_qualified"])
        self.assertTrue(any("reasoning_think" in m and "64!=128" in m for m in par_r["full_scope_missing"]))
        self.assertNotEqual(self._verify_cli(low_reason, require_full=True).returncode, 0)

        # 4. Independently lowering only prose_seeded__t0.8_receipt cap (32 != 64) loses full_4arm.
        low_rec = copy.deepcopy(full_payload)
        for c in low_rec["matrix"]["cells"]:
            if c["cell_id"] == "prose_seeded__t0.8_receipt":
                c["max_tokens"] = 32
        par_rc = analysis.validate_receipt(low_rec)
        self.assertTrue(par_rc["passed"])
        self.assertFalse(par_rc["full_4arm_qualified"])
        self.assertIn("cell_budget_mismatch:prose_seeded__t0.8_receipt:32!=64", par_rc["full_scope_missing"])
        self.assertNotEqual(self._verify_cli(low_rec, require_full=True).returncode, 0)

        # 5. Intact default smoke profile (16 tokens everywhere) retains full_4arm.
        smoke_payload = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        self.assertTrue(smoke_payload["parity"]["passed"] and smoke_payload["parity"]["full_4arm_qualified"])
        self.assertEqual(self._verify_cli(smoke_payload, require_full=True).returncode, 0)

        # 6. Null matrix.prompts, optional-prompt cap tamper, and scoped cell-vs-prompt cap mismatch all fail closed.
        null_p = copy.deepcopy(smoke_payload)
        null_p["matrix"]["prompts"] = None
        par_np = analysis.validate_receipt(null_p)
        self.assertFalse(par_np["full_4arm_qualified"])
        self.assertIn("invalid_prompts:matrix", par_np["full_scope_missing"])

        scoped = _build_full_receipt(matrix.build_matrix_spec(profile="full", prompt_filter=["dijkstra_code"], repeats=1))
        for c in scoped["matrix"]["cells"]:
            if c["cell_id"] == "dijkstra_code__t0.8":
                c["max_tokens"] = 12
        par_sc = analysis.validate_receipt(scoped)
        self.assertFalse(par_sc["passed"])
        self.assertTrue(any(e.get("error") == "cell_prompt_cap_mismatch" for e in par_sc["control_design_errors"]))

        # 7. Trial temperature=5e-7 on a greedy cell still anchors greedy divergence (no <= 1e-6 vs <= 0.0 drift).
        drift = copy.deepcopy(smoke_payload)
        for t in drift["trials"]:
            if t["cell_id"] == "dijkstra_code__t0.0":
                t["temperature"] = 5e-7
            elif t["prompt_id"] == "dijkstra_code" and t["temperature"] > 0.0:
                t["token_ids"] = [1, 2, 3, 4]
                t["token_sha256"] = matrix.token_sha256([1, 2, 3, 4])
        par_dr = analysis.validate_receipt(drift)
        self.assertFalse(par_dr["passed"])
        self.assertTrue(par_dr["greedy_divergence_failures"])


if __name__ == "__main__":
    unittest.main()
