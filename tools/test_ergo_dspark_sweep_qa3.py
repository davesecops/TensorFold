#!/usr/bin/env python3
"""Round 4 QA regression tests for worker f32 mode boundaries and context-clamped generation budgets."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.bench.ergo_dspark_sweep import analysis, matrix, qualification, runtime, synth
from tools.test_ergo_dspark_sweep_qa import FORK_WORKER_BIN, _build_full_receipt

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "ergo_dspark_sweep.py"


class Round4F32AndContextBudgetQATests(unittest.TestCase):
    def _verify_cli(self, payload: dict, *, require_full: bool = False) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [sys.executable, str(CLI_PATH), "verify", str(p)]
            if require_full:
                cmd.append("--require-full")
            return subprocess.run(cmd, capture_output=True, text=True)

    def test_f32_worker_mode_boundaries_for_conf_thresh_and_temperature(self):
        # Exact IEEE-754 binary32 mode discriminators match Zig std.fmt.parseFloat(f32, s).
        self.assertIs(matrix.conf_truncation_enabled(0.0), False)
        self.assertIs(matrix.conf_truncation_enabled(-0.0), False)
        self.assertIs(matrix.conf_truncation_enabled(-1e-50), None)
        self.assertIs(matrix.conf_truncation_enabled(1.00000001), None)
        self.assertIs(matrix.conf_truncation_enabled(1e-50), False)
        self.assertIs(matrix.conf_truncation_enabled(1e-46), False)
        self.assertIs(matrix.conf_truncation_enabled(1e-38), True)
        self.assertIs(matrix.conf_truncation_enabled(1e-7), True)
        self.assertIs(matrix.is_greedy_temperature(0.0), True)
        self.assertIs(matrix.is_greedy_temperature(-0.0), True)
        self.assertIs(matrix.is_greedy_temperature(-1e-50), None)
        self.assertIs(matrix.is_greedy_temperature(1.00000001e-6), True)
        self.assertIs(matrix.is_greedy_temperature(1.0000002e-6), False)
        self.assertIs(matrix.min_p_enabled(0.0), False)
        self.assertIs(matrix.min_p_enabled(1e-7), True)
        self.assertIs(matrix.top_p_truncation_enabled(1.0), False)
        self.assertIs(matrix.top_p_truncation_enabled(0.9999995), True)

        # CLI rejects underflowing --conf-thresh 1e-50 upfront before builds or locks.
        res = subprocess.run(
            [sys.executable, str(CLI_PATH), "run", "--conf-thresh", "1e-50", "--zig-bin", "/nonexistent/zig"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2, res.stderr)
        with self.assertRaises(ValueError):
            matrix.build_matrix_spec(profile="smoke", conf_thresh=1e-50)
        # Representable positive threshold 1e-7 remains valid and full-qualifying.
        spec_1e7 = matrix.build_matrix_spec(profile="smoke", repeats=3, conf_thresh=1e-7)
        rec_1e7 = _build_full_receipt(spec_1e7)
        self.assertTrue(rec_1e7["parity"]["passed"] and rec_1e7["parity"]["full_4arm_qualified"])
        self.assertEqual(self._verify_cli(rec_1e7, require_full=True).returncode, 0)

        # Saved receipt with conf_thresh=1e-50 on t1.0_conf loses full_4arm status.
        base = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        underflow = copy.deepcopy(base)
        for c in underflow["matrix"]["cells"]:
            if c["cell_id"].endswith("__t1.0_conf"):
                c["conf_thresh"] = 1e-50
        for t in underflow["trials"]:
            if t["cell_id"].endswith("__t1.0_conf"):
                t["conf_thresh"] = 1e-50
        par_u = analysis.validate_receipt(underflow)
        self.assertTrue(par_u["passed"])
        self.assertEqual(par_u["scope"], "scoped_4arm")
        self.assertFalse(par_u["full_4arm_qualified"])
        self.assertTrue(any("conf_thresh_expected_positive" in m for m in par_u["full_scope_missing"]))
        self.assertNotEqual(self._verify_cli(underflow, require_full=True).returncode, 0)

        # Mode mismatch between matrix (1e-7 -> on) and trial (1e-50 -> off) fails ordinary verification.
        mis_conf = copy.deepcopy(base)
        for c in mis_conf["matrix"]["cells"]:
            if c["cell_id"].endswith("__t1.0_conf"):
                c["conf_thresh"] = 1e-7
        for t in mis_conf["trials"]:
            if t["cell_id"].endswith("__t1.0_conf"):
                t["conf_thresh"] = 1e-50
        self.assertFalse(analysis.validate_receipt(mis_conf)["passed"])
        self.assertNotEqual(self._verify_cli(mis_conf, require_full=False).returncode, 0)

        # Temperature mode mismatch across native f32(1e-6) cutoff fails ordinary verification.
        mis_temp = copy.deepcopy(base)
        for c in mis_temp["matrix"]["cells"]:
            if c["cell_id"] == "dijkstra_code__t0.0":
                c["temperature"] = 1.00000001e-6
        for t in mis_temp["trials"]:
            if t["cell_id"] == "dijkstra_code__t0.0":
                t["temperature"] = 1.0000002e-6
        self.assertFalse(analysis.validate_receipt(mis_temp)["passed"])
        self.assertNotEqual(self._verify_cli(mis_temp, require_full=False).returncode, 0)

        # Non-greedy 1.0000002e-6 on a greedy cell (matching plan & trials) fails full_4arm qualification.
        non_greedy = copy.deepcopy(base)
        for c in non_greedy["matrix"]["cells"]:
            if c["cell_id"] == "dijkstra_code__t0.0":
                c["temperature"] = 1.0000002e-6
                c["seeds"] = [42, 1337]
        for t in non_greedy["trials"]:
            if t["cell_id"] == "dijkstra_code__t0.0":
                t["temperature"] = 1.0000002e-6
        par_ng = analysis.validate_receipt(non_greedy)
        self.assertFalse(par_ng["full_4arm_qualified"])

    def test_context_clamped_exact_fit_receipt_budget_and_early_eos(self):
        def _set_prompt_len(payload: dict, pid: str, plen: int, comp_len: int) -> None:
            ids = [65] * plen
            for p in payload["prompts"]:
                if p["prompt_id"] == pid:
                    p["pinned_prompt_token_ids"] = ids
                    p["pinned_prompt_tokens"] = plen
                    p["pinned_prompt_sha256"] = matrix.token_sha256(ids)
            for t in payload["trials"]:
                if t["prompt_id"] == pid:
                    t["prompt_token_ids"] = ids
                    t["prompt_tokens"] = plen
                    toks = [1] * comp_len if t["temperature"] == 0.0 else [10 + (t["seed"] % 997)] * comp_len
                    t["token_ids"] = toks
                    t["completion_tokens"] = comp_len
                    t["token_sha256"] = matrix.token_sha256(toks)

        # 1. Context clamp in older receipt (only cli_args --max-context 368; 356 prompt tokens -> effective 12 < 16).
        clamped = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        _set_prompt_len(clamped, "reasoning_think", 356, 12)
        clamped["provenance"]["cli_args"] = ["run", "--max-context", "368"]
        par_cl = analysis.validate_receipt(clamped)
        self.assertTrue(par_cl["passed"])
        self.assertEqual(par_cl["scope"], "scoped_4arm")
        self.assertFalse(par_cl["full_4arm_qualified"])
        self.assertIn("context_clamped_budget:reasoning_think__t0.0:effective=12<required=16", par_cl["full_scope_missing"])
        self.assertIn("context_clamped_budget:reasoning_think__t1.0_conf:effective=12<required=16", par_cl["full_scope_missing"])
        res_scoped = self._verify_cli(clamped, require_full=False)
        self.assertEqual(res_scoped.returncode, 0, res_scoped.stderr)
        self.assertIn("OK [scoped_4arm]", res_scoped.stdout)
        res_full = self._verify_cli(clamped, require_full=True)
        self.assertEqual(res_full.returncode, 1)
        self.assertIn("reasoning_think__t0.0", res_full.stdout + res_full.stderr)

        # 2. Exactly fitting context (356 + 16 = 372) retains full_4arm.
        exact = copy.deepcopy(clamped)
        exact["provenance"]["cli_args"] = ["run", "--max-context", "372"]
        exact["provenance"]["max_context"] = 372
        par_ex = analysis.validate_receipt(exact)
        self.assertTrue(par_ex["passed"] and par_ex["full_4arm_qualified"])
        self.assertEqual(self._verify_cli(exact, require_full=True).returncode, 0)

        # 3. Genuine early EOS (8 tokens emitted) with ample headroom (max_context=512 -> effective=16) retains full_4arm.
        eos = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        _set_prompt_len(eos, "reasoning_think", 356, 8)
        eos["provenance"]["max_context"] = 512
        par_eos = analysis.validate_receipt(eos)
        self.assertTrue(par_eos["passed"] and par_eos["full_4arm_qualified"])
        self.assertEqual(self._verify_cli(eos, require_full=True).returncode, 0)

        # 4. Receipt-specific budget on full profile (prose_seeded ordinary=128, prose_seeded__t0.8_receipt=64).
        full_p = _build_full_receipt(matrix.build_matrix_spec(profile="full", repeats=3))
        _set_prompt_len(full_p, "prose_seeded", 60, 12)
        full_p["provenance"]["max_context"] = 124  # headroom 64: receipt fits (64), ordinary prose clamped (64<128)
        par_f1 = analysis.validate_receipt(full_p)
        self.assertTrue(par_f1["passed"])
        self.assertFalse(par_f1["full_4arm_qualified"])
        self.assertTrue(any("prose_seeded__t0.8:effective=64<required=128" in m for m in par_f1["full_scope_missing"]))
        self.assertFalse(any("prose_seeded__t0.8_receipt" in m for m in par_f1["full_scope_missing"]))
        full_p["provenance"]["max_context"] = 100  # headroom 40: receipt also clamped (40<64)
        par_f2 = analysis.validate_receipt(full_p)
        self.assertTrue(any("prose_seeded__t0.8_receipt:effective=40<required=64" in m for m in par_f2["full_scope_missing"]))
        full_p["provenance"]["max_context"] = 188  # headroom 128: both fit
        self.assertTrue(analysis.validate_receipt(full_p)["full_4arm_qualified"])

        # 5. Default 2048 context recovery when older receipt omits --max-context and provenance.max_context.
        def_clamped = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
        _set_prompt_len(def_clamped, "reasoning_think", 2040, 8)
        def_clamped["provenance"] = {"cli_args": ["run", "--profile", "smoke"]}
        par_dc = analysis.validate_receipt(def_clamped)
        self.assertTrue(par_dc["passed"])
        self.assertFalse(par_dc["full_4arm_qualified"])
        self.assertIn("context_clamped_budget:reasoning_think__t0.0:effective=8<required=16", par_dc["full_scope_missing"])

        # 6. Tampered effective_max_tokens, missing/malformed provenance, bad cli_args, and non-list prompt_token_ids.
        tampered = copy.deepcopy(exact)
        tampered["trials"][0]["max_context"] = 372
        tampered["trials"][0]["effective_max_tokens"] = 999
        self.assertFalse(analysis.validate_receipt(tampered)["passed"])

        contradict = copy.deepcopy(exact)
        contradict["provenance"]["cli_args"] = ["run", "--max-context", "368"]
        contradict["provenance"]["max_context"] = 372
        par_con = analysis.validate_receipt(contradict)
        self.assertFalse(par_con["passed"])
        self.assertFalse(par_con["fork_3arm_passed"])

        no_prov = copy.deepcopy(def_clamped)
        del no_prov["provenance"]
        par_np = analysis.validate_receipt(no_prov)
        self.assertFalse(par_np["full_4arm_qualified"])
        self.assertIn("context_clamped_budget:reasoning_think__t0.0:effective=8<required=16", par_np["full_scope_missing"])

        bad_prov = copy.deepcopy(exact)
        bad_prov["provenance"] = "corrupted"
        par_bp = analysis.validate_receipt(bad_prov)
        self.assertFalse(par_bp["passed"])
        self.assertFalse(par_bp["fork_3arm_passed"])

        bad_cli = copy.deepcopy(exact)
        bad_cli["provenance"] = {"cli_args": ["run", "--max-context", "0"]}
        self.assertFalse(analysis.validate_receipt(bad_cli)["passed"])

        bad_pids = copy.deepcopy(exact)
        bad_pids["prompts"] = []
        bad_pids["trials"][0]["prompt_token_ids"] = 12345
        self.assertFalse(analysis.validate_receipt(bad_pids)["passed"])

    @unittest.skipUnless(FORK_WORKER_BIN.is_file(), "fork sweep-worker binary not built")
    def test_native_worker_f32_modes_and_effective_context_budget(self):
        with tempfile.TemporaryDirectory() as td:
            tdir, ddir = synth.write_synthetic_pair(Path(td))
            cmd = [
                str(FORK_WORKER_BIN),
                "--mode",
                "fork-argmax",
                "--model",
                str(tdir),
                "--draft",
                str(ddir),
                "--max-context",
                "20",
            ]
            with runtime.ArmWorkerSession(cmd, startup_timeout_s=60.0, request_timeout_s=60.0) as w:
                self.assertEqual(w.ready_info.get("max_context"), 20)

                # Context clamp: 12 prompt tokens + max_tokens=16 under max_context=20 -> effective_max_tokens=8.
                clamped = w.request(
                    {"cmd": "run", "prompt_token_ids": [65] * 12, "max_tokens": 16, "temperature": 0.0, "seed": 42}
                )
                self.assertTrue(clamped["ok"], clamped)
                self.assertEqual(clamped["max_context"], 20)
                self.assertEqual(clamped["requested_max_tokens"], 16)
                self.assertEqual(clamped["effective_max_tokens"], 8)
                self.assertLessEqual(clamped["completion_tokens"], 8)

                # Exact fit: 4 prompt tokens + max_tokens=16 == max_context=20 -> effective_max_tokens=16.
                exact = w.request(
                    {"cmd": "run", "prompt_token_ids": [65, 66, 67, 68], "max_tokens": 16, "temperature": 0.0, "seed": 42}
                )
                self.assertTrue(exact["ok"], exact)
                self.assertEqual(exact["effective_max_tokens"], 16)

                # Native Zig f32 parsing for conf_thresh (0, 1e-50, 1e-7) matches Python helper.
                for val in (0.0, 1e-50, 1e-7):
                    r = w.request(
                        {
                            "cmd": "run",
                            "prompt_token_ids": [65, 66, 67],
                            "max_tokens": 4,
                            "temperature": 1.0,
                            "top_p": 0.95,
                            "conf_thresh": val,
                            "seed": 42,
                        }
                    )
                    self.assertTrue(r["ok"], r)
                    self.assertIs(r["conf_truncation_enabled"], matrix.conf_truncation_enabled(val))

                # Native Zig f32 parsing across temperature greedy cutoff (0.0, 1.00000001e-6, 1.0000002e-6).
                r_zero = w.request(
                    {"cmd": "run", "prompt_token_ids": [65, 66, 67], "max_tokens": 6, "temperature": 0.0, "seed": 42}
                )
                r_lo = w.request(
                    {"cmd": "run", "prompt_token_ids": [65, 66, 67], "max_tokens": 6, "temperature": 1.00000001e-6, "seed": 9001}
                )
                r_hi = w.request(
                    {"cmd": "run", "prompt_token_ids": [65, 66, 67], "max_tokens": 6, "temperature": 1.0000002e-6, "seed": 9001}
                )
                self.assertTrue(r_zero["ok"] and r_lo["ok"] and r_hi["ok"])
                self.assertIs(r_zero["is_greedy"], True)
                self.assertIs(r_lo["is_greedy"], matrix.is_greedy_temperature(1.00000001e-6))
                self.assertIs(r_lo["is_greedy"], True)
                self.assertEqual(r_lo["token_ids"], r_zero["token_ids"])
                self.assertIs(r_hi["is_greedy"], matrix.is_greedy_temperature(1.0000002e-6))
                self.assertIs(r_hi["is_greedy"], False)

    def test_legacy_cli_abbreviated_max_context_prefix_recovery(self):
        def _make_legacy_receipt(plen: int, comp_len: int, cli_args: list) -> dict:
            rec = _build_full_receipt(matrix.build_matrix_spec(profile="smoke", repeats=3))
            ids = [65] * plen
            for p in rec["prompts"]:
                if p["prompt_id"] == "reasoning_think":
                    p["pinned_prompt_token_ids"] = ids
                    p["pinned_prompt_tokens"] = plen
                    p["pinned_prompt_sha256"] = matrix.token_sha256(ids)
            for t in rec["trials"]:
                for k in ("max_context", "requested_max_tokens", "effective_max_tokens"):
                    t.pop(k, None)
                if t["prompt_id"] == "reasoning_think":
                    t["prompt_token_ids"] = ids
                    t["prompt_tokens"] = plen
                    toks = [1] * comp_len if t["temperature"] == 0.0 else [10 + (t["seed"] % 997)] * comp_len
                    t["token_ids"] = toks
                    t["completion_tokens"] = comp_len
                    t["token_sha256"] = matrix.token_sha256(toks)
            rec["provenance"] = {"cli_args": cli_args}
            return rec

        # Both abbreviated 368 spellings (and leading `-- run ...`) remain scoped and exit 1 under --require-full.
        for argv in (
            ["run", "--max-c", "368"],
            ["run", "--max-c=368"],
            ["--", "run", "--max-c", "368"],
            ["--", "run", "--max-c=368"],
            ["run", "--upstream-e", "--out-j", "out.json", "--max-co", "368"],
            ["run", "--max-c", "512", "--max-c=368"],
        ):
            rec = _make_legacy_receipt(356, 12, argv)
            par = analysis.validate_receipt(rec)
            self.assertTrue(par["passed"], argv)
            self.assertEqual(par["scope"], "scoped_4arm", argv)
            self.assertFalse(par["full_4arm_qualified"], argv)
            self.assertIn("context_clamped_budget:reasoning_think__t0.0:effective=12<required=16", par["full_scope_missing"])
            res_scoped = self._verify_cli(rec, require_full=False)
            self.assertEqual(res_scoped.returncode, 0, res_scoped.stderr)
            self.assertIn("OK [scoped_4arm]", res_scoped.stdout)
            res_full = self._verify_cli(rec, require_full=True)
            self.assertEqual(res_full.returncode, 1, argv)

        # Exact-fit 372-token positive controls pass --require-full for both forms.
        for argv in (["run", "--max-c", "372"], ["run", "--max-c=372"]):
            rec = _make_legacy_receipt(356, 16, argv)
            par = analysis.validate_receipt(rec)
            self.assertTrue(par["passed"] and par["full_4arm_qualified"], argv)
            res = self._verify_cli(rec, require_full=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("OK [full_4arm]", res.stdout)

        # Ambiguous prefixes (--max-, --=368) and non-list cli_args fail closed; --max-t does not alias --max-context.
        for bad_argv in (["run", "--max-", "368"], ["run", "--=368"]):
            self.assertFalse(analysis.validate_receipt(_make_legacy_receipt(356, 12, bad_argv))["passed"])
        bad_cli_type = _make_legacy_receipt(356, 12, ["run"])
        bad_cli_type["provenance"] = {"cli_args": "run --max-c 368"}
        self.assertFalse(analysis.validate_receipt(bad_cli_type)["passed"])
        max_tok_only = _make_legacy_receipt(356, 16, ["run", "--max-t", "16"])
        par_mt = analysis.validate_receipt(max_tok_only)
        self.assertTrue(par_mt["passed"] and par_mt["full_4arm_qualified"])

        # Abbreviated cli_args contradicting provenance.max_context fails both passed and fork_3arm_passed.
        contra = _make_legacy_receipt(356, 12, ["run", "--max-c=368"])
        contra["provenance"]["max_context"] = 372
        par_c = analysis.validate_receipt(contra)
        self.assertFalse(par_c["passed"])
        self.assertFalse(par_c["fork_3arm_passed"])

        # Verify qualification option sets stay aligned with the live `run` subparser (no prefix-resolution drift).
        spec_mod = importlib.util.spec_from_file_location("sweep_cli_mod", CLI_PATH)
        cli_mod = importlib.util.module_from_spec(spec_mod)
        assert spec_mod.loader is not None
        spec_mod.loader.exec_module(cli_mod)
        run_p = cli_mod.build_parser()._subparsers._group_actions[0].choices["run"]
        live_vals, live_flags = set(), set()
        for act in run_p._actions:
            for opt in act.option_strings:
                if opt.startswith("--"):
                    (live_flags if act.nargs == 0 else live_vals).add(opt)
        self.assertEqual(qualification.RUN_VALUE_OPTS, frozenset(live_vals))
        self.assertEqual(qualification.RUN_FLAG_OPTS, frozenset(live_flags))


if __name__ == "__main__":
    unittest.main()
