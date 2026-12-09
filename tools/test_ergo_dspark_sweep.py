#!/usr/bin/env python3
"""Unit and integration tests for the 4-arm Ergo-dspark temperature-sweep harness."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from tools import ergo_dspark_sweep as cli
from tools.bench.ergo_dspark_sweep import analysis, matrix, pr8_audit, runtime, synth


class MatrixTests(unittest.TestCase):
    def test_canonical_token_sha256_matches_native_contract(self):
        expected = hashlib.sha256(b"12,34,567").hexdigest()
        self.assertEqual(matrix.token_sha256([12, 34, 567]), expected)
        self.assertEqual(matrix.token_sha256([]), hashlib.sha256(b"").hexdigest())

    def test_default_full_matrix_covers_all_required_temperatures_and_archetypes(self):
        spec = matrix.build_matrix_spec(profile="full")
        self.assertEqual(spec.arms, ("target-only", "fork-argmax", "fork-crn", "upstream-6322"))
        self.assertGreaterEqual(spec.repeats, 3)

        prompt_ids = {p.prompt_id for p in spec.prompts}
        self.assertTrue({"dijkstra_code", "roofline_prose", "prose_seeded", "reasoning_think"}.issubset(prompt_ids))

        by_id = {p.prompt_id: p for p in spec.prompts}
        self.assertTrue(by_id["reasoning_think"].think)
        self.assertEqual(by_id["reasoning_think"].max_tokens, 128)
        self.assertIn("lighthouse", by_id["prose_seeded"].text.lower())

        temps = {c.temperature for c in spec.cells}
        self.assertEqual(temps, {0.0, 0.2, 0.6, 0.8, 1.0})

        # T=1.0 must include both without and with confidence-head truncation.
        t1_confs = sorted({c.conf_thresh for c in spec.cells if c.temperature == 1.0})
        self.assertEqual(len(t1_confs), 2)
        self.assertEqual(t1_confs[0], 0.0)
        self.assertGreater(t1_confs[1], 0.0)

        # Every T>0 cell must have >= 3 distinct seeds; prose_seeded at T=0.8 must include 424242 & 989898.
        for cell in spec.cells:
            if cell.temperature > 0.0:
                self.assertGreaterEqual(len(set(cell.seeds)), 3, f"{cell.cell_id} needs >=3 distinct seeds")
        prose_t08 = [c for c in spec.cells if c.prompt_id == "prose_seeded" and c.temperature == 0.8]
        self.assertTrue(prose_t08)
        for c in prose_t08:
            self.assertIn(424242, c.seeds)
            self.assertIn(989898, c.seeds)

    def test_long_reasoning_option_adds_longer_thinking_cell(self):
        spec = matrix.build_matrix_spec(profile="full", long_reasoning_tokens=256)
        prompt_ids = {p.prompt_id for p in spec.prompts}
        self.assertIn("reasoning_think_long", prompt_ids)
        long_p = {p.prompt_id: p for p in spec.prompts}["reasoning_think_long"]
        self.assertTrue(long_p.think)
        self.assertEqual(long_p.max_tokens, 256)

    def test_rotating_arm_schedule_cycles_latin_square_order(self):
        orders = [matrix.rotated_arms(r) for r in range(4)]
        self.assertEqual(orders[0], ("target-only", "fork-argmax", "fork-crn", "upstream-6322"))
        self.assertEqual(orders[1], ("fork-argmax", "fork-crn", "upstream-6322", "target-only"))
        self.assertEqual(orders[2], ("fork-crn", "upstream-6322", "target-only", "fork-argmax"))
        self.assertEqual(orders[3], ("upstream-6322", "target-only", "fork-argmax", "fork-crn"))
        # Each arm appears in each position once across 4 rounds.
        for pos in range(4):
            self.assertEqual(len({o[pos] for o in orders}), 4)


def _trial(
    *,
    arm: str,
    prompt_id: str,
    cell_id: str,
    temperature: float,
    seed: int,
    round_idx: int,
    token_ids,
    prompt_token_ids=(10, 20, 30),
    warmup: bool = False,
    rounds: int = 4,
    drafts_accepted: int = 12,
    drafts_proposed: int = 16,
    decode_ms: float = 100.0,
    wall_ms: float = 120.0,
    prefill_ms: float = 20.0,
    draft_ms=8.0,
    verify_ms=60.0,
    ingest_ms=4.0,
    ok: bool = True,
    error: str = "",
):
    n = len(token_ids)
    return {
        "ok": ok,
        "error": error,
        "warmup": warmup,
        "arm": arm,
        "prompt_id": prompt_id,
        "cell_id": cell_id,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "top_k": 40 if temperature == 0.8 else 0,
        "min_p": 0.0,
        "conf_thresh": 0.0,
        "seed": seed,
        "round_idx": round_idx,
        "arm_order": list(matrix.rotated_arms(round_idx)),
        "prompt_token_ids": list(prompt_token_ids),
        "prompt_tokens": len(prompt_token_ids),
        "completion_tokens": n,
        "token_ids": list(token_ids),
        "token_sha256": matrix.token_sha256(token_ids) if ok else "",
        "rounds": rounds,
        "drafts_accepted": drafts_accepted if arm != "target-only" else 0,
        "drafts_proposed": drafts_proposed if arm != "target-only" else 0,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "wall_ms": wall_ms,
        "tok_per_sec": (n / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0,
        "e2e_tok_per_sec": (n / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0,
        "draft_ms": None if arm == "target-only" else draft_ms,
        "verify_ms": None if arm == "target-only" else verify_ms,
        "ingest_ms": None if arm == "target-only" else ingest_ms,
    }


class AnalysisTests(unittest.TestCase):
    def _passing_trials(self):
        trials = []
        # Warmup trial with bogus fast numbers and differing tokens must be excluded.
        trials.append(
            _trial(
                arm="target-only",
                prompt_id="prose_seeded",
                cell_id="prose_seeded__t0.0",
                temperature=0.0,
                seed=42,
                round_idx=0,
                token_ids=[999, 999],
                warmup=True,
                decode_ms=1.0,
                wall_ms=1.0,
            )
        )
        arm_wall = {"target-only": 200.0, "fork-argmax": 100.0, "fork-crn": 80.0, "upstream-6322": 125.0}
        arm_dec = {"target-only": 180.0, "fork-argmax": 80.0, "fork-crn": 60.0, "upstream-6322": 100.0}
        for round_idx, jitter in enumerate((-10.0, 0.0, 10.0)):
            for arm in matrix.rotated_arms(round_idx):
                trials.append(
                    _trial(
                        arm=arm,
                        prompt_id="prose_seeded",
                        cell_id="prose_seeded__t0.0",
                        temperature=0.0,
                        seed=42,
                        round_idx=round_idx,
                        token_ids=[1, 2, 3, 4],
                        decode_ms=arm_dec[arm] + jitter,
                        wall_ms=arm_wall[arm] + jitter,
                    )
                )
                for seed, toks in ((424242, [5, 6, 7, 8]), (989898, [9, 10, 11, 12]), (1337, [13, 14, 15, 16])):
                    trials.append(
                        _trial(
                            arm=arm,
                            prompt_id="prose_seeded",
                            cell_id="prose_seeded__t0.8",
                            temperature=0.8,
                            seed=seed,
                            round_idx=round_idx,
                            token_ids=toks,
                            decode_ms=arm_dec[arm] + jitter,
                            wall_ms=arm_wall[arm] + jitter,
                        )
                    )
        return trials

    def test_parity_passes_on_matching_4_arms_and_diverging_seeds(self):
        report = analysis.evaluate_parity_gates(self._passing_trials(), expected_arms=matrix.ARM_ORDER)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["seed_divergence_failures"], [])
        self.assertEqual(report["greedy_divergence_failures"], [])
        self.assertEqual(report["gpu_timeouts"], [])

    def test_parity_fails_with_token_diff_when_one_arm_diverges(self):
        trials = self._passing_trials()
        for t in trials:
            if t["arm"] == "upstream-6322" and t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 424242:
                t["token_ids"] = [5, 6, 777, 8]
                t["token_sha256"] = matrix.token_sha256(t["token_ids"])
                break
        report = analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(report["passed"])
        self.assertTrue(report["fork_3arm_passed"])
        self.assertEqual(len(report["mismatches"]), 1)
        m = report["mismatches"][0]
        self.assertEqual(m["first_diff_index"], 2)
        self.assertEqual(m["reference_token_id"], 7)
        self.assertEqual(m["actual_token_id"], 777)

    def test_negative_control_fails_when_distinct_seeds_do_not_diverge(self):
        trials = self._passing_trials()
        for t in trials:
            if t["cell_id"] == "prose_seeded__t0.8":
                t["token_ids"] = [5, 6, 7, 8]
                t["token_sha256"] = matrix.token_sha256(t["token_ids"])
        report = analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(report["passed"])
        self.assertTrue(report["seed_divergence_failures"])

    def test_negative_control_fails_when_sampled_matches_greedy_anchor(self):
        trials = self._passing_trials()
        for t in trials:
            if t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 424242:
                t["token_ids"] = [1, 2, 3, 4]
                t["token_sha256"] = matrix.token_sha256(t["token_ids"])
            elif t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 989898:
                t["token_ids"] = [1, 2, 3, 4]
                t["token_sha256"] = matrix.token_sha256(t["token_ids"])
            elif t["cell_id"] == "prose_seeded__t0.8" and t["seed"] == 1337:
                t["token_ids"] = [1, 2, 3, 4]
                t["token_sha256"] = matrix.token_sha256(t["token_ids"])
        report = analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(report["passed"])
        self.assertTrue(report["greedy_divergence_failures"])

    def test_gpu_timeout_recorded_cleanly_and_fails_gate(self):
        trials = self._passing_trials()
        trials[2]["ok"] = False
        trials[2]["error"] = "GpuTimeout"
        trials[2]["token_sha256"] = ""
        report = analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["gpu_timeouts"]), 1)

    def test_aggregation_excludes_warmup_and_computes_medians_iqr_and_deltas(self):
        summary = analysis.aggregate_metrics(self._passing_trials())
        cell = summary["prose_seeded__t0.0"]
        # target-only wall_ms = [190, 200, 210] for 4 tokens -> median e2e tok/s = 4 / 0.2 = 20.0 (warmup 4000 excluded)
        t_only = cell["arms"]["target-only"]
        self.assertEqual(t_only["n_trials"], 3)
        self.assertAlmostEqual(t_only["e2e_tok_per_sec"]["median"], 20.0, places=3)
        self.assertGreater(t_only["e2e_tok_per_sec"]["iqr"], 0.0)
        # fork-argmax wall_ms median 100ms -> 40.0 tok/s -> +20.0 (+100%) vs target-only
        f_arg = cell["arms"]["fork-argmax"]
        self.assertAlmostEqual(f_arg["e2e_tok_per_sec"]["median"], 40.0, places=3)
        self.assertAlmostEqual(f_arg["deltas"]["vs_target_only"]["e2e_tok_per_sec_delta"], 20.0, places=3)
        self.assertAlmostEqual(f_arg["acceptance_rate"]["median"], 0.75, places=4)
        self.assertAlmostEqual(f_arg["draft_ms_per_round"]["median"], 2.0, places=4)
        self.assertAlmostEqual(f_arg["verify_ms_per_round"]["median"], 15.0, places=4)
        self.assertAlmostEqual(f_arg["ingest_ms_per_round"]["median"], 1.0, places=4)
        # fork-crn wall_ms median 80ms -> 50.0 tok/s -> +10.0 (+25%) vs fork-argmax
        f_crn = cell["arms"]["fork-crn"]
        self.assertAlmostEqual(f_crn["deltas"]["vs_fork_argmax"]["e2e_tok_per_sec_delta"], 10.0, places=3)
        self.assertAlmostEqual(f_crn["deltas"]["vs_fork_argmax"]["e2e_tok_per_sec_pct"], 25.0, places=2)
        # target-only phases stay inapplicable (None), while upstream-6322 reports per-round phase timings.
        self.assertIsNone(t_only["draft_ms_per_round"])
        up = cell["arms"]["upstream-6322"]
        self.assertAlmostEqual(up["draft_ms_per_round"]["median"], 2.0, places=4)
        self.assertAlmostEqual(up["verify_ms_per_round"]["median"], 15.0, places=4)
        self.assertAlmostEqual(up["ingest_ms_per_round"]["median"], 1.0, places=4)

    def test_markdown_report_contains_provenance_parity_and_metrics_tables(self):
        trials = self._passing_trials()
        payload = {
            "schema": 1,
            "provenance": {
                "fork_git_sha": "aaa111",
                "upstream_git_sha": "80f66f0c6",
                "force_simd": False,
                "cli_args": ["run", "--mode", "synthetic"],
                "binaries": {"fork_mlx_tf_sha256": "b1", "upstream_mlx_tf_sha256": "b2"},
                "checkpoints": {"target_digest": "c1", "drafter_digest": "c2"},
                "host_before": {"chip": "Apple M3 Ultra", "ram_gib": 512.0},
                "lock": {"exclusive": True, "path": "/tmp/test.lock"},
            },
            "prompts": [{"prompt_id": "prose_seeded", "text": "Lighthouse", "pinned_prompt_tokens": 3}],
            "parity": analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER),
            "summary": analysis.aggregate_metrics(trials),
            "upstream_pr8_gates": {"ran": False, "reason": "skipped"},
        }
        md = analysis.render_markdown_report(payload)
        self.assertIn("4-Arm Ergo-dspark Temperature-Sweep Report", md)
        self.assertIn("Parity & Negative-Control Gates", md)
        self.assertIn("PASS", md)
        self.assertIn("fork-crn", md)
        self.assertIn("upstream-6322", md)
        self.assertIn("vs fork-argmax", md)


class SynthTests(unittest.TestCase):
    def test_generate_synthetic_checkpoints_is_deterministic_and_valid_safetensors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1, d1 = synth.write_synthetic_pair(root / "run1")
            t2, d2 = synth.write_synthetic_pair(root / "run2")

            self.assertEqual(synth.checkpoint_digest(t1), synth.checkpoint_digest(t2))
            self.assertEqual(synth.checkpoint_digest(d1), synth.checkpoint_digest(d2))

            t_cfg = json.loads((t1 / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(t_cfg["model_type"], "ergo")
            self.assertEqual(t_cfg["hidden_size"], 256)
            self.assertEqual(t_cfg["vocab_size"], 512)

            d_cfg = json.loads((d1 / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(d_cfg["architectures"], ["DSparkDraftModel"])
            self.assertEqual(d_cfg["dflash_config"]["target_layer_ids"], [0, 1, 3, 5, 7])

            tok = json.loads((t1 / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tok["model"]["vocab"]), 512)

            # Verify safetensors header length alignment and valid JSON.
            for st_path in (t1 / "model.safetensors", d1 / "model.safetensors"):
                raw = st_path.read_bytes()
                hdr_len = struct.unpack("<Q", raw[:8])[0]
                self.assertEqual(hdr_len % 8, 0)
                hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
                self.assertGreater(len(hdr), 5)


class RuntimeTests(unittest.TestCase):
    def test_exclusive_accel_lock_blocks_overlapping_acquisition_and_releases(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=0.1) as lk:
                self.assertTrue(lk.acquired)
                with self.assertRaises(TimeoutError):
                    with runtime.ExclusiveAccelLock(lock_path, timeout_s=0.1):
                        pass
            # After context exit, a subsequent acquisition succeeds.
            with runtime.ExclusiveAccelLock(lock_path, timeout_s=0.5) as lk2:
                self.assertTrue(lk2.acquired)

    def test_host_snapshot_sanitizes_private_paths_and_records_memory_and_load(self):
        snap = runtime.collect_host_snapshot()
        raw = json.dumps(snap)
        self.assertNotIn("/" + "Users/", raw)
        self.assertNotIn("/" + "home/", raw)
        self.assertIn("os", snap)
        self.assertIn("load_avg", snap)
        self.assertIn("competing_model_processes", snap)

    def test_upstream_timeout_patch_rewrites_30s_wait_and_produces_auditable_diff(self):
        src = (
            "    pub fn waitIdle(self: *Context) Error!void {\n"
            "        return self.waitIdleWithin(30_000);\n"
            "    }\n"
        )
        patched, meta = runtime.apply_wait_idle_timeout_patch_text(src, 300_000)
        self.assertIn("return self.waitIdleWithin(300_000);", patched)
        self.assertEqual(meta["old_timeout_ms"], 30000)
        self.assertEqual(meta["new_timeout_ms"], 300000)
        self.assertEqual(len(meta["diff_sha256"]), 64)
        self.assertIn("-        return self.waitIdleWithin(30_000);", meta["unified_diff"])
        self.assertIn("+        return self.waitIdleWithin(300_000);", meta["unified_diff"])

    def test_upstream_ergo_barrier_patch_rewrites_tg_sum_and_produces_auditable_diff(self):
        src = (
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    return sg_buf[0];\n"
            "}\n"
        )
        patched, meta = runtime.apply_ergo_barrier_patch_text(src)
        self.assertIn("float out = sg_buf[0];", patched)
        self.assertEqual(meta["name"], "ergo_tg_sum_256_trailing_barrier")
        self.assertEqual(len(meta["diff_sha256"]), 64)

    def test_pr8_upstream_gate_classifier_flags_known_failure_signatures(self):
        test_log = (
            "zig/src/families/uocr/serve.zig:12: error: cannot zero initialize non-nullable pointer\n"
            "zig/src/core/pair.zig:286: error: pair rank 0: the peer's beat stopped (PairPeerSilent)\n"
        )
        contract_log = (
            "program_source:319:47: error: reference type must have explicit address space qualifier\n"
            "inline size_t ink_prompt_rh(const InkPromptSeg& s\n"
            "error: LibraryLoad\n"
        )
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output=test_log,
            contract_exit=1,
            contract_output=contract_log,
        )
        by_id = {it["id"]: it for it in items}
        self.assertEqual(by_id["uocr_zeroes"]["status"], "still_fails_upstream")
        self.assertEqual(by_id["pair_error_log"]["status"], "still_fails_upstream")
        self.assertEqual(by_id["inkling2_prompt_baseline"]["status"], "still_fails_upstream")
        self.assertEqual(by_id["tfq5_splitk_backport"]["origin"], "upstream backport 447244190")
        self.assertEqual(by_id["qwen27_phase_trace_backport"]["origin"], "upstream backport 2454e7d75")

    def test_pr8_classifier_ignores_failed_command_dep_flags(self):
        test_log = "failed command: zig test -Odebug --dep bf16_round -Mroot=zig/src/xpu/root.zig\n"
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=1,
            test_output=test_log,
            contract_exit=1,
            contract_output="error: DFlash2MetalBits\n",
        )
        by_id = {it["id"]: it for it in items}
        self.assertEqual(by_id["bf16_round_lfm3_shims"]["status"], "undetermined")

    def test_greedy_divergence_detects_prefix_match_on_shorter_receipt_cell(self):
        trials = []
        for arm in matrix.ARM_ORDER:
            # 8-token greedy anchor
            trials.append(
                _trial(
                    arm=arm,
                    prompt_id="prose_seeded",
                    cell_id="prose_seeded__t0.0",
                    temperature=0.0,
                    seed=42,
                    round_idx=0,
                    token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                )
            )
            # 4-token sampled receipt cell whose tokens equal greedy[:4]
            for seed in (424242, 989898):
                trials.append(
                    _trial(
                        arm=arm,
                        prompt_id="prose_seeded",
                        cell_id="prose_seeded__t0.8_receipt",
                        temperature=0.8,
                        seed=seed,
                        round_idx=0,
                        token_ids=[1, 2, 3, 4],
                    )
                )
        report = analysis.evaluate_parity_gates(trials, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(report["passed"])
        self.assertTrue(report["greedy_divergence_failures"])

    def test_worker_session_handles_multiline_chunks_and_mid_run_gpu_timeout_without_broken_pipe(self):
        script = (
            "import sys, json\n"
            "sys.stdout.write(json.dumps({'ready': True}) + '\\n')\n"
            "sys.stdout.flush()\n"
            "line = sys.stdin.readline()\n"
            "# Write two JSON responses in one burst to exercise persistent rx buffer.\n"
            "sys.stdout.write(json.dumps({'ok': True, 'id': 1}) + '\\n' + json.dumps({'ok': True, 'id': 2}) + '\\n')\n"
            "sys.stdout.flush()\n"
            "_ = sys.stdin.readline()\n"
            "sys.stderr.write('error: GpuTimeout\\n')\n"
            "sys.stderr.flush()\n"
            "sys.exit(1)\n"
        )
        with runtime.ArmWorkerSession([sys.executable, "-c", script], startup_timeout_s=5.0, request_timeout_s=5.0) as w:
            r1 = w.request({"cmd": "run"})
            r2 = w.request({"cmd": "run"})
            self.assertEqual(r1["id"], 1)
            self.assertEqual(r2["id"], 2)
            r3 = w.request({"cmd": "run"})
            self.assertFalse(r3["ok"])
            self.assertEqual(r3["error"], "GpuTimeout")
            # Subsequent request on dead worker must NOT raise BrokenPipeError.
            r4 = w.request({"cmd": "run"})
            self.assertFalse(r4["ok"])
            self.assertEqual(r4["error"], "GpuTimeout")

    def test_run_arm_session_records_startup_gpu_timeout_cleanly(self):
        script = "import sys; sys.stderr.write('error: GpuTimeout\\n'); sys.exit(1)\n"
        spec = matrix.build_matrix_spec(profile="smoke", temperatures=[0.0], prompt_filter=["prose_seeded"], repeats=1)
        trials, ready = cli._run_arm_session(
            [sys.executable, "-c", script],
            arm="upstream-6322",
            arm_order=matrix.ARM_ORDER,
            round_idx=0,
            cells=spec.cells,
            prompt_ids_by_id={"prose_seeded": [1, 2, 3]},
            warmup_tokens=4,
        )
        self.assertFalse(ready["ready"])
        self.assertEqual(ready["error"], "GpuTimeout")
        self.assertEqual(len(trials), 1)
        self.assertEqual(trials[0]["error"], "GpuTimeout")

    def test_resolve_lock_path_and_worker_quant_parity(self):
        with mock.patch.dict(os.environ, {"TF_GPU_LOCK": "/tmp/env-gpu.lock"}, clear=False):
            p_env, kind_env = runtime.resolve_lock_path(None)
            self.assertEqual(p_env, Path("/tmp/env-gpu.lock"))
            self.assertEqual(kind_env, "configured_env")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TF_GPU_LOCK", None)
            p_def, kind_def = runtime.resolve_lock_path(None)
            self.assertEqual(kind_def, "default_shared")
            self.assertTrue(str(p_def).endswith(runtime.DEFAULT_SHARED_LOCK_NAME))

        wcfg = cli.WorkerConfig(
            fork_worker_bin=Path("/tmp/fw"),
            upstream_worker_bin=Path("/tmp/uw"),
            model_dir=Path("/tmp/m"),
            draft_dir=Path("/tmp/d"),
            fork_draft_quant="bf16",
            upstream_draft_quant="bf16",
            max_context=1024,
            force_simd=True,
        )
        self.assertIn("--bf16-draft", wcfg.cmd_for_arm("upstream-6322"))
        self.assertIn("--force-simd", wcfg.cmd_for_arm("upstream-6322"))
        self.assertNotIn("--draft", wcfg.cmd_for_arm("target-only"))

    def test_write_text_atomic_replaces_content_without_temp_leftovers(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "report.json"
            runtime.write_text_atomic(target, '{"v":1}\n')
            runtime.write_text_atomic(target, '{"v":2}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"v":2}\n')
            self.assertEqual([p.name for p in Path(td).iterdir()], ["report.json"])

    def test_pr8_classifier_marks_passing_contract_run_fixed_even_with_pass_lines(self):
        items = pr8_audit.classify_pr8_upstream_gates(
            test_exit=0,
            test_output="PASS metal_q27\n",
            contract_exit=0,
            contract_output="PASS metal_q27.zig: ok\nSUMMARY 1169 pass\n",
        )
        for it in items:
            self.assertEqual(it["status"], "fixed_upstream", it)

    def test_parity_guards_fail_closed_on_missing_fork_arms_and_missing_prompt_ids(self):
        only_up = [
            _trial(
                arm="upstream-6322",
                prompt_id="prose_seeded",
                cell_id="prose_seeded__t0.0",
                temperature=0.0,
                seed=42,
                round_idx=0,
                token_ids=[1, 2, 3],
                prompt_token_ids=[],
            )
        ]
        rep = analysis.evaluate_parity_gates(only_up, expected_arms=matrix.ARM_ORDER)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["fork_3arm_passed"])
        self.assertTrue(rep["prompt_pin_failures"])

    def test_matrix_deduplicates_seeds_and_respects_explicit_max_tokens_on_receipt_cell(self):
        spec = matrix.build_matrix_spec(
            profile="full",
            temperatures=[0.8],
            prompt_filter=["prose_seeded"],
            seeds=[42, 42, 1337, 9001],
            max_tokens=32,
        )
        receipt = next(c for c in spec.cells if c.cell_id == "prose_seeded__t0.8_receipt")
        self.assertEqual(receipt.max_tokens, 32)
        self.assertEqual(len(receipt.seeds), len(set(receipt.seeds)))
        with self.assertRaises(ValueError):
            matrix.build_matrix_spec(profile="full", max_tokens=0)

    def test_worker_session_survives_large_stderr_and_invalid_json_stdout(self):
        script = (
            "import sys, json\n"
            "sys.stderr.write('X' * 131072 + '\\n')\n"
            "sys.stderr.flush()\n"
            "sys.stdout.write(json.dumps({'ready': True}) + '\\n')\n"
            "sys.stdout.flush()\n"
            "_ = sys.stdin.readline()\n"
            "sys.stdout.write('not-json-noise\\n')\n"
            "sys.stdout.flush()\n"
        )
        with runtime.ArmWorkerSession([sys.executable, "-c", script], startup_timeout_s=5.0, request_timeout_s=5.0) as w:
            resp = w.request({"cmd": "run"})
            self.assertFalse(resp["ok"])
            self.assertEqual(resp["error"], "InvalidWorkerJson")


if __name__ == "__main__":
    unittest.main()
