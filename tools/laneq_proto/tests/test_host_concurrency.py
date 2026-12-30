#!/usr/bin/env python3
"""Verify test_bench_host uses exclusive mkdtemp dirs, preserves sentinels, survives concurrency, and leaves zero leftovers."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-test_bench_host>", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1]).resolve()
    if not exe.is_file():
        raise RuntimeError(f"test_bench_host binary not found: {exe}")

    serial = os.environ.get("LANEQ_TEST_SERIAL") == "1"
    n_workers = 8
    with tempfile.TemporaryDirectory(prefix="laneq_conc_test_") as td:
        root = Path(td)
        # Seed the exact deterministic path previously clobbered by unseeded std::rand() (16807)
        sentinel_dir = root / "laneq_st_host_16807"
        sentinel_dir.mkdir(parents=True)
        sentinel = sentinel_dir / "keep"
        sentinel.write_text("do_not_delete_sentinel")

        env = dict(os.environ, TMPDIR=str(root))
        # Avoid hammering real staged weights 8x in parallel; test_bench_host already checks real L0/L20 in its direct run
        env.pop("LANEQ_REAL_NATIVE_DIR", None)
        env.pop("LANEQ_REAL_EXL3_DIR", None)

        procs = []
        completed = []
        for idx in range(n_workers):
            w_env = dict(env, TMPDIR=str(root) + ("/" if (idx % 2 == 1) else ""))
            procs.append(
                subprocess.Popen([str(exe)], env=w_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            )
            if serial:
                completed.append(procs[-1].communicate(timeout=60))
        failures = []
        for idx, p in enumerate(procs):
            out, err = completed[idx] if serial else p.communicate(timeout=60)
            if p.returncode != 0:
                failures.append(f"worker {idx} exited {p.returncode}: {err or out}")
        if failures:
            raise RuntimeError("Concurrent test_bench_host failures:\n" + "\n".join(failures))

        if not sentinel.is_file() or sentinel.read_text() != "do_not_delete_sentinel":
            raise RuntimeError(f"Pre-existing sentinel {sentinel} was modified or deleted!")

        leftovers = sorted(p.name for p in root.iterdir() if p.name != "laneq_st_host_16807")
        if leftovers:
            raise RuntimeError(f"Temporary directories left behind in TMPDIR: {leftovers}")

    # Verify failed ScopedTempDir creation (missing / regular-file / unwritable TMPDIR)
    # exits nonzero WITHOUT clobbering pre-existing CWD files ('marker', 'keep') or creating CWD entries.
    with tempfile.TemporaryDirectory(prefix="laneq_badtmp_test_") as td:
        base = Path(td)
        cwd = base / "cwd"
        cwd.mkdir()
        (cwd / "marker").write_text("ORIGINAL")
        (cwd / "keep").write_text("ORIGINAL")

        reg_file = base / "not_a_dir"
        reg_file.write_text("regular file")
        ro_dir = base / "ro_dir"
        ro_dir.mkdir()
        os.chmod(ro_dir, 0o500)
        valid_tmp = base / "valid_tmp"
        valid_tmp.mkdir()

        bad_cases = [("missing", base / "missing_tmpdir"), ("regular_file", reg_file)]
        if os.geteuid() != 0:
            bad_cases.append(("unwritable", ro_dir))

        base_env = dict(os.environ)
        base_env.pop("LANEQ_REAL_NATIVE_DIR", None)
        base_env.pop("LANEQ_REAL_EXL3_DIR", None)

        try:
            for label, bad_tmp in bad_cases:
                r = subprocess.run(
                    [str(exe)],
                    cwd=cwd,
                    env=dict(base_env, TMPDIR=str(bad_tmp)),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=30,
                )
                if r.returncode == 0:
                    raise RuntimeError(f"Expected nonzero exit for {label} TMPDIR={bad_tmp}, got 0")
                if (cwd / "marker").read_text() != "ORIGINAL" or (cwd / "keep").read_text() != "ORIGINAL":
                    raise RuntimeError(f"Bad TMPDIR ({label}) clobbered pre-existing CWD marker/keep files!")
                cwd_entries = sorted(p.name for p in cwd.iterdir())
                if cwd_entries != ["keep", "marker"]:
                    raise RuntimeError(f"Bad TMPDIR ({label}) created unexpected CWD entries: {cwd_entries}")

            # Clean retry with valid TMPDIR must exit 0, keep CWD untouched, and leave valid_tmp empty.
            r_ok = subprocess.run(
                [str(exe)],
                cwd=cwd,
                env=dict(base_env, TMPDIR=str(valid_tmp)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )
            if r_ok.returncode != 0:
                raise RuntimeError(f"Retry with valid TMPDIR failed ({r_ok.returncode}): {r_ok.stderr or r_ok.stdout}")
            if (cwd / "marker").read_text() != "ORIGINAL" or (cwd / "keep").read_text() != "ORIGINAL":
                raise RuntimeError("Valid retry modified pre-existing CWD marker/keep files!")
            if sorted(p.name for p in cwd.iterdir()) != ["keep", "marker"]:
                raise RuntimeError("Valid retry created unexpected files in CWD!")
            if list(valid_tmp.iterdir()):
                raise RuntimeError(f"Valid retry left temp dirs behind: {list(valid_tmp.iterdir())}")
        finally:
            os.chmod(ro_dir, 0o700)

    mode = "serial" if serial else "parallel"
    print(
        f"PASS: test_host_concurrency ({n_workers} {mode} runs, sentinel preserved, "
        f"bad-TMPDIR CWD-safety verified, 0 leftover temp dirs)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
