"""Exclusive accelerator locking, host provenance, isolated upstream Arm D builds, and worker sessions."""
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import select
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .pr8_audit import classify_pr8_upstream_gates, run_upstream_pr8_audit
from .synth import file_sha256

__all__ = [
    "ArmWorkerSession",
    "ExclusiveAccelLock",
    "UpstreamWorktree",
    "apply_ergo_barrier_patch_text",
    "apply_wait_idle_timeout_patch_text",
    "build_fork_artifacts",
    "classify_pr8_upstream_gates",
    "collect_host_snapshot",
    "git_info",
    "resolve_zig_bin",
    "run_upstream_pr8_audit",
]

UPSTREAM_WORKER_SRC = Path(__file__).resolve().parent / "upstream_worker.zig"
COMPETING_PROCESS_PATTERNS = ("mlx_tf", "tensorfold-native", "ollama", "llama-server", "mlx_lm")


def resolve_zig_bin(explicit: Optional[str] = None) -> str:
    """Resolve the Zig 0.17.0 executable from explicit arg, ZIG_BIN env var, or PATH."""
    for cand in (explicit, os.environ.get("ZIG_BIN"), shutil.which("zig")):
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    raise FileNotFoundError("zig executable not found; pass --zig-bin PATH or set ZIG_BIN / PATH")


def git_info(repo_root: Path, ref: str = "HEAD") -> Tuple[str, bool]:
    """Return (resolved 40-char SHA, dirty_flag) for a local git checkout."""
    sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", ref], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip())
    return sha, dirty


def _sanitize_text(text: str) -> str:
    """Strip local home paths so host diagnostics stay safe for publication."""
    return re.sub(r"/(?:Users|home)/[^/\s'\"]+", "<home>", text).strip()


class ExclusiveAccelLock:
    """Advisory exclusive flock guard guaranteeing single-process accelerator ownership."""

    def __init__(self, lock_path: Optional[Path], timeout_s: float = 30.0):
        self.lock_path = lock_path
        self.timeout_s = max(0.05, float(timeout_s))
        self._fh = None
        self.acquired = False

    def __enter__(self) -> "ExclusiveAccelLock":
        if self.lock_path is None:
            return self
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.lock_path.open("a+")
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.acquired = True
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    self._fh.close()
                    self._fh = None
                    raise TimeoutError(f"timed out acquiring exclusive accelerator lock: {self.lock_path}")
                time.sleep(0.05)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fh is not None:
            try:
                if self.acquired:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None
                self.acquired = False


def _run_quick(cmd: Sequence[str], timeout: float = 5.0) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=timeout)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def collect_host_snapshot() -> Dict[str, Any]:
    """Capture sanitized chip, OS, memory pressure, load average, thermal, and competing-process snapshot."""
    chip = _run_quick(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or platform.machine()
    mem_raw = _run_quick(["sysctl", "-n", "hw.memsize"])
    ram_gib = round(int(mem_raw) / (1024 ** 3), 2) if mem_raw.isdigit() else None
    os_ver = _run_quick(["sw_vers", "-productVersion"]) or platform.release()
    os_build = _run_quick(["sw_vers", "-buildVersion"])

    vm_stats: Dict[str, int] = {}
    vm_raw = _run_quick(["vm_stat"])
    page_size = 16384
    m_page = re.search(r"page size of (\d+) bytes", vm_raw)
    if m_page:
        page_size = int(m_page.group(1))
    for key, label in (
        ("pages_free", "Pages free"),
        ("pages_active", "Pages active"),
        ("pages_inactive", "Pages inactive"),
        ("pages_wired", "Pages wired down"),
        ("pages_compressed", "Pages occupied by compressor"),
    ):
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm_raw)
        if m:
            vm_stats[key] = int(m.group(1))
    free_gib = round(vm_stats["pages_free"] * page_size / (1024 ** 3), 2) if "pages_free" in vm_stats else None
    wired_gib = round(vm_stats["pages_wired"] * page_size / (1024 ** 3), 2) if "pages_wired" in vm_stats else None

    therm = _sanitize_text(_run_quick(["pmset", "-g", "therm"]))
    ps_raw = _run_quick(["ps", "-Ao", "pid=,comm="])
    competing: List[str] = []
    my_pid = os.getpid()
    for line in ps_raw.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        if int(parts[0]) == my_pid:
            continue
        comm = Path(parts[1]).name
        if any(pat in comm for pat in COMPETING_PROCESS_PATTERNS):
            competing.append(comm)

    try:
        load_avg = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load_avg = []

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": f"{platform.system()} {os_ver}" + (f" ({os_build})" if os_build else ""),
        "chip": _sanitize_text(chip),
        "ram_gib": ram_gib,
        "free_ram_gib": free_gib,
        "wired_ram_gib": wired_gib,
        "load_avg": load_avg,
        "thermal": therm.splitlines()[-1] if therm else "unavailable",
        "competing_model_processes": sorted(competing),
    }


def apply_wait_idle_timeout_patch_text(src_text: str, timeout_ms: int) -> Tuple[str, Dict[str, Any]]:
    """Rewrite upstream Context.waitIdle's 30 s bound in memory and return patched text plus auditable diff."""
    if timeout_ms < 30_000:
        raise ValueError("upstream wait timeout override must be >= 30000 ms")
    target = "return self.waitIdleWithin(30_000);"
    if target not in src_text:
        raise ValueError("expected `return self.waitIdleWithin(30_000);` in upstream metal4.zig")
    replacement = f"return self.waitIdleWithin({timeout_ms:_});"
    patched = src_text.replace(target, replacement, 1)
    diff = "".join(
        difflib.unified_diff(
            src_text.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile="a/engines/mlx_tf/src/metal4.zig",
            tofile="b/engines/mlx_tf/src/metal4.zig",
            n=2,
        )
    )
    return patched, {
        "name": "wait_idle_timeout_override",
        "file": "engines/mlx_tf/src/metal4.zig",
        "old_timeout_ms": 30_000,
        "new_timeout_ms": int(timeout_ms),
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "unified_diff": diff,
    }


def apply_ergo_barrier_patch_text(src_text: str) -> Tuple[str, Dict[str, Any]]:
    """Add missing trailing threadgroup_barrier in upstream ergo_tg_sum_256 and return auditable diff."""
    target = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    return sg_buf[0];\n}"
    if target not in src_text:
        raise ValueError("expected unguarded `return sg_buf[0];` in upstream ergo.metal")
    replacement = (
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float out = sg_buf[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return out;\n}"
    )
    patched = src_text.replace(target, replacement, 1)
    diff = "".join(
        difflib.unified_diff(
            src_text.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile="a/engines/mlx_tf/kernels/ergo.metal",
            tofile="b/engines/mlx_tf/kernels/ergo.metal",
            n=2,
        )
    )
    return patched, {
        "name": "ergo_tg_sum_256_trailing_barrier",
        "file": "engines/mlx_tf/kernels/ergo.metal",
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "unified_diff": diff,
    }


def build_fork_artifacts(repo_root: Path, zig_bin: str) -> Dict[str, Any]:
    """Build fork ReleaseFast mlx_tf and mlx_tf_sweep_worker binaries and return paths + SHA-256 digests."""
    mlx_dir = repo_root / "engines" / "mlx_tf"
    subprocess.run([zig_bin, "build", "install", "sweep-worker", "-Drelease=true"], cwd=mlx_dir, check=True)
    mlx_bin = mlx_dir / "zig-out" / "bin" / "mlx_tf"
    worker_bin = mlx_dir / "zig-out" / "bin" / "mlx_tf_sweep_worker"
    return {
        "mlx_tf_bin": mlx_bin,
        "worker_bin": worker_bin,
        "mlx_tf_sha256": file_sha256(mlx_bin),
        "worker_sha256": file_sha256(worker_bin),
    }


class UpstreamWorktree:
    """Isolated detached git worktree for building and auditing upstream #6322 (Arm D)."""

    def __init__(
        self,
        repo_root: Path,
        upstream_ref: str,
        zig_bin: str,
        *,
        wait_timeout_ms: Optional[int] = None,
        ergo_barrier_fix: bool = False,
        keep_worktree: bool = False,
    ):
        self.repo_root = repo_root
        self.upstream_ref = upstream_ref
        self.zig_bin = zig_bin
        self.wait_timeout_ms = wait_timeout_ms
        self.ergo_barrier_fix = ergo_barrier_fix
        self.keep_worktree = keep_worktree
        self.tmp_parent: Optional[Path] = None
        self.worktree_dir: Optional[Path] = None
        self.git_sha: str = ""
        self.local_patches: List[Dict[str, Any]] = []
        self.mlx_tf_bin: Optional[Path] = None
        self.worker_bin: Optional[Path] = None
        self.mlx_tf_sha256: str = ""
        self.worker_sha256: str = ""

    def __enter__(self) -> "UpstreamWorktree":
        self.git_sha = subprocess.check_output(
            ["git", "-C", str(self.repo_root), "rev-parse", "--verify", f"{self.upstream_ref}^{{commit}}"],
            text=True,
        ).strip()
        self.tmp_parent = Path(tempfile.mkdtemp(prefix="tf-sweep-armd-"))
        self.worktree_dir = self.tmp_parent / "upstream"
        subprocess.run(
            ["git", "-C", str(self.repo_root), "worktree", "add", "--detach", str(self.worktree_dir), self.git_sha],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        if self.wait_timeout_ms is not None:
            m4_path = self.worktree_dir / "engines" / "mlx_tf" / "src" / "metal4.zig"
            patched, meta = apply_wait_idle_timeout_patch_text(
                m4_path.read_text(encoding="utf-8"), self.wait_timeout_ms
            )
            m4_path.write_text(patched, encoding="utf-8")
            self.local_patches.append(meta)
        if self.ergo_barrier_fix:
            em_path = self.worktree_dir / "engines" / "mlx_tf" / "kernels" / "ergo.metal"
            patched, meta = apply_ergo_barrier_patch_text(em_path.read_text(encoding="utf-8"))
            em_path.write_text(patched, encoding="utf-8")
            self.local_patches.append(meta)
        self._build()
        return self

    def _build(self) -> None:
        assert self.worktree_dir is not None
        mlx_dir = self.worktree_dir / "engines" / "mlx_tf"
        subprocess.run([self.zig_bin, "build", "-Drelease=true"], cwd=mlx_dir, check=True)
        self.mlx_tf_bin = mlx_dir / "zig-out" / "bin" / "mlx_tf"
        self.mlx_tf_sha256 = file_sha256(self.mlx_tf_bin)

        staged_src = mlx_dir / "src" / "_upstream_sweep_worker.zig"
        out_bin = mlx_dir / "zig-out" / "bin" / "upstream_sweep_worker"
        shutil.copyfile(UPSTREAM_WORKER_SRC, staged_src)
        try:
            subprocess.run(
                [
                    self.zig_bin,
                    "build-exe",
                    "-OReleaseFast",
                    "-lc",
                    "-lobjc",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    "-framework",
                    "ImageIO",
                    "-framework",
                    "CoreGraphics",
                    "-framework",
                    "CoreFoundation",
                    "--dep",
                    "shaders",
                    f"-Mroot={staged_src}",
                    f"-Mshaders={mlx_dir / 'kernels' / 'embed.zig'}",
                    f"-femit-bin={out_bin}",
                ],
                cwd=mlx_dir,
                check=True,
            )
        finally:
            if staged_src.exists():
                staged_src.unlink()
        self.worker_bin = out_bin
        self.worker_sha256 = file_sha256(out_bin)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.keep_worktree:
            return
        if self.worktree_dir is not None:
            subprocess.run(
                ["git", "-C", str(self.repo_root), "worktree", "remove", "--force", str(self.worktree_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if self.tmp_parent is not None and self.tmp_parent.exists():
            shutil.rmtree(self.tmp_parent, ignore_errors=True)


class ArmWorkerSession:
    """Process-group-isolated single-arm JSONL worker session guaranteeing zero leaked processes."""

    def __init__(self, cmd: Sequence[str], *, startup_timeout_s: float = 600.0, request_timeout_s: float = 600.0):
        self.cmd = [str(c) for c in cmd]
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.proc: Optional[subprocess.Popen] = None
        self.ready_info: Dict[str, Any] = {}

    def _read_json_line(self, timeout_s: float) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        chunks = bytearray()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"worker timed out after {timeout_s:.1f}s")
            rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not rlist:
                if self.proc.poll() is not None:
                    break
                continue
            data = os.read(fd, 65536)
            if not data:
                break
            chunks.extend(data)
            if b"\n" in chunks:
                line = bytes(chunks).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                if line:
                    return json.loads(line)
                chunks = bytearray(bytes(chunks).split(b"\n", 1)[1])
        stderr_txt = ""
        if self.proc.stderr is not None:
            try:
                stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
            except OSError:
                pass
        if "GpuTimeout" in stderr_txt:
            return {"ok": False, "ready": False, "error": "GpuTimeout", "error_detail": _sanitize_text(stderr_txt)}
        raise RuntimeError(f"worker exited unexpectedly (rc={self.proc.poll()}): {_sanitize_text(stderr_txt)}")

    def __enter__(self) -> "ArmWorkerSession":
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            self.ready_info = self._read_json_line(self.startup_timeout_s)
        except Exception:
            self.close()
            raise
        if not self.ready_info.get("ready"):
            err = self.ready_info.get("error", "startup_failed")
            self.close()
            raise RuntimeError(f"worker failed startup: {err}")
        return self

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        return self._read_json_line(self.request_timeout_s)

    def close(self) -> None:
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
