"""Host provenance, artifact builds, isolated upstream Arm D worktrees, and re-exported process/lock guards."""
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .process_guard import (
    _STATE,
    ArmWorkerSession,
    CancellationGuard,
    ExclusiveAccelLock,
    TerminationSignal,
    reap_all_active_children,
    run_bounded,
    sanitize_text,
)
from .synth import file_sha256
from .upstream_patch import (
    apply_ergo_barrier_patch_text,
    apply_upstream_phase_timing_patch_texts,
    apply_wait_idle_timeout_patch_text,
)

__all__ = [
    "ArmWorkerSession",
    "CancellationGuard",
    "DEFAULT_SHARED_LOCK_NAME",
    "ExclusiveAccelLock",
    "TerminationSignal",
    "UpstreamWorktree",
    "apply_ergo_barrier_patch_text",
    "apply_upstream_phase_timing_patch_texts",
    "apply_wait_idle_timeout_patch_text",
    "build_fork_artifacts",
    "collect_host_snapshot",
    "git_info",
    "reap_all_active_children",
    "resolve_lock_path",
    "resolve_zig_bin",
    "run_bounded",
    "sanitize_text",
    "write_text_atomic",
]

UPSTREAM_WORKER_SRC = Path(__file__).resolve().parent / "upstream_worker.zig"
COMPETING_PROCESS_PATTERNS = ("mlx_tf", "tensorfold-native", "ollama", "llama-server", "mlx_lm")
DEFAULT_SHARED_LOCK_NAME = "tensorfold-mlx-tf-sweep.lock"


def write_text_atomic(path: Path, content: str) -> None:
    """Write text atomically via same-directory temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def resolve_zig_bin(explicit: Optional[str] = None) -> str:
    """Resolve the Zig 0.17.0 executable from explicit arg, ZIG_BIN env var, or PATH."""
    for cand in (explicit, os.environ.get("ZIG_BIN"), shutil.which("zig")):
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    raise FileNotFoundError("zig executable not found; pass --zig-bin PATH or set ZIG_BIN / PATH")


def resolve_lock_path(explicit: Optional[str] = None) -> Tuple[Path, str]:
    """Resolve exclusive accelerator flock path from --lock-file, TF_GPU_LOCK, or host-shared default."""
    if explicit:
        return Path(explicit), "configured"
    env_lock = os.environ.get("TF_GPU_LOCK")
    if env_lock:
        return Path(env_lock), "configured_env"
    return Path(tempfile.gettempdir()) / DEFAULT_SHARED_LOCK_NAME, "default_shared"


def git_info(repo_root: Path, ref: str = "HEAD") -> Tuple[str, bool]:
    """Return (resolved 40-char SHA, dirty_flag) for a local git checkout."""
    sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", ref], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip())
    return sha, dirty


def _run_quick(cmd: Sequence[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=timeout).strip()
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

    therm = sanitize_text(_run_quick(["pmset", "-g", "therm"]))
    ps_raw = _run_quick(["ps", "-Ao", "pid=,comm="])
    competing: List[str] = []
    my_pid = os.getpid()
    for line in ps_raw.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) == my_pid:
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
        "chip": sanitize_text(chip),
        "ram_gib": ram_gib,
        "free_ram_gib": free_gib,
        "wired_ram_gib": wired_gib,
        "load_avg": load_avg,
        "thermal": therm.splitlines()[-1] if therm else "unavailable",
        "competing_model_processes": sorted(competing),
    }


def build_fork_artifacts(repo_root: Path, zig_bin: str, *, build_timeout_s: float = 600.0) -> Dict[str, Any]:
    """Build fork ReleaseFast mlx_tf and mlx_tf_sweep_worker binaries and return paths + SHA-256 digests."""
    mlx_dir = repo_root / "engines" / "mlx_tf"
    run_bounded([zig_bin, "build", "install", "sweep-worker", "-Drelease=true"], mlx_dir, build_timeout_s, check=True)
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
        build_timeout_s: float = 600.0,
        build_worker: bool = True,
    ):
        self.repo_root = repo_root
        self.upstream_ref = upstream_ref
        self.zig_bin = zig_bin
        self.wait_timeout_ms = wait_timeout_ms
        self.ergo_barrier_fix = ergo_barrier_fix
        self.keep_worktree = keep_worktree
        self.build_timeout_s = build_timeout_s
        self.build_worker = build_worker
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
        try:
            run_bounded(
                ["git", "-C", str(self.repo_root), "worktree", "add", "--detach", str(self.worktree_dir), self.git_sha],
                self.repo_root,
                300.0,
                check=True,
            )
            if self.build_worker:
                # Apply timing-only per-request phase accounting for Arm D and log exact diffs in provenance.
                ds_path = self.worktree_dir / "engines" / "mlx_tf" / "src" / "ergo_dspark.zig"
                dec_path = self.worktree_dir / "engines" / "mlx_tf" / "src" / "ergo_dspark_decode.zig"
                p_ds, p_dec, p_metas = apply_upstream_phase_timing_patch_texts(
                    ds_path.read_text(encoding="utf-8"),
                    dec_path.read_text(encoding="utf-8"),
                )
                ds_path.write_text(p_ds, encoding="utf-8")
                dec_path.write_text(p_dec, encoding="utf-8")
                self.local_patches.extend(p_metas)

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
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def revert_local_patches(self) -> None:
        """Restore pristine upstream source tree inside the temporary worktree before PR #8 auditing."""
        if self.worktree_dir is not None and self.local_patches:
            run_bounded(["git", "-C", str(self.worktree_dir), "checkout", "--", "."], self.worktree_dir, 60.0, check=True)

    def _build(self) -> None:
        assert self.worktree_dir is not None
        mlx_dir = self.worktree_dir / "engines" / "mlx_tf"
        run_bounded([self.zig_bin, "build", "-Drelease=true"], mlx_dir, self.build_timeout_s, check=True)
        self.mlx_tf_bin = mlx_dir / "zig-out" / "bin" / "mlx_tf"
        self.mlx_tf_sha256 = file_sha256(self.mlx_tf_bin)

        staged_src = mlx_dir / "src" / "_upstream_sweep_worker.zig"
        out_bin = mlx_dir / "zig-out" / "bin" / "upstream_sweep_worker"
        shutil.copyfile(UPSTREAM_WORKER_SRC, staged_src)
        try:
            run_bounded(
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
                mlx_dir,
                self.build_timeout_s,
                check=True,
            )
        finally:
            if staged_src.exists():
                staged_src.unlink()
        self.worker_bin = out_bin
        self.worker_sha256 = file_sha256(out_bin)

    def __exit__(self, exc_type, exc, tb) -> None:
        _STATE.shield_depth += 1
        try:
            reap_all_active_children(grace_s=1.5)
            if not self.keep_worktree:
                if self.worktree_dir is not None:
                    subprocess.run(
                        ["git", "-C", str(self.repo_root), "worktree", "remove", "--force", str(self.worktree_dir)],
                        cwd=self.repo_root,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=60.0,
                        check=False,
                    )
                if self.tmp_parent is not None and self.tmp_parent.exists():
                    shutil.rmtree(self.tmp_parent, ignore_errors=True)
        finally:
            _STATE.shield_depth = max(0, _STATE.shield_depth - 1)
        if exc_type is None and _STATE.shield_depth == 0 and _STATE.pending_signum is not None:
            raise TerminationSignal(_STATE.pending_signum)
