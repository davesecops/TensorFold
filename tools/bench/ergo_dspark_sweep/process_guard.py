"""Signal-safe process-group management, exclusive accelerator locking, and JSONL worker sessions."""
import fcntl
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Sequence, Set, Tuple

_MANAGED_SIGNALS = tuple(s for s in (signal.SIGTERM, signal.SIGHUP) if hasattr(signal, s.name))
_BLOCK_MASK = frozenset(_MANAGED_SIGNALS + (signal.SIGINT,))


def sanitize_text(text: str) -> str:
    """Strip local home-directory paths so provenance and diagnostics stay safe for publication."""
    return re.sub(r"/(?:Users|home)/[^/\s'\"]+", "<home>", text).strip()


class TerminationSignal(BaseException):
    """Raised on SIGTERM/SIGHUP so context managers reap child groups before releasing locks or worktrees."""

    def __init__(self, signum: int):
        self.signum = int(signum)
        super().__init__(f"terminated by signal {signum}")


class _CancelState:
    depth: int = 0
    shield_depth: int = 0
    pending_signum: Optional[int] = None
    prev_handlers: Dict[int, Any] = {}
    active_procs: Set[subprocess.Popen] = set()
    active_pgids: Set[int] = set()


_STATE = _CancelState()


def _on_managed_signal(signum: int, _frame: Any) -> None:
    _STATE.pending_signum = signum
    if _STATE.shield_depth > 0:
        return
    raise TerminationSignal(signum)


class CancellationGuard:
    """Reference-counted signal guard ensuring SIGTERM/SIGHUP unwind context managers cleanly."""

    def __enter__(self) -> "CancellationGuard":
        if threading.current_thread() is threading.main_thread():
            if _STATE.depth == 0:
                _STATE.pending_signum = None
                _STATE.prev_handlers = {}
                for sig in _MANAGED_SIGNALS:
                    _STATE.prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_managed_signal)
            _STATE.depth += 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if threading.current_thread() is threading.main_thread() and _STATE.depth > 0:
            _STATE.depth -= 1
            if _STATE.depth == 0:
                pending = _STATE.pending_signum
                try:
                    if exc_type is not None or pending is not None:
                        reap_all_active_children(grace_s=1.5)
                finally:
                    for sig, prev in _STATE.prev_handlers.items():
                        signal.signal(sig, prev)
                    _STATE.prev_handlers = {}
                    _STATE.pending_signum = None
                if exc_type is None and pending is not None:
                    raise TerminationSignal(pending)


def _unblock_child_signals() -> None:
    """Restore unblocked signal mask inside newly forked child before exec."""
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_SETMASK, set())


def spawn_tracked_group(cmd: Sequence[str], **popen_kwargs: Any) -> subprocess.Popen:
    """Spawn a process in its own session with signal blocking across the child-registration window."""
    is_main = threading.current_thread() is threading.main_thread()
    has_sigmask = hasattr(signal, "pthread_sigmask")
    old_mask = None
    proc: Optional[subprocess.Popen] = None
    if is_main and has_sigmask:
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _BLOCK_MASK)
    try:
        if _STATE.pending_signum is not None:
            raise TerminationSignal(_STATE.pending_signum)
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            start_new_session=True,
            preexec_fn=_unblock_child_signals if has_sigmask else None,
            **popen_kwargs,
        )
        _STATE.active_procs.add(proc)
        _STATE.active_pgids.add(proc.pid)
        return proc
    finally:
        if is_main and has_sigmask and old_mask is not None:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            except BaseException:
                if proc is not None:
                    reap_proc_group(proc, grace_s=1.5)
                raise


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def reap_proc_group(proc: subprocess.Popen, *, grace_s: float = 2.0) -> None:
    """Terminate and reap an owned process group completely while shielding against re-entrant signals."""
    _STATE.shield_depth += 1
    pgid = proc.pid
    try:
        if proc.poll() is None or _pgid_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            deadline = time.monotonic() + max(0.1, grace_s)
            while time.monotonic() < deadline:
                if proc.poll() is not None and not _pgid_alive(pgid):
                    break
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=0.05)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    time.sleep(0.02)
        if proc.poll() is None or _pgid_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            kill_deadline = time.monotonic() + 3.0
            while _pgid_alive(pgid) and time.monotonic() < kill_deadline:
                time.sleep(0.02)
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _STATE.active_procs.discard(proc)
        _STATE.active_pgids.discard(pgid)
        _STATE.shield_depth = max(0, _STATE.shield_depth - 1)


def reap_all_active_children(*, grace_s: float = 1.5) -> None:
    """Reap every tracked child process group before releasing locks or removing worktrees."""
    _STATE.shield_depth += 1
    try:
        for proc in list(_STATE.active_procs):
            reap_proc_group(proc, grace_s=grace_s)
        for pgid in list(_STATE.active_pgids):
            if _pgid_alive(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                end = time.monotonic() + 2.0
                while _pgid_alive(pgid) and time.monotonic() < end:
                    time.sleep(0.02)
            _STATE.active_pgids.discard(pgid)
    finally:
        _STATE.shield_depth = max(0, _STATE.shield_depth - 1)


def run_bounded(
    cmd: Sequence[str],
    cwd: Path,
    timeout_s: float,
    *,
    check: bool = False,
) -> Tuple[int, str]:
    """Run a command in a tracked process group with strict timeout and signal-safe SIGTERM->SIGKILL reaping."""
    proc = spawn_tracked_group(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        reap_proc_group(proc, grace_s=3.0)
        try:
            out, _ = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            out = ""
        rc = 124
        out = out + f"\nERROR: timed out after {timeout_s:.0f}s\n"
    except BaseException:
        reap_proc_group(proc, grace_s=1.5)
        raise
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        _STATE.active_procs.discard(proc)
        _STATE.active_pgids.discard(proc.pid)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, list(cmd), output=out)
    return rc, out


class ExclusiveAccelLock:
    """Advisory exclusive flock guard that reaps all owned child process groups before releasing the lock."""

    def __init__(self, lock_path: Optional[Path], timeout_s: float = 30.0):
        self.lock_path = lock_path
        self.timeout_s = max(0.05, float(timeout_s))
        self._fh = None
        self.acquired = False
        self._guard = CancellationGuard()

    def __enter__(self) -> "ExclusiveAccelLock":
        self._guard.__enter__()
        if self.lock_path is None:
            return self
        try:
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
        except BaseException:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            self._guard.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        _STATE.shield_depth += 1
        try:
            reap_all_active_children(grace_s=1.5)
            if self._fh is not None:
                try:
                    if self.acquired:
                        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                finally:
                    self._fh.close()
                    self._fh = None
                    self.acquired = False
        finally:
            _STATE.shield_depth = max(0, _STATE.shield_depth - 1)
            self._guard.__exit__(exc_type, exc, tb)
        if exc_type is None and _STATE.shield_depth == 0 and _STATE.pending_signum is not None:
            raise TerminationSignal(_STATE.pending_signum)


class ArmWorkerSession:
    """Process-group-isolated single-arm JSONL worker session guaranteeing zero leaked processes."""

    def __init__(self, cmd: Sequence[str], *, startup_timeout_s: float = 600.0, request_timeout_s: float = 600.0):
        self.cmd = [str(c) for c in cmd]
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.proc: Optional[subprocess.Popen] = None
        self._stderr_file = None
        self.ready_info: Dict[str, Any] = {}
        self._rx_buf = bytearray()
        self.alive = False
        self.last_error: str = ""
        self.last_error_detail: str = ""

    def _read_stderr_tail(self, max_bytes: int = 4096) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0, os.SEEK_END)
            size = self._stderr_file.tell()
            self._stderr_file.seek(max(0, size - max_bytes))
            return self._stderr_file.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _pop_buffered_line(self) -> Optional[Dict[str, Any]]:
        while b"\n" in self._rx_buf:
            idx = self._rx_buf.index(b"\n")
            raw = bytes(self._rx_buf[:idx]).decode("utf-8", errors="replace").strip()
            del self._rx_buf[: idx + 1]
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"ok": False, "ready": False, "error": "InvalidWorkerJson", "error_detail": sanitize_text(raw[:240])}
        return None

    def _read_json_line(self, timeout_s: float) -> Dict[str, Any]:
        cached = self._pop_buffered_line()
        if cached is not None:
            return cached
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.alive = False
                self.last_error = "WorkerTimeout"
                self.last_error_detail = f"worker timed out after {timeout_s:.1f}s"
                return {"ok": False, "ready": False, "error": self.last_error, "error_detail": self.last_error_detail}
            rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
            if not rlist:
                if self.proc.poll() is not None:
                    break
                continue
            data = os.read(fd, 65536)
            if not data:
                break
            self._rx_buf.extend(data)
            parsed = self._pop_buffered_line()
            if parsed is not None:
                return parsed
        self.alive = False
        stderr_txt = self._read_stderr_tail()
        clean_err = sanitize_text(stderr_txt)
        if "GpuTimeout" in stderr_txt:
            self.last_error = "GpuTimeout"
            self.last_error_detail = clean_err
            return {"ok": False, "ready": False, "error": "GpuTimeout", "error_detail": clean_err}
        self.last_error = f"WorkerExited({self.proc.poll()})"
        self.last_error_detail = clean_err
        return {"ok": False, "ready": False, "error": self.last_error, "error_detail": clean_err}

    def __enter__(self) -> "ArmWorkerSession":
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")
        try:
            self.proc = spawn_tracked_group(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
            )
            self.alive = True
            self.ready_info = self._read_json_line(self.startup_timeout_s)
        except BaseException:
            self.close(fast=True)
            raise
        if not self.ready_info.get("ready"):
            err = str(self.ready_info.get("error") or "startup_failed")
            detail = str(self.ready_info.get("error_detail") or "")
            self.last_error = err
            self.last_error_detail = detail
            self.close(fast=True)
            raise RuntimeError(f"worker failed startup: {err}" + (f" ({detail})" if detail else ""))
        return self

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.alive or self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            self.alive = False
            return {"ok": False, "error": self.last_error or "WorkerExited", "error_detail": self.last_error_detail}
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except OSError as exc:
            self.alive = False
            self.last_error = self.last_error or f"PipeError({type(exc).__name__})"
            self.last_error_detail = self.last_error_detail or sanitize_text(str(exc))
            return {"ok": False, "error": self.last_error, "error_detail": self.last_error_detail}
        return self._read_json_line(self.request_timeout_s)

    def close(self, *, fast: bool = False) -> None:
        self.alive = False
        proc = self.proc
        self.proc = None
        _STATE.shield_depth += 1
        try:
            if proc is not None:
                if not fast and _STATE.pending_signum is None and proc.poll() is None and proc.stdin is not None:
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
                reap_proc_group(proc, grace_s=1.5 if (fast or _STATE.pending_signum is not None) else 3.0)
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
        finally:
            if self._stderr_file is not None:
                try:
                    self._stderr_file.close()
                except OSError:
                    pass
                self._stderr_file = None
            _STATE.shield_depth = max(0, _STATE.shield_depth - 1)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(fast=(exc_type is not None or _STATE.pending_signum is not None))
        if exc_type is None and _STATE.shield_depth == 0 and _STATE.pending_signum is not None:
            raise TerminationSignal(_STATE.pending_signum)
