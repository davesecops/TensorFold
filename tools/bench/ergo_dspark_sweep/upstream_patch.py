"""Auditable isolated text patches applied inside Arm D's temporary upstream worktree (never pushed)."""
import difflib
import hashlib
from typing import Any, Dict, List, Tuple


def _patch_meta(name: str, rel_file: str, before: str, after: str, **extra: Any) -> Dict[str, Any]:
    """Build a unified-diff provenance record for one isolated upstream worktree patch."""
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel_file}",
            tofile=f"b/{rel_file}",
            n=2,
        )
    )
    meta: Dict[str, Any] = {
        "name": name,
        "file": rel_file,
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "unified_diff": diff,
    }
    meta.update(extra)
    return meta


def apply_wait_idle_timeout_patch_text(src_text: str, timeout_ms: int) -> Tuple[str, Dict[str, Any]]:
    """Rewrite upstream Context.waitIdle's 30 s bound in memory and return patched text plus auditable diff."""
    if timeout_ms < 30_000:
        raise ValueError("upstream wait timeout override must be >= 30000 ms")
    target = "return self.waitIdleWithin(30_000);"
    if target not in src_text:
        raise ValueError("expected `return self.waitIdleWithin(30_000);` in upstream metal4.zig")
    replacement = f"return self.waitIdleWithin({timeout_ms:_});"
    patched = src_text.replace(target, replacement, 1)
    meta = _patch_meta(
        "wait_idle_timeout_override",
        "engines/mlx_tf/src/metal4.zig",
        src_text,
        patched,
        old_timeout_ms=30_000,
        new_timeout_ms=int(timeout_ms),
    )
    return patched, meta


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
    return patched, _patch_meta(
        "ergo_tg_sum_256_trailing_barrier",
        "engines/mlx_tf/kernels/ergo.metal",
        src_text,
        patched,
    )


def _replace_exact(text: str, target: str, replacement: str, *, count: int, label: str) -> str:
    """Replace an exact anchor count times or fail closed if upstream source diverged."""
    found = text.count(target)
    if found != count:
        raise ValueError(f"upstream phase timing patch anchor `{label}` expected {count} match(es), found {found}")
    return text.replace(target, replacement, count)


def apply_upstream_phase_timing_patch_texts(
    dspark_src: str,
    decode_src: str,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Instrument upstream ErgoDsparkDecoder with timing-only per-request prefill/draft/verify/ingest counters."""
    # 1. Add phase timing accumulators to ErgoDsparkDecoder in ergo_dspark.zig.
    dspark_target = (
        "pub const ErgoDsparkDecoder = struct {\n"
        "    a: std.mem.Allocator,\n"
        "    drafter: *ErgoDspark,\n"
    )
    dspark_repl = (
        "pub const ErgoDsparkDecoder = struct {\n"
        "    a: std.mem.Allocator,\n"
        "    drafter: *ErgoDspark,\n"
        "    last_prefill_ms: f64 = 0.0,\n"
        "    last_draft_ms: f64 = 0.0,\n"
        "    last_verify_ms: f64 = 0.0,\n"
        "    last_ingest_ms: f64 = 0.0,\n"
    )
    patched_dspark = _replace_exact(
        dspark_src, dspark_target, dspark_repl, count=1, label="ErgoDsparkDecoder fields"
    )

    # 2. Instrument both generate (greedy) and generateSampled (sampled) loops in ergo_dspark_decode.zig.
    dec = decode_src
    # Reset accumulators at entry of both generate and generateSampled.
    dec = _replace_exact(
        dec,
        "        m.reset();\n        self.drafter.reset();\n",
        (
            "        m.reset();\n"
            "        self.drafter.reset();\n"
            "        self.last_prefill_ms = 0.0;\n"
            "        self.last_draft_ms = 0.0;\n"
            "        self.last_verify_ms = 0.0;\n"
            "        self.last_ingest_ms = 0.0;\n"
        ),
        count=2,
        label="decoder reset",
    )
    # Bracket prefill in both generate and generateSampled.
    dec = _replace_exact(
        dec,
        "        const chunk_cap = @min(@as(usize, 128), m.max_rows);\n",
        "        const tp0 = nowMs();\n        const chunk_cap = @min(@as(usize, 128), m.max_rows);\n",
        count=2,
        label="prefill start",
    )
    dec = _replace_exact(
        dec,
        "        const td0 = nowMs();\n",
        "        self.last_prefill_ms = nowMs() - tp0;\n        const td0 = nowMs();\n",
        count=2,
        label="prefill end",
    )
    # Bracket tail single-token ingest in both paths.
    dec = _replace_exact(
        dec,
        "                try self.drafter.absorbContiguous(1);\n",
        (
            "                const ti_tail = nowMs();\n"
            "                try self.drafter.absorbContiguous(1);\n"
            "                self.last_ingest_ms += nowMs() - ti_tail;\n"
        ),
        count=2,
        label="tail absorbContiguous",
    )
    # Bracket draft proposal in both paths.
    dec = _replace_exact(
        dec,
        "            const prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);\n",
        (
            "            const t_dr0 = nowMs();\n"
            "            const prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);\n"
            "            self.last_draft_ms += nowMs() - t_dr0;\n"
        ),
        count=2,
        label="proposeBlock",
    )
    # Bracket target verifyChain in greedy and sampled paths.
    dec = _replace_exact(
        dec,
        "            const picks = try m.verifyChain(prop.tokens[0..verify_len]);\n",
        (
            "            const t_vr0 = nowMs();\n"
            "            const picks = try m.verifyChain(prop.tokens[0..verify_len]);\n"
            "            self.last_verify_ms += nowMs() - t_vr0;\n"
        ),
        count=1,
        label="greedy verifyChain",
    )
    dec = _replace_exact(
        dec,
        "            _ = try m.verifyChain(prop.tokens[0..verify_len]);\n",
        (
            "            const t_vr0 = nowMs();\n"
            "            _ = try m.verifyChain(prop.tokens[0..verify_len]);\n"
            "            self.last_verify_ms += nowMs() - t_vr0;\n"
        ),
        count=1,
        label="sampled verifyChain",
    )
    # Bracket drafter context ingest in both paths.
    dec = _replace_exact(
        dec,
        "            try self.drafter.absorbContiguous(keep_len);\n",
        (
            "            const t_in0 = nowMs();\n"
            "            try self.drafter.absorbContiguous(keep_len);\n"
            "            self.last_ingest_ms += nowMs() - t_in0;\n"
        ),
        count=2,
        label="loop absorbContiguous",
    )

    metas = [
        _patch_meta(
            "upstream_phase_timing_fields",
            "engines/mlx_tf/src/ergo_dspark.zig",
            dspark_src,
            patched_dspark,
        ),
        _patch_meta(
            "upstream_phase_timing_instrumentation",
            "engines/mlx_tf/src/ergo_dspark_decode.zig",
            decode_src,
            dec,
        ),
    ]
    return patched_dspark, dec, metas
