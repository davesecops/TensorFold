"""Deterministic synthetic Ergo + Ergo-dspark checkpoint writer and auditable checkpoint digester."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Dict, Iterator, List, Sequence, Tuple

_FULL_HASH_MAX_BYTES = 64 * 1024 * 1024  # Only used when fast non-authoritative fingerprinting is explicitly requested.
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def _f32_to_bf16_u16(val: float) -> int:
    """Round IEEE-754 float32 to BF16 (round-to-nearest-even) matching Zig f32ToBf16."""
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        return (bits >> 16) | (1 if (bits & 0x007FFFFF) else 0)
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


def _det_f32_bytes(count: int, seed: int, scale: float, bias: float = 0.0) -> bytes:
    """Generate deterministic little-endian F32 tensor bytes via SHAKE-128 + 256-level lookup table."""
    lut = [struct.pack("<f", ((i / 127.5) - 1.0) * scale + bias) for i in range(256)]
    raw = hashlib.shake_128(f"f32:{seed}".encode("ascii")).digest(count)
    return b"".join(lut[b] for b in raw)


def _det_bf16_bytes(count: int, seed: int, scale: float, bias: float = 0.0) -> bytes:
    """Generate deterministic little-endian BF16 tensor bytes via SHAKE-128 + 256-level lookup table."""
    if scale == 0.0 and bias == 0.0:
        return b"\x00\x00" * count
    lut = [struct.pack("<H", _f32_to_bf16_u16(((i / 127.5) - 1.0) * scale + bias)) for i in range(256)]
    raw = hashlib.shake_128(f"bf16:{seed}".encode("ascii")).digest(count)
    return b"".join(lut[b] for b in raw)


def _write_safetensors(path: Path, tensors: Sequence[Tuple[str, str, Sequence[int], bytes]]) -> None:
    """Write an 8-byte-aligned safetensors archive from (name, dtype, shape, raw_bytes) specs."""
    header: Dict[str, dict] = {}
    offset = 0
    for name, dtype, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for _, _, _, raw in tensors:
            fh.write(raw)


def write_ascii_tokenizer(dir_path: Path, vocab_size: int = 512) -> None:
    """Write a deterministic BPE tokenizer mapping printable ASCII 32..126 to token IDs 32..126."""
    vocab: Dict[str, int] = {}
    for i in range(vocab_size):
        if 32 <= i <= 126:
            vocab[chr(i)] = i
        else:
            vocab[f"t{i}"] = i
    payload = {"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}}
    (dir_path / "tokenizer.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def write_synthetic_ergo_target(dir_path: Path) -> None:
    """Write a deterministic 8-layer Ergo target checkpoint + ASCII tokenizer compatible with fork and #6322."""
    dir_path.mkdir(parents=True, exist_ok=True)
    h, d0, nh, nkv, hd, vocab, n_layers = 256, 512, 4, 2, 128, 512, 8
    qkv_out = nh * hd + 2 * nkv * hd
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "hidden_size": h,
        "num_hidden_layers": n_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "local_attention_window": 16,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": 1.0,
        "num_dense_blocks": n_layers,
        "first_dense_intermediate_size": d0,
        "moe_intermediate_size": 256,
        "shared_intermediate_size": 256,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 1024,
        "eos_token_id": vocab - 1,
    }
    (dir_path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    write_ascii_tokenizer(dir_path, vocab)

    tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        ("tok_embeddings.weight", "F32", (vocab, h), _det_f32_bytes(vocab * h, 101, 0.5)),
        ("norm.weight", "F32", (h,), _det_f32_bytes(h, 102, 0.1, 1.0)),
        ("output.weight", "BF16", (vocab, h), _det_bf16_bytes(vocab * h, 103, 1.5)),
    ]
    for li in range(n_layers):
        b = 1000 + li * 37
        tensors.extend(
            [
                (f"layers.{li}.attention_norm.weight", "F32", (h,), _det_f32_bytes(h, b + 1, 0.1, 1.0)),
                (f"layers.{li}.attention.q_norm.weight", "F32", (hd,), _det_f32_bytes(hd, b + 2, 0.1, 1.0)),
                (f"layers.{li}.attention.k_norm.weight", "F32", (hd,), _det_f32_bytes(hd, b + 3, 0.1, 1.0)),
                (f"layers.{li}.post_attention_norm.weight", "F32", (h,), _det_f32_bytes(h, b + 4, 0.1, 1.0)),
                (f"layers.{li}.post_attention_residual.scale", "F32", (h,), _det_f32_bytes(h, b + 5, 0.5, -0.5)),
                (f"layers.{li}.ffn_norm.weight", "F32", (h,), _det_f32_bytes(h, b + 6, 0.1, 1.0)),
                (f"layers.{li}.post_ffn_norm.weight", "F32", (h,), _det_f32_bytes(h, b + 7, 0.1, 1.0)),
                (f"layers.{li}.post_ffn_residual.scale", "F32", (h,), _det_f32_bytes(h, b + 8, 0.5, -0.5)),
                (f"layers.{li}.attention.wqkv.weight", "BF16", (qkv_out, h), _det_bf16_bytes(qkv_out * h, b + 9, 0.08)),
                (f"layers.{li}.attention.wo.weight", "BF16", (h, nh * hd), _det_bf16_bytes(h * nh * hd, b + 10, 0.08)),
                (f"layers.{li}.feed_forward.up_proj.weight", "BF16", (d0, h), _det_bf16_bytes(d0 * h, b + 11, 0.08)),
                (f"layers.{li}.feed_forward.down_proj.weight", "BF16", (h, d0), _det_bf16_bytes(h * d0, b + 12, 0.08)),
            ]
        )
    _write_safetensors(dir_path / "model.safetensors", tensors)


def write_synthetic_dspark_drafter(dir_path: Path, sliding_window: int = 128) -> None:
    """Write a deterministic 2-layer DSpark drafter checkpoint compatible with fork and #6322."""
    dir_path.mkdir(parents=True, exist_ok=True)
    h, inter, nh, nkv, hd, vocab, rank, n_layers, n_taps = 256, 512, 4, 2, 128, 512, 32, 2, 5
    cfg = {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "block_size": 8,
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "sliding_window": sliding_window,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "markov_head_type": "vanilla",
        "markov_rank": rank,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "dflash_config": {
            "mask_token_id": 4,
            "projector_type": "dspark",
            "target_layer_ids": [0, 1, 3, 5, 7],
            "markov_rank": rank,
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
        },
    }
    (dir_path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        ("confidence_head.proj.bias", "BF16", (1,), _det_bf16_bytes(1, 201, 0.1, 0.35)),
        ("confidence_head.proj.weight", "BF16", (1, h + rank), _det_bf16_bytes(h + rank, 202, 0.05)),
        ("fc.weight", "BF16", (h, n_taps * h), _det_bf16_bytes(h * n_taps * h, 203, 0.05)),
        ("hidden_norm.weight", "BF16", (h,), _det_bf16_bytes(h, 204, 0.1, 1.0)),
        ("norm.weight", "BF16", (h,), _det_bf16_bytes(h, 205, 0.1, 1.0)),
        ("markov_head.markov_w1.weight", "BF16", (vocab, rank), _det_bf16_bytes(vocab * rank, 206, 0.15)),
        ("markov_head.markov_w2.weight", "BF16", (vocab, rank), _det_bf16_bytes(vocab * rank, 207, 0.15)),
    ]
    q_dim, kv_dim = nh * hd, nkv * hd
    for li in range(n_layers):
        b = 3000 + li * 29
        tensors.extend(
            [
                (f"layers.{li}.input_layernorm.weight", "BF16", (h,), _det_bf16_bytes(h, b + 1, 0.1, 1.0)),
                (f"layers.{li}.post_attention_layernorm.weight", "BF16", (h,), _det_bf16_bytes(h, b + 2, 0.1, 1.0)),
                (f"layers.{li}.self_attn.q_norm.weight", "BF16", (hd,), _det_bf16_bytes(hd, b + 3, 0.1, 1.0)),
                (f"layers.{li}.self_attn.k_norm.weight", "BF16", (hd,), _det_bf16_bytes(hd, b + 4, 0.1, 1.0)),
                (f"layers.{li}.self_attn.q_proj.weight", "BF16", (q_dim, h), _det_bf16_bytes(q_dim * h, b + 5, 0.08)),
                (f"layers.{li}.self_attn.k_proj.weight", "BF16", (kv_dim, h), _det_bf16_bytes(kv_dim * h, b + 6, 0.08)),
                (f"layers.{li}.self_attn.v_proj.weight", "BF16", (kv_dim, h), _det_bf16_bytes(kv_dim * h, b + 7, 0.08)),
                (f"layers.{li}.self_attn.o_proj.weight", "BF16", (h, q_dim), _det_bf16_bytes(h * q_dim, b + 8, 0.08)),
                (f"layers.{li}.mlp.gate_proj.weight", "BF16", (inter, h), _det_bf16_bytes(inter * h, b + 9, 0.08)),
                (f"layers.{li}.mlp.up_proj.weight", "BF16", (inter, h), _det_bf16_bytes(inter * h, b + 10, 0.08)),
                (f"layers.{li}.mlp.down_proj.weight", "BF16", (h, inter), _det_bf16_bytes(h * inter, b + 11, 0.08)),
            ]
        )
    _write_safetensors(dir_path / "model.safetensors", tensors)


def _path_occupied(path: Path) -> bool:
    """Return True if path exists as any filesystem entry, including a dangling symlink."""
    return path.exists() or path.is_symlink()


@contextlib.contextmanager
def _destination_publish_lock(root_dir: Path) -> Iterator[None]:
    """Serialize synthetic checkpoint publication per resolved destination without leaving dotfiles in root_dir."""
    key = hashlib.sha256(str(root_dir.resolve()).encode("utf-8")).hexdigest()[:24]
    lock_path = Path(tempfile.gettempdir()) / f"tf-ergo-synth-{key}.lock"
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _check_pair_destinations_free(target_dir: Path, drafter_dir: Path) -> None:
    """Fail closed before touching disk if either synthetic checkpoint destination already exists."""
    occupied = [str(p) for p in (target_dir, drafter_dir) if _path_occupied(p)]
    if occupied:
        raise FileExistsError(f"refusing to overwrite existing synthetic checkpoint destination(s): {', '.join(occupied)}")


def write_synthetic_pair(root_dir: Path) -> Tuple[Path, Path]:
    """Atomically stage and publish both synthetic checkpoints after verifying both destinations are free."""
    root_dir = Path(root_dir)
    target_dir = root_dir / "ergo_target"
    drafter_dir = root_dir / "ergo_dspark"
    with _destination_publish_lock(root_dir):
        _check_pair_destinations_free(target_dir, drafter_dir)
        root_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".synth-staging-", dir=str(root_dir)))
        staged_target = staging / "ergo_target"
        staged_drafter = staging / "ergo_dspark"
        target_published = False
        try:
            write_synthetic_ergo_target(staged_target)
            write_synthetic_dspark_drafter(staged_drafter)
            _check_pair_destinations_free(target_dir, drafter_dir)
            os.rename(staged_target, target_dir)
            target_published = True
            os.rename(staged_drafter, drafter_dir)
        except BaseException:
            if target_published and _path_occupied(target_dir):
                try:
                    os.rename(target_dir, staged_target)
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return target_dir, drafter_dir


def file_sha256(path: Path) -> str:
    """Stream-compute full SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_digest(dir_path: Path, *, hash_full_weights: bool = True) -> Dict[str, object]:
    """Compute an authoritative full-byte SHA-256 checkpoint digest (or explicit non-authoritative fast fingerprint)."""
    entries = []
    manifest_h = hashlib.sha256()
    total_bytes = 0
    for child in sorted(p for p in dir_path.iterdir() if p.is_file()):
        size = child.stat().st_size
        total_bytes += size
        if hash_full_weights or size <= _FULL_HASH_MAX_BYTES:
            digest = file_sha256(child)
            mode = "full_sha256"
        else:
            # Opt-in non-authoritative fast fingerprint for multi-GiB shards (head/tail 1 MiB + byte length).
            sh = hashlib.sha256()
            sh.update(str(size).encode("ascii"))
            with child.open("rb") as fh:
                head = fh.read(1024 * 1024)
                sh.update(head)
                if size > 1024 * 1024:
                    fh.seek(max(0, size - 1024 * 1024))
                    sh.update(fh.read(1024 * 1024))
            digest = sh.hexdigest()
            mode = "header_tail_size_sha256"
        entries.append({"name": child.name, "size_bytes": size, "mode": mode, "sha256": digest})
        manifest_h.update(f"{child.name}:{size}:{mode}:{digest}\n".encode("utf-8"))
    all_full = all(e["mode"] == "full_sha256" for e in entries)
    authoritative = bool(all_full)
    digest_mode = "full_sha256" if authoritative else "sampled_head_tail_non_authoritative"
    return {
        "manifest_sha256": manifest_h.hexdigest(),
        "authoritative": authoritative,
        "digest_mode": digest_mode,
        "requested_fast_fingerprint": not hash_full_weights,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
    }
