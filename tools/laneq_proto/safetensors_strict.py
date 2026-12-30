#!/usr/bin/env python3
"""Strict fail-closed safetensors reader & tensor validator for LaneQ CPU tools."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

DTYPE_ITEMSIZE: Dict[str, int] = {
    "U8": 1, "I8": 1, "F8_E8M0": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def _is_uint(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _validate_json_utf8(root: Any) -> Any:
    """Reject escaped lone UTF-16 surrogates anywhere in decoded JSON keys, values, or nested arrays."""
    stack: List[Any] = [root]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            try:
                cur.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError(f"Invalid lone UTF-16 surrogate in JSON string: {cur!r}") from exc
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    try:
                        k.encode("utf-8", errors="strict")
                    except UnicodeEncodeError as exc:
                        raise ValueError(f"Invalid lone UTF-16 surrogate in JSON key: {k!r}") from exc
                stack.append(v)
    return root


def _loads_strict(raw: bytes) -> Any:
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_dup_pairs,
        parse_constant=_reject_constant,
    )
    return _validate_json_utf8(parsed)


class SafetensorStore:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        idx_path = self.base_dir / "model.safetensors.index.json"
        with open(idx_path, "rb") as f:
            idx_obj = _loads_strict(f.read())
        if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
            raise ValueError(f"Malformed weight_map in {idx_path}")
        wm: Dict[str, str] = {}
        for k, v in idx_obj["weight_map"].items():
            if not isinstance(k, str) or not isinstance(v, str) or not v:
                raise ValueError(f"Invalid weight_map entry in {idx_path}: {k!r} -> {v!r}")
            wm[k] = v
        if not wm:
            raise ValueError(f"Empty weight_map in {idx_path}")
        self.weight_map = wm
        self._hdr_cache: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}

    def _get_header(self, shard: str) -> Tuple[int, int, Dict[str, Any]]:
        if shard in self._hdr_cache:
            return self._hdr_cache[shard]
        shard_path = self.base_dir / shard
        file_size = os.path.getsize(shard_path)
        if file_size < 8:
            raise ValueError(f"Safetensors shard too small ({file_size} B): {shard}")
        with open(shard_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > (1 << 28) or 8 + hdr_len > file_size:
                raise ValueError(f"Invalid safetensors header_len={hdr_len} (file_size={file_size}) in {shard}")
            hdr = _loads_strict(f.read(hdr_len))
        if not isinstance(hdr, dict):
            raise ValueError(f"Safetensors header must be a JSON object in {shard}")

        data_size = file_size - (8 + hdr_len)
        spans: List[Tuple[int, int, str]] = []
        for tkey, info in hdr.items():
            if tkey == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(f"Malformed tensor entry {tkey!r} in {shard}")
            dtype = info.get("dtype")
            shape = info.get("shape")
            offs = info.get("data_offsets")
            if not isinstance(dtype, str) or not dtype:
                raise ValueError(f"Invalid dtype for {tkey!r} in {shard}: {dtype!r}")
            if not isinstance(shape, list) or not all(_is_uint(d) for d in shape):
                raise ValueError(f"Invalid shape for {tkey!r} in {shard}: {shape!r}")
            if not isinstance(offs, list) or len(offs) != 2 or not (_is_uint(offs[0]) and _is_uint(offs[1])):
                raise ValueError(f"Invalid data_offsets for {tkey!r} in {shard}: {offs!r}")
            off0, off1 = offs[0], offs[1]
            if off1 < off0 or off1 > data_size:
                raise ValueError(
                    f"Out-of-bounds data_offsets [{off0}, {off1}) (data_size={data_size}) for {tkey!r} in {shard}"
                )
            if off1 > off0:
                spans.append((off0, off1, tkey))

        spans.sort(key=lambda x: (x[0], x[1]))
        for i in range(1, len(spans)):
            prev0, prev1, pk = spans[i - 1]
            cur0, cur1, ck = spans[i]
            if cur0 < prev1:
                raise ValueError(
                    f"Overlapping tensor spans in {shard}: {pk!r} [{prev0},{prev1}) vs {ck!r} [{cur0},{cur1})"
                )

        self._hdr_cache[shard] = (hdr_len, file_size, hdr)
        return hdr_len, file_size, hdr

    def read_tensor(
        self,
        key: str,
        allowed_dtypes: Set[str],
        expected_shape: Optional[Sequence[int]] = None,
    ) -> Tuple[bytes, Tuple[int, ...], str]:
        if key not in self.weight_map:
            raise KeyError(f"Key not found in weight_map: {key}")
        shard = self.weight_map[key]
        hdr_len, _, hdr = self._get_header(shard)
        if key not in hdr or key == "__metadata__":
            raise KeyError(f"Key not found in shard {shard}: {key}")
        info = hdr[key]
        dtype = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        if dtype not in allowed_dtypes:
            raise ValueError(f"Unsupported dtype for {key}: got {dtype!r}, expected one of {sorted(allowed_dtypes)}")
        if expected_shape is not None and shape != tuple(expected_shape):
            raise ValueError(f"Unexpected shape for {key}: got {shape}, expected {tuple(expected_shape)}")
        if dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"Unknown itemsize for dtype {dtype!r} ({key})")
        nelems = 1
        for d in shape:
            nelems *= d
        expected_bytes = nelems * DTYPE_ITEMSIZE[dtype]
        off0, off1 = info["data_offsets"]
        if off1 - off0 != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {key}: offsets span {off1 - off0} B, shape*itemsize={expected_bytes} B"
            )
        with open(self.base_dir / shard, "rb") as f:
            f.seek(8 + hdr_len + off0)
            buf = f.read(expected_bytes)
        if len(buf) != expected_bytes:
            raise IOError(f"Truncated read for {key} in {shard}: got {len(buf)} of {expected_bytes} B")
        return buf, shape, dtype

    def read_mxfp4_pair(
        self, prefix: str, expected_nk: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        exp_w = (expected_nk[0], expected_nk[1] // 2) if expected_nk else None
        wb, sh_w, _ = self.read_tensor(f"{prefix}.weight", {"I8", "U8"}, exp_w)
        if len(sh_w) != 2 or sh_w[0] == 0 or sh_w[1] == 0:
            raise ValueError(f"Invalid MXFP4 weight shape for {prefix}: {sh_w}")
        N, K = sh_w[0], sh_w[1] * 2
        if (N & 7) != 0 or (K & 127) != 0:
            raise ValueError(f"Unaligned MXFP4 dimensions for {prefix}: N={N}, K={K}")
        sb, _, _ = self.read_tensor(f"{prefix}.scale", {"F8_E8M0", "U8"}, (N, K // 32))
        w_u8 = np.frombuffer(wb, dtype=np.uint8)
        s_u8 = np.frombuffer(sb, dtype=np.uint8)
        if np.any(s_u8 == 255):
            raise ValueError(f"Invalid MXFP4 UE8M0 scale 255 in {prefix}.scale")
        return w_u8, s_u8, N, K

    def read_exl3_triple(
        self, prefix: str, N: int, K: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if (N & 127) != 0 or (K & 127) != 0:
            raise ValueError(f"Unaligned EXL3 dimensions for {prefix}: N={N}, K={K}")
        tr_b, _, _ = self.read_tensor(f"{prefix}.trellis", {"I16", "U16"}, (K // 16, N // 16, 40))
        su_b, _, _ = self.read_tensor(f"{prefix}.suh", {"F16"}, (K,))
        sv_b, _, _ = self.read_tensor(f"{prefix}.svh", {"F16"}, (N,))
        tr_u16 = np.frombuffer(tr_b, dtype=np.uint16)
        su_u16 = np.frombuffer(su_b, dtype=np.uint16)
        sv_u16 = np.frombuffer(sv_b, dtype=np.uint16)
        if np.any((su_u16 & 0x7C00) == 0x7C00):
            raise ValueError(f"Non-finite FP16 value in {prefix}.suh")
        if np.any((sv_u16 & 0x7C00) == 0x7C00):
            raise ValueError(f"Non-finite FP16 value in {prefix}.svh")
        return tr_u16, su_u16, sv_u16, len(tr_b) + len(su_b) + len(sv_b)
