#!/usr/bin/env python3
"""Unit tests for strict fail-closed safetensors validation (safe under python3 -O)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from safetensors_strict import SafetensorStore


def _write_shard(root: Path, weight_map: Dict[str, str], hdr_obj: Dict[str, Any], payload: bytes, shard: str = "s.safetensors") -> None:
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    with open(root / shard, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def _expect_fail(fn, label: str) -> None:
    try:
        fn()
    except Exception:
        return
    raise RuntimeError(f"Expected failure for {label}, but succeeded")


def main() -> int:
    # 1. Valid MXFP4 + EXL3 fixture passes
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        N, K = 128, 128
        w_bytes = bytes([0x22] * (N * (K // 2)))
        s_bytes = bytes([120] * (N * (K // 32)))
        tr_bytes = np.zeros((K // 16, N // 16, 40), dtype=np.int16).tobytes()
        su_bytes = np.ones((K,), dtype=np.float16).tobytes()
        sv_bytes = np.ones((N,), dtype=np.float16).tobytes()

        off = 0
        hdr: Dict[str, Any] = {"__metadata__": {"note": "{{{ \"data_offsets\":[99,99] }"}}
        payload = bytearray()
        specs = [
            ("p.weight", "I8", [N, K // 2], w_bytes),
            ("p.scale", "F8_E8M0", [N, K // 32], s_bytes),
            ("p.trellis", "I16", [K // 16, N // 16, 40], tr_bytes),
            ("p.suh", "F16", [K], su_bytes),
            ("p.svh", "F16", [N], sv_bytes),
        ]
        wm = {}
        for k, dt, sh, b in specs:
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
            off += len(b)
            payload.extend(b)
            wm[k] = "s.safetensors"
        _write_shard(root, wm, hdr, bytes(payload))
        st = SafetensorStore(root)
        wu, su, rn, rk = st.read_mxfp4_pair("p", (N, K))
        if rn != N or rk != K or len(wu) != len(w_bytes) or len(su) != len(s_bytes):
            raise RuntimeError("Valid MXFP4 read mismatch")
        tr, suh, svh, nb = st.read_exl3_triple("p", N, K)
        if nb != len(tr_bytes) + len(su_bytes) + len(sv_bytes) or len(tr) != len(tr_bytes) // 2:
            raise RuntimeError("Valid EXL3 read mismatch")

    # 2. Malformed fixtures must ALL fail closed
    def check_bad(label: str, hdr_obj: Dict[str, Any], payload: bytes, action):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wm = {k: "s.safetensors" for k in hdr_obj if k != "__metadata__"}
            _write_shard(root, wm, hdr_obj, payload)
            _expect_fail(lambda: action(SafetensorStore(root)), label)

    # 2a. Transposed EXL3 trellis shape [N/16, K/16, 40] vs expected [K/16, N/16, 40]
    N2, K2 = 128, 256
    tr_sz = (K2 // 16) * (N2 // 16) * 80
    check_bad(
        "transposed trellis shape",
        {
            "p.trellis": {"dtype": "I16", "shape": [N2 // 16, K2 // 16, 40], "data_offsets": [0, tr_sz]},
            "p.suh": {"dtype": "F16", "shape": [K2], "data_offsets": [tr_sz, tr_sz + K2 * 2]},
            "p.svh": {"dtype": "F16", "shape": [N2], "data_offsets": [tr_sz + K2 * 2, tr_sz + K2 * 2 + N2 * 2]},
        },
        bytes(tr_sz + (K2 + N2) * 2),
        lambda st: st.read_exl3_triple("p", N2, K2),
    )

    # 2b. Wrong dtype F16 instead of I16 for trellis
    check_bad(
        "wrong trellis dtype F16",
        {
            "p.trellis": {"dtype": "F16", "shape": [K2 // 16, N2 // 16, 40], "data_offsets": [0, tr_sz]},
            "p.suh": {"dtype": "F16", "shape": [K2], "data_offsets": [tr_sz, tr_sz + K2 * 2]},
            "p.svh": {"dtype": "F16", "shape": [N2], "data_offsets": [tr_sz + K2 * 2, tr_sz + K2 * 2 + N2 * 2]},
        },
        bytes(tr_sz + (K2 + N2) * 2),
        lambda st: st.read_exl3_triple("p", N2, K2),
    )

    # 2c. Overlapping tensor spans
    check_bad(
        "overlapping tensor spans",
        {
            "a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
            "b": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]},
        },
        bytes(12),
        lambda st: st.read_tensor("a", {"U8"}, (8,)),
    )

    # 2d. NaN in suh / svh
    su_nan = np.ones((128,), dtype=np.float16)
    su_nan[7] = np.float16(np.nan)
    tr128 = 8 * 8 * 80
    check_bad(
        "NaN in suh",
        {
            "p.trellis": {"dtype": "I16", "shape": [8, 8, 40], "data_offsets": [0, tr128]},
            "p.suh": {"dtype": "F16", "shape": [128], "data_offsets": [tr128, tr128 + 256]},
            "p.svh": {"dtype": "F16", "shape": [128], "data_offsets": [tr128 + 256, tr128 + 512]},
        },
        bytes(tr128) + su_nan.tobytes() + np.ones((128,), dtype=np.float16).tobytes(),
        lambda st: st.read_exl3_triple("p", 128, 128),
    )

    # 2e. Malformed data_offsets: ["bad", 4], [0, 4, 8], out-of-bounds [0, 999]
    check_bad(
        "non-int data_offsets",
        {"a": {"dtype": "U8", "shape": [4], "data_offsets": ["bad", 4]}},
        bytes(4),
        lambda st: st.read_tensor("a", {"U8"}, (4,)),
    )
    check_bad(
        "3-element data_offsets",
        {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4, 8]}},
        bytes(8),
        lambda st: st.read_tensor("a", {"U8"}, (4,)),
    )
    check_bad(
        "out-of-bounds data_offsets",
        {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 999]}},
        bytes(4),
        lambda st: st.read_tensor("a", {"U8"}, (4,)),
    )

    # 2f. MXFP4 invalid scale 255
    wb = bytes(8 * 64)
    sb = bytes([120] * (8 * 4 - 1) + [255])
    check_bad(
        "MXFP4 scale 255",
        {
            "p.weight": {"dtype": "I8", "shape": [8, 64], "data_offsets": [0, len(wb)]},
            "p.scale": {"dtype": "F8_E8M0", "shape": [8, 4], "data_offsets": [len(wb), len(wb) + len(sb)]},
        },
        wb + sb,
        lambda st: st.read_mxfp4_pair("p", (8, 128)),
    )

    # 2g. Strict RFC 8259 JSON & decoded-key duplicate checks (raw header bytes)
    def check_raw_hdr(label: str, hdr_raw: bytes, payload: bytes, expect_ok: bool) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.safetensors.index.json").write_text('{"weight_map":{"a":"s.safetensors"}}')
            with open(root / "s.safetensors", "wb") as f:
                f.write(struct.pack("<Q", len(hdr_raw)) + hdr_raw + payload)
            if expect_ok:
                buf, sh, dt = SafetensorStore(root).read_tensor("a", {"U8"}, (4,))
                if dt != "U8" or sh != (4,) or len(buf) != 4:
                    raise RuntimeError(f"Valid escaped fixture {label} returned unexpected ({dt}, {sh}, {len(buf)})")
            else:
                _expect_fail(lambda: SafetensorStore(root).read_tensor("a", {"U8"}, (4,)), label)

    # Valid escaped dtype "\u00558" -> "U8", valid UTF-16 surrogate pair, and literal escaped backslash "\\uD800" MUST PASS
    check_raw_hdr(
        "valid escaped U8, UTF-8 surrogate pair, and literal \\\\uD800",
        b'{"__metadata__":{"note":"caf\\u00e9 \\uD83D\\uDE00 literal=\\\\uD800"},"a":{"dtype":"\\u00558","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=True,
    )

    # Malformed RFC 8259, escaped-duplicate, & lone-surrogate fixtures MUST FAIL
    check_raw_hdr(
        "duplicate shard key",
        b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}',
        bytes(8),
        expect_ok=False,
    )
    check_raw_hdr(
        "escaped duplicate dtype",
        b'{"a":{"dtype":"U8","dt\\u0079pe":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "escaped duplicate data_offsets",
        b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"data_\\u006fffsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "duplicate nested __metadata__ keys",
        b'{"__metadata__":{"k":"1","\\u006b":"2"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "leading-zero offset [00,4]",
        b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[00,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "invalid string escape \\q",
        b'{"__metadata__":{"x":"\\q"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "bare NaN in __metadata__",
        b'{"__metadata__":{"x":NaN},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "bare Infinity in __metadata__",
        b'{"__metadata__":{"x":Infinity},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "bare -Infinity in __metadata__",
        b'{"__metadata__":{"x":-Infinity},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    # Lone UTF-16 surrogates in shard header (value, lone low, reversed pair, object key, nested array)
    check_raw_hdr(
        "shard lone high surrogate \\uD800",
        b'{"__metadata__":{"x":"\\uD800"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "shard lone low surrogate \\uDC00",
        b'{"__metadata__":{"x":"\\uDC00"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "shard reversed surrogate pair \\uDC00\\uD800",
        b'{"__metadata__":{"x":"\\uDC00\\uD800"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "shard surrogate in object key",
        b'{"__metadata__":{"\\uD800":"v"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )
    check_raw_hdr(
        "shard surrogate in nested array",
        b'{"__metadata__":{"arr":["ok",["\\uD800"]]},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}',
        bytes(4),
        expect_ok=False,
    )

    def check_raw_idx(label: str, idx_raw: bytes, expect_ok: bool) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.safetensors.index.json").write_bytes(idx_raw)
            if expect_ok:
                st = SafetensorStore(root)
                if st.weight_map.get("a") != "s.safetensors":
                    raise RuntimeError(f"Valid index fixture {label} failed weight_map check")
            else:
                _expect_fail(lambda: SafetensorStore(root), label)

    check_raw_idx(
        "valid index with surrogate pair and literal \\\\uD800",
        b'{"metadata":{"note":"\\uD83D\\uDE00 \\\\uD800"},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=True,
    )
    check_raw_idx(
        "duplicate weight_map key",
        b'{"weight_map":{"a":"s1.safetensors","a":"s2.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "bare NaN in index.json",
        b'{"metadata":{"x":NaN},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "index lone high surrogate \\uD800",
        b'{"metadata":{"x":"\\uD800"},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "index lone low surrogate \\uDC00",
        b'{"metadata":{"x":"\\uDC00"},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "index reversed surrogate pair \\uDC00\\uD800",
        b'{"metadata":{"x":"\\uDC00\\uD800"},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "index surrogate in object key",
        b'{"metadata":{"\\uD800":"v"},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )
    check_raw_idx(
        "index surrogate in nested array",
        b'{"metadata":{"arr":["ok",["\\uD800"]]},"weight_map":{"a":"s.safetensors"}}',
        expect_ok=False,
    )

    # 3. Optional real L0 & L20 preservation check via env vars (zero hardcoded home paths)
    import os
    nat_env = os.environ.get("LANEQ_REAL_NATIVE_DIR", "")
    exl_env = os.environ.get("LANEQ_REAL_EXL3_DIR", "")
    if nat_env and exl_env:
        nat = SafetensorStore(Path(nat_env))
        exl = SafetensorStore(Path(exl_env))
        for layer in (0, 20):
            for proj, nk in (("w1", (2304, 5120)), ("w3", (2304, 5120)), ("w2", (5120, 2304))):
                pfx = f"layers.{layer}.ffn.experts.0.{proj}"
                nat.read_mxfp4_pair(pfx, nk)
                exl.read_exl3_triple(pfx, nk[0], nk[1])

    print("PASS: test_safetensors_strict (valid + escaped U8/UTF-8/literal \\\\uD800 + 29 malformed RFC 8259/surrogate/tensor fixtures verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
