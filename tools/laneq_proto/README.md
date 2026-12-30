# LaneQ Apple9 Pair-LUT prototype (#171)

Standalone DeepSeek-V4.1-Flash routed-expert benchmark for Metal 3.2 and 4.0.
Each SIMD quad computes one channel per N8 strip. The fused W1+W3 projection
loads each BF16 activation vector once and feeds both sets of FP32 accumulators.
The epilogue applies the TensorFold clamp (10.0), SwiGLU and block-32 E4M3
activation quantization before W2. There are dedicated LaneQ kernels for
one, two, four and eight active rows, with partial slots masked.

- **LaneQ-2.6** uses a 32-entry half2 codebook, 4-bit signed K32 scales
  and sparse corrections. Each N8 × K128 payload is 336 bytes. X is unrotated.
- **LaneQ-3.0** uses a 32-entry half2 codebook with a pair sign bit and
  an FP32 row scale. Each N8 × K128 payload is 384 bytes. W1 and W3 share
  one signed K-only H128 input transform. W2 has its own input transform.

The kernels retain the packer ABI and FP32 oracle order. A staged lookup
table uses 32 consecutive uint entries (128 bytes). One SIMD group initializes
it before the K loop. The fused epilogue shares one peak per row and SIMD
group across the 32-channel block. A nonfinite value marks the peak as
infinite so all quantized outputs in the block propagate NaN.

The selected projections always cover 32 channels per threadgroup. Each
SIMD group computes one N8 strip in a 128-thread launch or two in a
64-thread launch. At four and eight hits the loop decodes eight pairs
per fragment and consumes two uint4 vectors from each X row. At one and
two hits it decodes four pairs and consumes one vector. There is no
weight prefetch across K iterations.

| Active hits | W1+W3 strips | W2 strips | 2.6 LUT for W1+W3 / W2 | 3.0 LUT for W1+W3 / W2 |
|---:|---:|---:|---|---|
| 1 | 1 | 2 | constant / staged | staged / staged |
| 2 | 2 | 2 | staged / staged | staged / constant |
| 4 | 2 | 2 | staged / staged | staged / staged |
| 8 | 1 | 2 | staged / staged | staged / staged |

## TensorFold production routed packs (#174)

Build the CPU converter with `make -j1 build/pack_dsv41_laneq3` and use one output
directory per format. The existing CLI and LQ3P v1 files remain the default.
For LQ26 pass `--format 2.6` on every conversion, resume and verification.

```sh
build/pack_dsv41_laneq3 --format 2.6 --threads 1 --src "$NATIVE" --layers 0 --dry-run
build/pack_dsv41_laneq3 --format 2.6 --threads 1 --src "$NATIVE" --dst "$PACK" --layers 0 --verify-only
python3 verify_routed_air.py
```

Dry-run reports the dense payload and empty CSR minimum. Each selected
correction adds four bytes. A conversion without either inspection flag
stages all selected layers before publishing. Each rename is atomic and a
synchronous failure triggers rollback. Keep readers off the directory during
publication. After interruption, verify the pack before use. Resume with
`--skip-existing` to check the recorded source and output digests.

Set `TF_DSV41_LANEQ_DIR` to the verified pack directory. Boot selects a
single ABI from the layer suffixes and rejects mixed or ambiguous sets.
`/v1/memory` reports `laneq2p6` or `laneq3p0`. Only 3.0 rotates inputs and
routed activations. Both use the existing `TF_DSV41_LANEQ_PREFILL_MMA`
switch (default on). Offline AIR proves loop structure. Measure latency on hardware.

## CPU and offline AIR checks

Run from this directory. Neither command acquires benchmark locks.

```sh
nice -n 19 make -j1 clean
nice -n 19 make -j1 all
```

When sharing a host that requires single-thread execution, use the serial
test configuration below. It forces the synchronous fallback for each C
worker and runs the eight temporary-directory cases sequentially. It cannot
qualify concurrent execution. Clean before and after to isolate these flags.

```sh
nice -n 19 make -j1 clean
nice -n 19 make -j1 test LANEQ_TEST_SERIAL=1 CC="clang -include tests/serial.h"
nice -n 19 make -j1 clean
```

The regular build compiles both metallibs in safe math mode, verifies the exact
35-entry kernel set per standard, and runs nine CPU suites. The AIR gate
checks for stack allocations through callees, bounds static LaneQ threadgroup
memory, and rejects integer multiplies, shuffles, barriers and shared writes
in LaneQ loops. It checks exact K128 lookup, device load and FP32 FMA counts.
The EXL3 anchor retains its MCG integer multiplies. The stamp, libraries and
JSON receipt are published only after both standards pass.

To reproduce the 48-matrix hash check and the 60-matrix fidelity comparison
using staged native and EXL3 2.5 bpw MCG weights, set the two directories and run

```sh
nice -n 19 /usr/bin/python3 -O run_fidelity_bakeoff.py \
  --native-dir "$NATIVE_DIR" --exl3-dir "$EXL3_DIR" --threads 8 --batch 32 \
  --out-json build/fidelity.json --out-pack-json build/packing.json
```

## Paired M3 Ultra benchmark

On the shared lab host, run the following command **inside the dual GPU
lock context**. The caller must hold the exclusive benchmark flock and
canonical HostExecutionLock for the entire process. The internal flock
alone does not acquire the host lease. Set RC_METALLIB to the precompiled
Metal 4.0 shuffle library from 130a2ef57.

```sh
./build/laneq_bench --no-internal-lock \
  --native-dir "$NATIVE_DIR" --exl3-dir "$EXL3_DIR" \
  --metallib build/laneq_metal40.metallib --rc-metallib "$RC_METALLIB" \
  --compare-metallib build/laneq_metal32.metallib \
  --schedule top6_row03 --order abba --layer 0 --experts 48 \
  --warmup 8 --reps 48 --codec all --out-json build/paired.json
```

The primary library supplies both anchors, including all six EXL3 dispatches.
Additional libraries supply LaneQ projections only. Use --compare-metallib
with libraries built for the launch geometry in the table. Comparisons require
full verification. Each peer must match the CPU-checked primary path
byte-for-byte on raw W1, activation, W2 and applicable rotations. For two
active hits the RC and both anchors run their existing r4 kernels with
inactive hits masked. The receipt records the actual kernels and per-rep
GPU durations in microseconds.

The MXFP4 check captures BF16 SwiGLU separately before quantization. At a
rounding boundary, the GPU and FP32 CPU can differ by one BF16 step and
round to different E4M3 codes. An adjacent value must also agree with the
CPU calculation evaluated in double precision and rounded via FP32. The
benchmark checks every quantized value bit-for-bit against an independent
CPU grid calculation on the captured input. The extra dispatch runs only
during verification. Raw W1 and W2 still require exact FP32 results.

With 48 experts the default top6_row03 schedule rotates two disjoint banks
of 24 experts. Each group of six shares R tokens. top6_b1 rotates eight
banks of six experts for a single token. uniform_stress touches all 48
experts at each multiplicity. Run all three schedules on layers 0 and 20.
ABBA reverses the full library and codec order on alternating repetitions.
Reported GB/s uses the touched packed bytes and the upper median command
buffer duration. These are full-chain microbenchmarks with deterministic
activations, independent of end-to-end model throughput.
