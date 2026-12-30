# Experimental DeepSeek-V4.1 on Apple Silicon (Metal)

DeepSeek-V4.1 (`model_type: "deepseek_v41"`) is served on Apple Silicon Macs by the dedicated `tensorfold-dsv41`
binary rather than the standard `tensorfold` binary. The native Metal path remains experimental and requires
`TF_EXPERIMENTAL=deepseek` while whole-model serving qualification is in progress.

## Build `tensorfold-dsv41`

Build the native Metal server on your Apple Silicon Mac:

```sh
zig build dsv41-metal-serve
```

This installs `zig-out/bin/tensorfold-dsv41`. If you place `tensorfold-dsv41` beside `tensorfold` (or on `PATH`),
running `tensorfold serve` on a `deepseek_v41` checkpoint automatically hands off to `tensorfold-dsv41` with all
CLI arguments preserved.

## Supported checkpoint packs

- **TFQ packs** (such as `DeepSeek-V4.1-Flash-1214-TFQ`): checkpoints with `moe_L{ll}.tffp6` routed expert sidecars
  beside FP8 dense/shared weights and MXFP4 DSpark weights. `tensorfold-dsv41` detects `moe_L00.tffp6`
  automatically and dispatches the native Metal TFQ routed MoE kernels.
- **Release FP8/MXFP4 packs**: served with DSpark speculative drafting enabled by default.
- **EXL3 packs**: DSpark drafts run when the pack keeps the whole drafter (`mtp.*`) either as trellis groups or unconverted in
  the release's FP8/MXFP4; a drafter stored both ways is refused at boot (`MixedDsparkStorage`), so pass `--no-drafts` for it.

## Serving a TFQ pack on a 96 GB Mac (for example M3 Ultra)

By default, `tensorfold-dsv41` sizes for 4 parallel slots, a 262,144-token context ceiling, and a 4 GiB prompt
cache. On a 96 GB Apple Silicon Mac, keep KV and prompt-cache overhead compact with `--parallel 1`,
`--context 32768`, and `--prompt-cache-gib 1`:

```sh
TF_EXPERIMENTAL=deepseek zig-out/bin/tensorfold-dsv41 serve /path/to/DeepSeek-V4.1-Flash-1214-TFQ \
  --parallel 1 \
  --context 32768 \
  --prompt-cache-gib 1
```

Once `tensorfold-dsv41` is beside `tensorfold` or in `PATH`, the same command works through `tensorfold serve`:

```sh
TF_EXPERIMENTAL=deepseek tensorfold serve /path/to/DeepSeek-V4.1-Flash-1214-TFQ \
  --parallel 1 \
  --context 32768 \
  --prompt-cache-gib 1
```

## Engram tables and `engram-token-map.bin`

When the checkpoint defines Engram layers (`engram_layer_ids`), startup loads both `engram-token-map.bin` and the
packed Engram row shards with their `engram-manifest.json` verification file:

- **Token map with assets set**: `TF_DSV41_ASSETS` is authoritative. Startup reads
  `$TF_DSV41_ASSETS/engram-token-map.bin`; any read failure refuses startup with no fallback.
- **Token map when `TF_DSV41_ASSETS` is unset**: Startup reads `<MODEL_DIR>/engram-token-map.bin` first.
  Only `FileNotFound` falls back to `<ENGRAM_DIR>/engram-token-map.bin`. Other read errors refuse startup.
- **Engram row directory lookup order**: `TF_DSV41_ENGRAM_DIR` (when set), otherwise `engram_table_dir` from
  `config.json` (resolved relative to `<MODEL_DIR>` when relative).

If `engram-token-map.bin` is not bundled beside the checkpoint, generate it on the CPU:

```sh
zig build dsv41-assets
zig-out/bin/tf-dsv41-token-map \
  --tokenizer /path/to/MODEL/tokenizer.json \
  --config /path/to/MODEL/config.json \
  --output /path/to/MODEL/engram-token-map.bin
```

If starting from raw release Engram shards without `engram-manifest.json`, build the packer with
`zig build dsv41-engram-pack` and pack the tables into a directory passed via `TF_DSV41_ENGRAM_DIR`.

## Unified memory, residency, and verified settings

- **Zero-copy mapping and residency ceiling**: Weight shards (including `moe_L{ll}.tffp6`) are mapped zero-copy into
  Metal. When `weights + 2 GiB` fits within `min(maxWorkingSet - 10 GiB, 92% RAM)`, weights are wired into a Metal
  residency set. Larger packs that exceed the safe residency ceiling automatically stay unwired so macOS pages from
  SSD rather than aborting at residency wire-up.
- **Metal 4 vs. Metal 3**: `tensorfold-dsv41` selects a Metal 4 command queue automatically on Macs that support it
  (macOS 26+) and falls back to Metal 3 otherwise. Set `TF_METAL4=0` to force Metal 3.
- **Multi-slot shared KV pool**: When serving with `--parallel > 1`, set `TF_DSV41_POOL_TOKENS=<N>` to share one
  KV position pool across slots instead of reserving `--context` per slot.
- **Engram verification and cache**: Startup checks `engram-manifest.json` and sampled rows by default; set
  `TF_DSV41_ENGRAM_VERIFY=full` to verify every byte at boot. Tune per-layer cached Engram records with
  `TF_DSV41_ENGRAM_CACHE` (default `4194304`).
- **Diagnostics**: Set `TF_DSV41_ROUND_PROF=1` to log per-round host and GPU decode timings.

For Linux CUDA setup and AOT asset generation, see [deepseek-v41-cuda.md](deepseek-v41-cuda.md).

## Checking DSpine2 sampled depth (#173)

The December 2026 #144 receipts used DSpine2-b8, one slot, seed 42, temperature and top-p 1,
and 20 replies of 512 tokens each. The messages match. Splash counted one more prompt token
on ten requests. Wave 4.2 measured `10a06d85d` with the same draft code as `7d28888ba`.

| Sealed run (B1 / B2) | Rounds or decode batches | Accepted / drafted (B1) | Accepted / drafted (B2) | Drafts per step | Output per step |
| --- | --- | --- | --- | --- | --- |
| TensorFold 4.2 phase2 | 3414 / 3410 | 6806 / 10805 | 6810 / 10814 | 3.165 / 3.171 | 2.999 / 3.003 |
| Splash 11 phase1 `aec28e72` | 3022 / 3051 | 7211 / 18413 | 7186 / 18513 | 6.093 / 6.068 | 3.388 / 3.356 |
| Splash 12.1 phase1b `d0f1e494` | 3137 / 3032 | 7097 / 18858 | 7201 / 18360 | 6.011 / 6.055 | 3.264 / 3.377 |

Sum TensorFold's `tokens=512` log entries and compare with Splash's trace totals and
`scheduler.decode_batches` in the end status. Output per step divides 10240 by that count,
including initial output. Batches can include plain decode. Splash's reported MAL averages
rounded per-request `1 + accepted / drafted_cycles` (3.500 / 3.510 and 3.445 / 3.570).
TensorFold reports aggregate output per round. The headline gap mixes both effects.
The full TensorFold B1 profile, including probes, counts 198/741/1439/1249/4 windows
at 1/2/3–4/5–8/9–16 rows including the anchor. Neither log retains exact per-depth outcomes.

B1 priced a pass at 5.887 ms and 1/2/3/4 verify rows at 19.850/23.416/27.181/29.833 ms.
With `TF_DSV41_DEPTH_JOINT=2`, one slot still uses `Depth.chooseFor`. Its recent rate includes
4 ms host plus 0.095 ms per 1024 context tokens. ForeSpark and code expansion apply elsewhere.
The hybrid EXL3 pack permits eight rows, so automatic Hybrid Spark stays off.
Lookup copies remain enabled. Depth 7 is a ceiling. Splash's VerifyBudget prices survival from recent outcomes and step costs.
Both TensorFold confidence and draft temperature scales were 1. The tail reports the winning
share **after** keyed noise. At share 1/32 even a perfect match history used to price at most
3/32, too little to buy the second row at the B1 one-token rate. Trimming also hid later matches.

With split sampled calibration enabled, one-slot DSpine2 cost mode without Hybrid Spark learns
conditional matches by position and share band. The target temperature selects the calibration
table even when a draft temperature override makes the proposal greedy. A fully accepted chain's target bonus tests
the next held proposal without billing another verify row. A miss ends the evidence.
The 40-round CPU case in `draft/lanes_test.zig` deliberately alternates third-draft matches.
It moves from 80/80 to 99/119 accepted/verified, or 3.000 to 3.475 tokens per round excluding prefill.

Both engines use the pending anchor, key the first prediction at the next position, and condition
the tail on prior drafts. Compare the 21/37/38/39 layer inputs and normalized final state,
auxiliary RMS, layer 20 KV, 32/36 sparse indices, 37–39 sliding history and compressed RoPE.
TensorFold restores cached taps and checks speculative reuse against the committed prefix and bonus.
Splash commits the verified prefix and can trim at a stop before verification. All measured replies
hit the length limit. TensorFold's LBF11 target, FP4 draft shortlist and FP8 rescoring differ from
Splash's BF16 draft scoring. The receipts cannot isolate these numerical effects.

At each accepted prefix the verifier emits its own keyed target pick, either via a matching draft
or as the bonus on disagreement. These disjoint cases sum to the target probability for every token,
including with target filtering. Verify the live effect with paired output hashes, step time and OPSI.
For diagnostics set `TF_DSV41_ACCEPT_LOG=depth.jsonl` with a fresh writable path per run.
At one slot, pair each `choose` only with the immediately following `commit` for that round and slot.
Standalone plain and lookup commits can reuse the last round number. The logger runs before stop
and budget cuts. Compare `most` with `k`, raw `conf` with `q`,
and verified matches (`keep - 1`) with `next_match`, when present. That boolean records whether
the first omitted draft matched the bonus. It gives evidence for one more position only.
