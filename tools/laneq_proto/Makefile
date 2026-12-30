# Build & CPU-only verification Makefile for ADR-0004 LaneQ-2.6 & LaneQ-3.0 Prototype.
# Strictly CPU-only targets: compiles C11 codecs, Metal 3.2 + 4.0 metallibs + atomic AIR proof,
# ObjC++ silicon micro-benchmark binary, and runs CPU tests (--cpu-selftest). Never runs GPU!

CC      := clang
CXX     := clang++
PYTHON  := /usr/bin/python3
BUILD   := build
CFLAGS  := -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror
CXXFLAGS:= -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Werror

CODEC_SRCS := laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c laneq_fidelity_eval.c
METAL_SRCS := laneq_abi.h metal/laneq_metal_common.h metal/laneq_apple9.h metal/laneq2p6_kernels.metal \
              metal/laneq3p0_kernels.metal metal/baseline_mxfp4_kernels.metal \
              metal/baseline_exl3_kernels.metal
BENCH_HDRS := laneq_abi.h laneq_codec.h bench/bench_cli.h bench/bench_loader.h bench/bench_gpu.h bench/bench_aq.h bench/json_strict.h

.PHONY: all clean test air

all: $(BUILD)/liblaneq_codec.dylib $(BUILD)/laneq_metal32.metallib $(BUILD)/laneq_metal40.metallib $(BUILD)/laneq_bench $(BUILD)/pack_dsv41_laneq3 test

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/liblaneq_codec.dylib: $(CODEC_SRCS) laneq_abi.h laneq_codec.h | $(BUILD)
	$(CC) $(CFLAGS) -dynamiclib -lpthread $(CODEC_SRCS) -o $@

# Single atomic checked action: publishes metallibs + receipt + stamp ONLY if ALL AIR invariants pass.
$(BUILD)/air_verified.stamp: $(METAL_SRCS) verify_air.py | $(BUILD)
	$(PYTHON) verify_air.py --save-metallib-dir $(BUILD) --out-json $(BUILD)/air_verification.json --stamp $@

$(BUILD)/laneq_metal32.metallib $(BUILD)/laneq_metal40.metallib: $(BUILD)/air_verified.stamp
	@test -f $@

$(BUILD)/laneq_bench: bench/laneq_bench.mm bench/bench_verify.mm bench/bench_cli.cpp bench/bench_loader.cpp $(BENCH_HDRS) $(CODEC_SRCS) | $(BUILD)
	$(CC) $(CFLAGS) -c laneq_common.c -o $(BUILD)/laneq_common.o
	$(CC) $(CFLAGS) -c laneq2p6.c -o $(BUILD)/laneq2p6.o
	$(CC) $(CFLAGS) -c laneq3p0.c -o $(BUILD)/laneq3p0.o
	$(CC) $(CFLAGS) -c laneq_oracles.c -o $(BUILD)/laneq_oracles.o
	$(CXX) $(CXXFLAGS) -c bench/bench_cli.cpp -o $(BUILD)/bench_cli.o
	$(CXX) $(CXXFLAGS) -c bench/bench_loader.cpp -o $(BUILD)/bench_loader.o
	$(CXX) $(CXXFLAGS) -ObjC++ -fobjc-arc -c bench/bench_verify.mm -o $(BUILD)/bench_verify.o
	$(CXX) $(CXXFLAGS) -ObjC++ -fobjc-arc -c bench/laneq_bench.mm -o $(BUILD)/laneq_bench.o
	$(CXX) $(CXXFLAGS) -ObjC++ -fobjc-arc \
		$(BUILD)/laneq_common.o $(BUILD)/laneq2p6.o $(BUILD)/laneq3p0.o $(BUILD)/laneq_oracles.o \
		$(BUILD)/bench_cli.o $(BUILD)/bench_loader.o $(BUILD)/bench_verify.o $(BUILD)/laneq_bench.o \
		-lpthread -framework Metal -framework Foundation -o $@

$(BUILD)/test_laneq2p6: laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c laneq_abi.h laneq_codec.h tests/test_laneq2p6.c | $(BUILD)
	$(CC) $(CFLAGS) -lpthread laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c tests/test_laneq2p6.c -o $@

$(BUILD)/test_laneq3p0: laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c laneq_abi.h laneq_codec.h tests/test_laneq3p0.c | $(BUILD)
	$(CC) $(CFLAGS) -lpthread laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c tests/test_laneq3p0.c -o $@

$(BUILD)/test_adversarial: laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c laneq_abi.h laneq_codec.h tests/test_adversarial.c | $(BUILD)
	$(CC) $(CFLAGS) -lpthread laneq_common.c laneq2p6.c laneq3p0.c laneq_oracles.c tests/test_adversarial.c -o $@

$(BUILD)/test_bench_host: $(BUILD)/laneq_bench tests/test_bench_host.cpp $(BENCH_HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -lpthread $(BUILD)/laneq_common.o $(BUILD)/laneq2p6.o $(BUILD)/laneq3p0.o $(BUILD)/laneq_oracles.o \
		$(BUILD)/bench_cli.o $(BUILD)/bench_loader.o tests/test_bench_host.cpp -o $@

PACK_SRCS := laneq_common.c laneq3p0.c laneq2p6.c pack_dsv41_lq26.c pack_dsv41_cli.c pack_dsv41_sha.c pack_dsv41_io.c pack_dsv41_manifest.c
PACK_HDRS := pack_dsv41_cli.h laneq_abi.h laneq_codec.h laneq_pack_abi.h pack_dsv41_io.h pack_dsv41_manifest.h

$(BUILD)/pack_dsv41_laneq3: $(PACK_SRCS) pack_dsv41_laneq3.c $(PACK_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -lpthread $(PACK_SRCS) pack_dsv41_laneq3.c -o $@

$(BUILD)/test_pack_dsv41_laneq3: $(PACK_SRCS) pack_dsv41_laneq3.c tests/test_pack_dsv41_laneq3.c tests/pack_lq26_cases.h $(PACK_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -DPACK_DSV41_NO_MAIN -lpthread $(PACK_SRCS) pack_dsv41_laneq3.c tests/test_pack_dsv41_laneq3.c -o $@

test: $(BUILD)/laneq_bench $(BUILD)/pack_dsv41_laneq3 $(BUILD)/test_laneq2p6 $(BUILD)/test_laneq3p0 $(BUILD)/test_adversarial $(BUILD)/test_bench_host $(BUILD)/test_pack_dsv41_laneq3 | $(BUILD)
	$(BUILD)/test_laneq2p6
	$(BUILD)/test_laneq3p0
	$(BUILD)/test_adversarial
	$(BUILD)/test_bench_host
	$(BUILD)/test_pack_dsv41_laneq3 $(BUILD)/pack_dsv41_laneq3
	$(PYTHON) -O tests/test_host_concurrency.py $(BUILD)/test_bench_host
	$(BUILD)/laneq_bench --cpu-selftest
	$(PYTHON) -O tests/test_safetensors_strict.py
	$(PYTHON) -O tests/test_air_verifier.py

air: $(BUILD)/air_verified.stamp

clean:
	rm -rf $(BUILD)
