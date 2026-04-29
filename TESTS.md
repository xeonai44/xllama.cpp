# TurboQuant Plus Testing & Benchmark Plan

## Current Status (2026-04-29)

- **Phase 1:** CPU code compiled; datatype support added for planar/iso in CPU backend.
- **Unit Tests:** Implemented in `test-backend-ops.cpp`; both support and perf tests for asymmetric FlashAttention.
- **Benchmarks:** Initial GPU perf results gathered (see below).

## Actual Test Results (2026-04-29)

**Test**: `./test-backend-ops -b CUDA0 support`
- All asymmetric combinations (planar4/turbo2, planar3/turbo3, iso4/turbo2) now report `SUPPORTED` (previously skipped or crashed).

**Test**: `./test-backend-ops -b CUDA0 perf -p "type_K=planar4.*type_V=turbo2|type_K=planar3.*type_V=turbo3|type_K=iso4.*type_V=turbo2"`
Results (Tesla V100):
- planar4/turbo2 (mask=1): 65.59 µs/run, 8.37 GB/s
- planar3/turbo3 (mask=1): 49.72 µs/run, 11.04 GB/s
- iso4/turbo2 (mask=1): 100.27 µs/run, 5.47 GB/s

No crashes or NaNs observed.

*Note:* CPU backend supports these combos via new `vec_dot` implementations, but only GPU results were collected as requested.

## Testing Strategy

### Unit Tests (`tests/test-turbo-quant.c`)

- Round-trip quant/dequant: compress then decompress random tensors; measure max absolute error.
- Validate block sizes, padding, and memory layout with `static_assert`.
- Test all three formats (turbo2, turbo3, turbo4) with various tensor shapes (1D, 2D, 3D).
- Verify dequantized output matches reference CPU implementation.
- Optional: Compare against upstream reference numbers if available.

### Integration Tests

- Run `llama-cli` with `--cache-type-k turbo4 --cache-type-v turbo4` on a small model (e.g., TinyLlama).
- Compare generated token sequences against FP16 baseline to ensure functional parity.
- Test asymmetric configuration: `--cache-type-k q8_0 --cache-type-v turbo4`.
- Asymmetric KV type support: `--cache-type-k planar4 --cache-type-v turbo2` (and `planar3/turbo3`, `iso4/turbo2`).
- Verify Sparse V dequant flag (when implemented) does not alter output.

### Benchmarks (`docs/xllama/benchmarks-turboquant.md`)

- **Memory:** Measure GPU/CPU memory consumption of KV cache for q8_0 vs turbo2/3/4.
- **Speed:** Tokens/s with and without Sparse V dequant; vary context length (1K, 4K, 16K).
- **Quality:** Perplexity on C4 validation set for each format; compare to q8_0 baseline.
- **Combined:** Evaluate DFlash + TurboQuant memory/speed trade-offs (once DFlash ready).

## Expected Results

- **Memory:** 4× reduction for turbo4 vs q8_0.
- **Speed:** +20% decode throughput on long prompts (>4096 tokens) with Sparse V.
- **Quality:** PPL increase <0.3% for turbo4; asymmetric q8_0-K + turbo4-V <0.1%.

## Build Instructions

```bash
cd /home/xeonai/.openclaw/workspace/projects/xllama.cpp
cmake -S . -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## Artifacts

- Build status: ✅ CPU path successful (Phase 1)
- Next: Implement `tests/test-turbo-quant.c` and integrate with CMake.
