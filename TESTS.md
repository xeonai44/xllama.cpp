# TurboQuant Plus Testing & Benchmark Plan

## Current Status (2026-04-18)

- **Phase 1:** CPU code compiled successfully into `libggml.so`.
- **Unit Tests:** Not yet implemented.
- **Benchmarks:** Not yet run.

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
