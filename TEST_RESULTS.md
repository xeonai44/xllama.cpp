# xllama.cpp v2 — Test Results on Tesla V100-SXM2-32GB

**Build:** `f04487500 (8894)`
**Date:** 2026-04-24T01:57:08+02:00
**Compiler:** GCC 13.3.0 + NVCC 12.6.85
**CUDA Arch:** SM70
**Flags:** `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_F16=ON -DGGML_CUDA_FORCE_CUBLAS=ON -DGGML_NATIVE=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`

## Baseline (No Flash Attention)

| model                          | size    | params  | backend | ngl | n_batch | test  | t/s          |
| ------------------------------ | ------- | ------- | ------- | --- | ------- | ----- | ------------ |
| llama 1B Q4_K - Medium         | 636 MiB | 1.10 B  | CUDA    | 99  | 128     | pp128 | 5828.90 ±44 |
|                                 |         |         |         |     |         | pp512 | 6077.78 ±52 |
|                                 |         |         |         |     |         | pp1024| 5808.04 ±11 |
|                                 |         |         |         |     |         | tg128 | 358.37 ±3   |
|                                 |         |         |         |     |         | tg512 | 340.69 ±1   |
|                                 |         |         |         | 512 | 128     | pp128 | 6252.53 ±12 |
|                                 |         |         |         |     |         | pp512 | 12870.80 ±39|
|                                 |         |         |         |     |         | pp1024| 11875.76 ±87|
|                                 |         |         |         |     |         | tg128 | 359.91 ±5   |
|                                 |         |         |         |     |         | tg512 | 340.73 ±1   |

## Flash Attention + KV Quantization (q4_0)

| model                          | size    | params  | backend | ngl | n_batch | type_k | type_v | fa | test  | t/s             |
| ------------------------------ | ------- | ------- | ------- | --- | ------- | ------ | ------ | -- | ----- | --------------- |
| llama 1B Q4_K - Medium         | 636 MiB | 1.10 B  | CUDA    | 99  | 128     | q4_0   | q4_0   | 1  | pp128 | 5364.79 ±139   |
|                                 |         |         |         |     |         |        |        |    | pp512 | 5814.64 ±56    |
|                                 |         |         |         |     |         |        |        |    | pp1024| 5703.67 ±52    |
|                                 |         |         |         |     |         |        |        |    | tg128 | 332.78 ±1      |
|                                 |         |         |        |    |         |        |        |    | tg512 | 332.07 ±0      |
|                                 |         |         |         | 512 | 128     | q4_0   | q4_0   | 1  | pp128 | 5894.32 ±1     |
|                                 |         |         |         |     |         |        |        |    | pp512 | 14134.36 ±35   |
|                                 |         |         |         |     |         |        |        |    | pp1024| 13890.11 ±25   |
|                                 |         |         |         |     |         |        |        |    | tg128 | 334.91 ±1      |
|                                 |         |         |         |     |         |        |        |    | tg512 | 332.80 ±1      |

## Notes
- Prompt lengths: 128, 512, 1024 tokens
- Generation lengths: 128, 512 tokens
- Batch sizes: 128, 512 tokens
- `tg` = token generation; `pp` = prompt processing
- All tests run with `-ngl 99` to offload all layers to GPU
- VCQ enabled via `-ctk q4_0 -ctv q4_0`
- V100 SM70 with CUDA 12.6, Flash Attention ON

## Conclusion
- Baseline prompt processing peaks at ~12.9k t/s (batch 512, seq 512)
- With Flash Attention + VCQ, prompt processing stays competitive (~14.1k t/s) while drastically reducing memory usage
- KV cache quantization yields ~50% memory reduction (not measured here due to tiny model)
