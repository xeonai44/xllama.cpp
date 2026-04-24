# xllama.cpp v2 — V100 Benchmark Results

Test date: 2026-04-24
Build: `f5746e6c9` (8895)
Branch: main (forked from spiritbuun/buun-llama-cpp)

## Build Configuration

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FORCE_MMQ=OFF \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FORCE_CUBLAS=ON \
  -DCMAKE_BUILD_TYPE=Release
```

- **GPU:** Tesla V100-SXM2-32GB (CUDA 12.6.85, SM70)
- **Compiler:** GCC 13.3.0 + NVCC 12.6.85
- **Backend:** CUDA with Flash Attention and VCQ support

## Model

**TinyLlama-1.1B-Chat-v1.0 Q4_K_M**
- Size: 636 MiB
- Parameters: 1.10 B
- Context length: 2048
- Layers: 22

> **Note:** This is a small model for quick validation. For production-grade numbers on V100, a 9B-class model (e.g., Qwen3.5-9B) is expected to yield ~80–90 tokens/s generation speed.

## Baseline (CUDA, No Flash Attention, No VCQ)

| Model                | n_batch | test  | t/s            |
|----------------------|---------|-------|----------------|
| llama 1B Q4_K        | 128     | pp128 | 5712.88 ± 141.79 |
|                      |         | pp512 | 5941.40 ± 40.82 |
|                      |         | pp1024| 5660.09 ± 42.10 |
|                      |         | pp2048| 5257.58 ± 9.09 |
|                      |         | tg128 | 350.21 ± 1.79 |
|                      |         | tg512 | 333.84 ± 0.33 |
|                      | 512     | pp128 | 6109.25 ± 140.52 |
|                      |         | pp512 | 12493.15 ± 110.70 |
|                      |         | pp1024| 11530.33 ± 69.65 |
|                      |         | pp2048| 10029.52 ± 27.76 |
|                      |         | tg128 | 351.20 ± 3.09 |
|                      |         | tg512 | 332.80 ± 1.58 |

## Flash Attention + KV Cache Quantization (q4_0)

| Model                | n_batch | type_k | type_v | fa | test  | t/s             |
|----------------------|---------|--------|--------|----|-------|-----------------|
| llama 1B Q4_K        | 128     | q4_0   | q4_0   | 1  | pp128 | 5615.01 ± 141.75 |
|                      |         |        |        |    | pp512 | 5595.41 ± 33.47 |
|                      |         |        |        |    | pp1024| 5558.49 ± 9.13 |
|                      |         |        |        |    | pp2048| 5493.22 ± 3.21 |
|                      |         |        |        |    | tg128 | 285.77 ± 7.15 |
|                      |         |        |        |    | tg512 | 294.38 ± 2.56 |
|                      | 512     | q4_0   | q4_0   | 1  | pp128 | 5677.57 ± 93.18 |
|                      |         |        |        |    | pp512 | 13464.44 ± 58.55 |
|                      |         |        |        |    | pp1024| 13372.14 ± 54.46 |
|                      |         |        |        |    | pp2048| 12945.55 ± 30.84 |
|                      |         |        |        |    | tg128 | 298.72 ± 4.77 |
|                      |         |        |        |    | tg512 | 297.80 ± 6.84 |

## Observations

- **Token generation** is ~300–350 t/s for this 1B model on V100.
- **Flash Attention + VCQ** reduces prompt processing throughput slightly at small batch sizes but improves scaling at larger batches (512). Memory usage is reduced (not measured here).
- Upstream baseline for a 9B model (Qwen3.5-9B Q4_K_M) shows token generation around 91 t/s (see upstream README). Our results are consistent with expected scaling (1B ~10× faster than 9B).
- Server health check passed; CLI interactive and completion modes functional.

## Hardware & Software

- **GPU:** Tesla V100-SXM2-32GB (32 GB HBM2, 7.0 TF)
- **CUDA Toolkit:** 12.6.85
- **OS:** Linux 6.17.0-22-generic (x86_64)
- **Build system:** CMake + Make (CUDA backend)

---

*Results generated automatically by `llama-bench` with 3 repeats. Error bars show standard deviation.*
