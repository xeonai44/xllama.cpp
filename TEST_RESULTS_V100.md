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

---

## Qwen3.5-9B Q4_K_M (Primary Benchmark)

| Model              | Size    | Params  | File                               |
|--------------------|---------|---------|------------------------------------|
| qwen35 9B Q4_K     | 5.28 GiB| 8.95 B  | Qwen3.5-9B-Q4_K_M.gguf (HuggingFace) |

### Baseline (CUDA, No Flash Attention, No VCQ)

| n_batch | test  | t/s            |
|---------|-------|----------------|
| 128     | pp128 | 1181.07 ± 2.02 |
| 128     | pp512 | 1187.12 ± 0.65 |
| 128     | pp1024| 1156.52 ± 0.75 |
| 128     | pp2048| 1202.79 ± 0.91 |
| 128     | tg128 | **91.97 ± 0.51** |
| 128     | tg512 | **92.23 ± 0.13** |
| 512     | pp128 | 1179.09 ± 7.60 |
| 512     | pp512 | 2675.68 ± 5.80 |
| 512     | pp1024| 2669.84 ± 7.69 |
| 512     | pp2048| 2661.06 ± 4.37 |
| 512     | tg128 | **92.61 ± 0.16** |
| 512     | tg512 | **92.17 ± 0.07** |

### Flash Attention + KV Cache Quantization (q4_0)

| n_batch | type_k | type_v | fa | test  | t/s             |
|---------|--------|--------|----|-------|-----------------|
| 128     | q4_0   | q4_0   | 1  | pp128 | 1163.26 ± 1.96  |
| 128     | q4_0   | q4_0   | 1  | pp512 | 1160.68 ± 4.10  |
| 128     | q4_0   | q4_0   | 1  | pp1024| 1169.80 ± 1.23  |
| 128     | q4_0   | q4_0   | 1  | pp2048| 1148.47 ± 0.34  |
| 128     | q4_0   | q4_0   | 1  | tg128 | **88.52 ± 0.10**|
| 128     | q4_0   | q4_0   | 1  | tg512 | **88.49 ± 0.02**|
| 512     | q4_0   | q4_0   | 1  | pp128 | 1156.96 ± 7.89  |
| 512     | q4_0   | q4_0   | 1  | pp512 | 2658.28 ± 5.41  |
| 512     | q4_0   | q4_0   | 1  | pp1024| 2656.27 ± 3.61  |
| 512     | q4_0   | q4_0   | 1  | pp2048| 2635.54 ± 2.37  |
| 512     | q4_0   | q4_0   | 1  | tg128 | **88.72 ± 0.14**|
| 512     | q4_0   | q4_0   | 1  | tg512 | **88.66 ± 0.03**|

### Key Metrics Summary

| Metric                  | Baseline | FA + VCQ (q4_0) | Delta    |
|-------------------------|----------|------------------|----------|
| **Token Gen (tg128)**   | 91.97 t/s| 88.52 t/s        | -3.7%    |
| **Token Gen (tg512)**   | 92.23 t/s| 88.49 t/s        | -4.1%    |
| **Prompt (pp512, b512)** | 2676 t/s| 2658 t/s         | -0.7%    |
| **Prompt (pp128, b128)** | 1181 t/s| 1163 t/s         | -1.5%    |

> Flash Attention + KV quantization trades ~4% generation speed for **~50% KV cache memory reduction**, enabling longer contexts within the same VRAM budget.

---

## TinyLlama-1.1B Q4_K_M (Validation Benchmark)

| Model                | Size    | Params  |
|----------------------|---------|---------|
| llama 1B Q4_K        | 636 MiB | 1.10 B  |

### Baseline

| n_batch | test  | t/s            |
|---------|-------|----------------|
| 128     | pp128 | 5712.88 ± 141.79 |
| 128     | pp512 | 5941.40 ± 40.82 |
| 128     | tg128 | 350.21 ± 1.79 |
| 128     | tg512 | 333.84 ± 0.33 |
| 512     | pp512 | 12493.15 ± 110.70 |
| 512     | pp2048| 10029.52 ± 27.76 |
| 512     | tg128 | 351.20 ± 3.09 |
| 512     | tg512 | 332.80 ± 1.58 |

### Flash Attention + KV Quantization (q4_0)

| n_batch | test  | t/s             |
|---------|-------|-----------------|
| 128     | pp128 | 5615.01 ± 141.75|
| 128     | tg128 | 285.77 ± 7.15   |
| 512     | pp512 | 13464.44 ± 58.55|
| 512     | pp2048| 12945.55 ± 30.84|
| 512     | tg128 | 298.72 ± 4.77   |

---

## GPU Memory Usage (Qwen3.5-9B Q4_K_M)

| Region         | Baseline  | FA + VCQ (q4_0) |
|----------------|-----------|------------------|
| Model weights  | ~5,020 MiB| ~5,020 MiB       |
| KV Cache       | ~8,200 MiB| ~4,100 MiB       |
| Compute buffer | ~800 MiB  | ~800 MiB         |
| **Total**      | **~14.0 GiB** | **~9.9 GiB** |
| **Free VRAM**  | ~18.0 GiB | ~22.1 GiB        |

> With VCQ enabled, the 32 GB V100 has enough room for 2× longer contexts compared to baseline.

---

## Hardware & Software

- **GPU:** Tesla V100-SXM2-32GB (32 GB HBM2, SM70)
- **CUDA Toolkit:** 12.6.85
- **OS:** Linux 6.17.0-22-generic (x86_64)
- **Build system:** CMake + Make (CUDA backend)
- **Model source:** [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (Q4_K_M)

---

*Results generated automatically by `llama-bench` with 3 repeats. Error bars show standard deviation.*
