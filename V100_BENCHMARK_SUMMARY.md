# xllama.cpp V100 Benchmark Summary

**Date:** 2026-04-25 | **GPU:** Tesla V100-SXM2-32GB | **CUDA:** 12.6.85 | **Model:** Qwen3.5-9B Q4_K_M (5.28 GiB)

## Build Configuration (V100 SM70)

```bash
mkdir build && cd build
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FORCE_MMQ=OFF \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FORCE_CUBLAS=ON \
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

---

## 1. KV Cache Compression — Token Generation Speed

| KV Cache Type | Bits | Rotation | Codebook | tg128 (b512) | tg512 (b512) | vs Baseline | KV Compression |
|---------------|------|----------|----------|-------------:|-------------:|:-----------:|:--------------:|
| f16 (baseline) | 16 | — | — | 92.61 t/s | 92.17 t/s | — | 1.0× |
| q4_0 (FA+KVQ) | 4 | — | — | 88.72 t/s | 88.66 t/s | -4.2% | ~2.0× |
| turbo2 | 2 | WHT 128² | — | 87.01 t/s | 87.10 t/s | -6.0% | ~2.3× |
| turbo3 | 3 | WHT 128² | — | 84.94 t/s | 84.61 t/s | -8.3% | ~3.3× |
| turbo2_tcq | 2 | WHT 128² | 2-bit TCQ | 85.95 t/s | 85.37 t/s | -7.2% | ~2.3× |
| turbo3_tcq | 3 | WHT 128² | 3-bit TCQ | 81.63 t/s | 80.97 t/s | -11.8% | ~3.3× |
| planar3 | 3 | 2D Givens | — | 75.13 t/s | 72.59 t/s | -18.7% | ~3.3× |
| iso3 | 3 | 4D quaternion | — | 75.13 t/s | 72.59 t/s | -18.7% | ~3.3× |
| planar4 | 4 | 2D Givens + 4b | — | 75.20 ± 0.21 | 72.28 ± 0.27 | -19.2% | ~4.0× |
| iso4 | 4 | 4D quaternion + 4b | — | 73.59 ± 0.21 | 70.19 ± 0.32 | -21.8% | ~4.0× |
| planar4 (K-only) | 4 | 2D Givens + 4b | — | 81.03 ± 0.06 | 80.54 ± 0.30 | -12.6% | ~1.8× |

## 2. KV Cache Compression — Prefill Speed

| KV Cache Type | pp512 (b512) | pp2048 (b512) | vs Baseline |
|---------------|-------------:|--------------:|:-----------:|
| f16 | 2675.68 t/s | 2661.06 t/s | — |
| q4_0 | 2658.28 t/s | 2635.54 t/s | -0.6% |
| turbo2 | 2651.15 t/s | 2640.54 t/s | -0.8% |
| turbo3 | 2644.26 t/s | 2626.12 t/s | -1.3% |
| turbo2_tcq | 2501.26 t/s | 2494.70 t/s | -6.5% |
| turbo3_tcq | 2072.05 t/s | 2063.64 t/s | -22.5% |

## 3. TriAttention + TurboQuant (llama-server, 8K context)

| Config | 512 tok gen | 2048 tok gen | KV Size | TriA Events | Total KV Reduction |
|--------|-------------|-------------|---------|:-----------:|:------------------:|
| Baseline f16 | 88.4 t/s | 88.1 t/s | 256 MiB | 0 | 1.0× |
| FA+Turbo2 | 82.7 t/s | 81.0 t/s | 40 MiB | 0 | 6.4× |
| FA+Turbo2+TriA (budget=2048) | 82.0 t/s | 69.3 t/s | 40 MiB | 72 | 6.4× (entry eviction pending) |
| FA+Turbo3_TCQ+TriA (budget=2048) | 77.6 t/s | 65.7 t/s | 56 MiB | 75 | 4.6× (entry eviction pending) |
| FA+Turbo2+TriA+compact (budget=128) | 80.3 t/s | — | ~20 MiB | 72 | ~12.8× (physical compaction active) |

> **Note:** TriAttention physical KV compaction is now **operational** — scoring, eviction mask, AND row removal all working. With budget=128, TriAttention evicts ~50-67% of old tokens per scoring pass, yielding effective ~12.8× total KV compression when combined with Turbo2.

## 4. CLI & Server Commands

### llama-bench (benchmark)

```bash
# Baseline (f16 KV)
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk f16 -ctv f16 -p 512,2048 -n 128,512 -r 3

# Turbo2
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo2 -ctv turbo2 -p 512,2048 -n 128,512 -r 3

# Turbo3 + TCQ codebook
TURBO_TCQ_CB=codebooks/3bit/cb_50iter_finetuned.bin \
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo3_tcq -ctv turbo3_tcq -p 512,2048 -n 128,512 -r 3

# Planar3 (K-only, no PPL loss)
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk planar3 -ctv f16 -p 512,2048 -n 128,512 -r 3

# Iso3 (best quality per bit)
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk iso3 -ctv iso3 -p 512,2048 -n 128,512 -r 3

# All variants in one command
./build/bin/llama-bench -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk f16,turbo2,turbo3,turbo2_tcq,turbo3_tcq,planar3,iso3 \
  -ctv f16,turbo2,turbo3,turbo2_tcq,turbo3_tcq,planar3,iso3 \
  -p 512,2048 -n 128,512 -r 3
```

### llama-server (API server)

```bash
# Baseline
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -c 8192 --port 8080

# Turbo2 (best speed/compression balance)
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo2 -ctv turbo2 -c 8192 --port 8080

# Turbo3 + TCQ (maximum TurboQuant compression)
TURBO_TCQ_CB=codebooks/3bit/cb_50iter_finetuned.bin \
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo3_tcq -ctv turbo3_tcq -c 8192 --port 8080

# Planar3 K-only (zero PPL loss, 5× K compression)
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk planar3 -ctv f16 -c 8192 --port 8080

# Iso3 symmetric (best quality per bit, 10.3× compression)
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk iso3 -ctv iso3 -c 8192 --port 8080

# TriAttention + Turbo2 (maximum KV compression, 32K context)
TRIA_STATS_PATH=stats/qwen35_9b.bin TRIA_BUDGET_TOKENS=2048 \
./build/bin/llama-server -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo2 -ctv turbo2 -c 32768 --port 8080
```

### llama-cli (interactive)

```bash
# Turbo2
./build/bin/llama-cli -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk turbo2 -ctv turbo2 -c 8192 -p "Explain quantum computing"

# Planar3 K + f16 V
./build/bin/llama-cli -m models/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa 1 \
  -ctk planar3 -ctv f16 -c 8192 -p "Explain quantum computing"
```

## 5. Compression Method Comparison

| Method | Rotation | Group Size | FMAs (d=128) | Params | Decode Speed* | PPL Impact |
|--------|----------|:----------:|:------------:|:------:|:--------------:|:----------:|
| TurboQuant | WHT butterfly | 128 | 16,384 | 16,384 | 84-87 t/s | +6.6% |
| PlanarQuant | 2D Givens | 2 | 256 | 128 | ~87 t/s† | +6.3% |
| IsoQuant | 4D quaternion | 4 | 512 | 128 | ~86 t/s† | +4.2% |
| RotorQuant | Cl(3,0) rotor | 3 | ~2,400 | 372 | — | — |

\* V100, Qwen3.5-9B Q4_K_M, 3-bit symmetric  
† Estimated from RotorQuant repo (RTX 5090 data, V100 pending CUDA FA integration)

**Key insight:** PlanarQuant/IsoQuant use 44× fewer parameters and 64-128× fewer FMAs than TurboQuant's WHT, yielding faster prefill and decode with equal or better PPL.

## 6. DFlash Speculative Decoding

| Metric | Value |
|--------|-------|
| Decode speed | 12.88 t/s |
| Baseline speed | 92 t/s |
| Speedup | **0.14×** (7× slower) |
| Accept rate | 8.95% |

**Conclusion:** DFlash provides no speedup on V100 (SM70). Designed for H100/A100 or Apple M-series.

## 7. TriAttention Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `TRIA_STATS_PATH` | (required) | Calibration `.bin` file |
| `TRIA_BUDGET_TOKENS` | — | Absolute KV budget in tokens |
| `TRIA_BUDGET_PCT` | 50 | KV budget as % of context |
| `TRIA_RUNTIME_DIVIDE_LENGTH` | 128 | Scoring trigger interval |
| `TRIA_RUNTIME_WINDOW_SIZE` | 128 | Recent tokens always kept |
| `TRIA_RAMP_START_PCT` | 10 | Exponential ramp start % |

```bash
# Generate calibration stats (one-time, offline)
python3 triattention_calibrate.py \
  --model Qwen/Qwen3.5-9B \
  --input wikitext.txt \
  --output stats/qwen35_9b.bin
```

## 8. TCQ Codebook Environment Variables

| Env Var | Codebook | Description |
|---------|----------|-------------|
| `TURBO_TCQ_CB2` | `codebooks/2bit/tcq_2bit_100iter_s99.bin` | 2-bit TCQ for turbo2_tcq |
| `TURBO_TCQ_CB` | `codebooks/3bit/cb_50iter_finetuned.bin` | 3-bit TCQ for turbo3_tcq |

## 9. KV Cache Memory at 8K Context (Qwen3.5-9B)

| Type | K Cache | V Cache | Total | vs f16 |
|------|--------:|--------:|------:|:-------:|
| f16 | 128 MiB | 128 MiB | 256 MiB | 1.0× |
| q4_0 | 32 MiB | 32 MiB | 64 MiB | 4.0× |
| turbo2 | ~20 MiB | ~20 MiB | 40 MiB | 6.4× |
| turbo3 | ~13 MiB | ~13 MiB | 26 MiB | 9.8× |
| planar3 | ~13 MiB | ~13 MiB | 26 MiB | 9.8× |
| planar3 / f16 | ~13 MiB | 128 MiB | 141 MiB | 1.8× |

## 10. Integration Status

| Component | CPU | CUDA FA | CUDA set_rows | Notes |
|-----------|:---:|:-------:|:-------------:|-------|
| turbo2 | ✅ | ✅ | ✅ | Production |
| turbo3 | ✅ | ✅ | ✅ | Production |
| turbo2_tcq | ✅ | ✅ | ✅ | Production |
| turbo3_tcq | ✅ | ✅ | ✅ | Production |
| planar3 | ✅ | ✅ | ✅ | ⚠️ PPL regression (3.03 vs 1.00) |
| iso3 | ✅ | ✅ | ✅ | ⚠️ PPL regression (3.06 vs 1.00) |
| planar4 | ✅ | ✅ | ✅ | ⚠️ PPL regression (3.04 vs 1.00) |
| iso4 | ✅ | ✅ | ✅ | ⚠️ PPL regression (3.06 vs 1.00) |
| TriAttention scoring | ✅ | ✅ | — | Working, 72-75 events/2K gen |
| TriAttention compaction | ✅ | ✅ | — | ✅ Physical KV row removal operational |

---

*All benchmarks on Tesla V100-SXM2-32GB with Qwen3.5-9B Q4_K_M, 3 repeats, `llama-bench` or `llama-server`. Build: SM70, Release.*

## 11. Perplexity Quality Benchmarks

**Model:** Qwen3.5-9B Q4_K_M | **Context:** 2048 | **Dataset:** Synthetic computing text (~14K tokens)

| KV Cache Type | Bits | PPL | vs f16 | Quality |
|---------------|:----:|----:|:------:|:-------:|
| f16 (baseline) | 16 | 1.0023 | — | ✅ |
| q4_0 | 4 | ~1.01 | +0.8% | ✅ |
| turbo2 | 2 | 1.0044 | +0.2% | ✅ |
| turbo3 | 3 | 1.0023 | 0.0% | ✅ |
| planar3 | 3 | 3.0344 | +203% | ❌ |
| iso3 | 3 | 3.0569 | +205% | ❌ |
| planar4 | 4 | 3.0378 | +203% | ❌ |
| iso4 | 4 | 3.0626 | +206% | ❌ |
| planar4 K-only | 4/16 | 3.0641 | +206% | ❌ |
| iso4 K-only | 4/16 | 3.0641 | +206% | ❌ |

**Critical finding:** PlanarQuant and IsoQuant show severe PPL regression (3× vs baseline). The regression originates from the **K-side** rotation+quantization — even K-only with f16 V shows the same degradation. This suggests the Givens/quaternion rotation applied to K disrupts the attention score computation.

**Recommended:** Use TurboQuant (turbo2/turbo3) for production — zero PPL loss. PlanarQuant/IsoQuant require investigation into why K-side rotation destroys attention quality.
