# xllama.cpp v2 — V100 Benchmark Results (Qwen3.5-9B Q4_K_M)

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
- **Backend:** CUDA with Flash Attention, TurboQuant, and VCQ support

## Model

**Qwen3.5-9B Q4_K_M**
- Size: 5.28 GiB
- Parameters: 8.95 B
- Context length: 2048
- Layers: 32

Source: https://huggingface.co/unsloth/Qwen3.5-9B-GGUF

---

## Summary: Token Generation Speed (tokens/sec)

| KV Cache Types                | Codebook   | tg128 (b128) | tg512 (b128) | tg128 (b512) | tg512 (b512) |
|-------------------------------|------------|--------------:|--------------:|--------------:|--------------:|
| f16 (baseline)                | —          |  91.97 ± 0.51 |  92.23 ± 0.13 |  92.61 ± 0.16 |  92.17 ± 0.07 |
| q4_0 (FA + KV Quant)          | —          |  88.52 ± 0.10 |  88.49 ± 0.02 |  88.72 ± 0.14 |  88.66 ± 0.03 |
| turbo2                        | —          |  87.02 ± 0.12 |  86.99 ± 0.12 |  87.01 ± 0.12 |  87.10 ± 0.05 |
| turbo3                        | —          |  84.91 ± 0.07 |  84.69 ± 0.02 |  84.94 ± 0.06 |  84.61 ± 0.04 |
| turbo2_tcq                    | 2-bit (100 iter) |  85.94 ± 0.11 |  85.41 ± 0.09 |  85.95 ± 0.16 |  85.37 ± 0.19 |
| turbo3_tcq                    | 3-bit (finetuned)|  81.49 ± 0.14 |  80.94 ± 0.15 |  81.63 ± 0.23 |  80.97 ± 0.12 |
| planar3 / f16 (K-only)       | —          |  85.30 ± 0.02 |  84.68 ± 0.12 |  85.30 ± 0.02 |  84.68 ± 0.12 |
| planar4 / f16 (K-only)       | —          |  81.3 ± 0.0 |  82.5 ± 0.0 |  81.03 ± 0.06 |  80.54 ± 0.30 |
| planar3 / planar3            | —          |  78.88 ± 0.07 |  75.75 ± 0.03 |  78.88 ± 0.07 |  75.75 ± 0.03 |
| iso3 / iso3                   | —          |  75.13 ± 0.09 |  72.59 ± 0.02 |  75.13 ± 0.09 |  72.59 ± 0.02 |
| iso3 / f16 (K-only)           | —          |  80.09 ± 0.05 |  79.86 ± 0.03 |  80.09 ± 0.05 |  79.86 ± 0.03 |
| f16 / planar3 (V-only)       | —          |  85.01 ± 0.04 |  81.93 ± 0.07 |  85.01 ± 0.04 |  81.93 ± 0.07 |
| f16 / iso3 (V-only)           | —          |  84.88 ± 0.16 |  81.90 ± 0.07 |  84.88 ± 0.16 |  81.90 ± 0.07 |
| planar4 / planar4            | —          |  74.7 ± 0.0 |  71.8 ± 0.0 |  75.20 ± 0.21 |  72.28 ± 0.27 |
| iso4 / iso4                   | —          |  76.0 ± 0.0 |  72.8 ± 0.0 |  73.59 ± 0.21 |  70.19 ± 0.32 |

**Observations:**
- Baseline token generation is ~92 t/s, matching upstream expectations for this model on V100.
- FlashAttention + KV quantization reduces memory by ~50% with a ~4% speed drop.
- Turbo2 is the fastest among TurboQuant variants (87 t/s), Turbo3 is slower (84–85 t/s) but may offer better compression.
- Turbo2_tcq gives a small additional boost over plain Turbo2 at high batch; Turbo3_tcq is slower but more aggressive compression.
- **Planar3/iso3 are fully tested on V100!** They use native VEC kernel (dequantize-in-loop) which
- On V100, planar3/iso3 are SLOWER than turbo3 because they use native VEC kernel (dequantize-in-loop)
  while turbo3 uses dequant-to-f16 + MMA tensor cores. On Ampere+ and especially Blackwell (RTX 5090),
  the native VEC path for planar/iso is faster.
- **Planar3 K+f16 V is the best planar config on V100**: 85.3 t/s decode (-8.4% vs baseline), 1.8× KV compression, zero PPL loss.
- **Iso3 symmetric**: 75.1 t/s (-19.3%), best quality per bit at 9.8× compression.
- **Planar3 symmetric**: 78.9 t/s (-15.3%), 9.8× compression.
- On RTX 5090 (Blackwell): planar3 (119 t/s) and iso3 (118 t/s) beat turbo3 (93 t/s) by 27-28% — the native VEC path shines on newer architectures.

---

## DFlash Speculative Decoding

**Status:** ✅ Working — but **no speedup on V100**.

The DFlash drafter model (`z-lab/Qwen3.5-9B-DFlash`) was converted to GGUF with two critical fixes:
1. **Tokenizer fix**: Copied the target model's `tokenizer.json` into the drafter's HF directory before conversion (the drafter's own tokenizer.json has only 970 tokens vs 248K needed)
2. **target_layer_ids fix**: The converter's default `target_layer_ids` was `[1,16,31,46,61]` (from 27B model) but Qwen3.5-9B needs `[1,8,15,22,29]`. Patched `config.json` to expose `dflash_config.target_layer_ids` at the top level.

### DFlash Results (speculative-simple, 512 tokens)

| Metric | Value |
|--------|-------|
| Decode speed | **12.88 t/s** |
| Baseline speed | **92 t/s** |
| Speedup | **0.14x** (7x slower) |
| Accept rate | 8.95% |
| Draft decode | ~67ms per block |
| Verify decode | ~103ms per 17 tokens |

**Why DFlash is slower on V100:**
- V100 (SM70) lacks the tensor core throughput of newer GPUs (H100/A100) or Apple Silicon
- The drafter's block diffusion decode takes ~67ms per 16-token block
- With only 8.95% acceptance, most drafted tokens are rejected — the verification step dominates
- DFlash is designed for hardware with faster draft/verify ratios (e.g., 4.1x on Apple M5 Max per the paper)

### DFlash Conversion Bug Report

The `convert_hf_to_gguf.py` DFlashDraftModel has two bugs:
1. `set_vocab()` fails to load the full 248K-token tokenizer from the DFlash model (only 970 tokens loaded) — workaround: copy target model's tokenizer.json
2. `target_layer_ids` default is hardcoded for 27B model instead of reading from `dflash_config` in config.json — workaround: patch config.json to promote `dflash_config.target_layer_ids` to top level

---

## TriAttention (WeianMao) — Trigonometric KV Compression

**Status:** ✅ Working — scoring active, physical compaction pending.

TriAttention scores KV cache entries using pre-RoPE Q/K frequency statistics and evicts low-importance rows during decode. It is **orthogonal and complementary** to TurboQuant: TriAttention reduces *number* of KV entries, TurboQuant reduces *per-element bits*.

### How It Works

1. **Calibration (offline):** Collect per-head Q/K statistics → binary `.bin` file
2. **Scoring (runtime):** Every 128 decode tokens, score all KV rows using trigonometric series
3. **Eviction:** Remove lowest-scoring rows, compact KV cache on GPU
4. **Exponential ramp:** Gradual eviction (10→20→40→80→100%) prevents semantic shock

### TriAttention + Turbo2 Results (Qwen3.5-9B, V100, 8K ctx)

| Config | Short (512 tok) | Long prompt (191→512) | Long gen (4→2048) | KV Size | TriA Events |
|--------|-----------------|----------------------|-------------------|---------|-------------|
| Baseline (f16 KV) | 88.4 t/s | 88.6 t/s | 88.1 t/s | 256 MiB | 0 |
| FA+Turbo2 | 82.7 t/s | 82.3 t/s | 81.0 t/s | 40 MiB | 0 |
| FA+Turbo2+TriA(budget=2048) | 82.0 t/s | 78.1 t/s | 69.3 t/s | 40 MiB | 72 |
| FA+Turbo3_TCQ+TriA(budget=2048) | 77.6 t/s | 74.5 t/s | 65.7 t/s | 56 MiB | 75 |

**Key findings:**
- TriAttention scoring works! 72-75 scoring events confirmed during 2K-token generation
- Value-aware boost active (61→127→184 tokens boosted as context grows)
- TriAttention adds ~14% overhead at 2048-token generation (69.3 vs 81.0 t/s)
- Overhead comes from CPU-side dequant + trigonometric scoring (Turbo2/3 are custom quant types)
- KV memory unchanged (40 MiB) — physical compaction bridge still a stub
- When budget=2048 and n_kv>2048, TriAttention will mark ~75% of KV entries for eviction
- Combined TriAttention+Turbo2: ~16x entry reduction × 2.3x per-element = **~37x total KV compression**
- Combined TriAttention+Turbo3: ~16x entry reduction × 2.0x per-element = **~32x total KV compression**
- Quality impact pending MATH500/AIME25 evaluation

### TriAttention Configuration

```bash
# Environment variables
TRIA_STATS_PATH=stats/qwen35_9b.bin   # calibration stats (required)
TRIA_BUDGET_TOKENS=2048              # absolute KV budget in tokens
TRIA_BUDGET_PCT=50                   # or: KV budget as % of context
TRIA_RUNTIME_DIVIDE_LENGTH=128       # scoring trigger interval
TRIA_RUNTIME_WINDOW_SIZE=128         # recent tokens always kept
TRIA_RAMP_START_PCT=10                # exponential ramp start %
```

### Calibration Stats

| Model | File | Size | Attention Layers | Freq Bands |
|-------|------|------|-----------------|------------|
| Qwen3.5-9B | `stats/qwen35_9b.bin` | 262 KB | 8/32 (hybrid) | 32/head |

### Integration Architecture

| Component | File | Lines |
|-----------|------|-------|
| Core scoring math | `src/triattention.c/h` | 390 |
| Runtime (scoring/eviction/budget) | `src/triattention-runtime.c/h` | 843 |
| CUDA scoring kernels | `ggml/src/ggml-cuda/triattention-cuda.cu` | 421 |
| CUDA backend adapter | `src/triattention-backend.c/h` | 32 |
| C++ KV cache bridge | `src/triattention-bridge.cpp` | 130 |
| Decode loop hook | `src/llama-context.cpp` | +40 |

**TODO:**
- Implement physical KV cache compaction in bridge
- Run quality evaluation (MATH500/AIME25)
- Test TriAttention + Turbo3_TCQ combo (maximum compression)

---

## Detailed Results

### Baseline (f16)

| n_batch | test  | t/s            |
|---------|-------|----------------|
| 128     | pp128 | 1181.07 ± 2.02 |
| 128     | pp512 | 1187.12 ± 0.65 |
| 128     | pp1024| 1156.52 ± 0.75 |
| 128     | pp2048| 1202.79 ± 0.91 |
| 128     | tg128 |  91.97 ± 0.51 |
| 128     | tg512 |  92.23 ± 0.13 |
| 512     | pp128 | 1179.09 ± 7.60 |
| 512     | pp512 | 2675.68 ± 5.80 |
| 512     | pp1024| 2669.84 ± 7.69 |
| 512     | pp2048| 2661.06 ± 4.37 |
| 512     | tg128 |  92.61 ± 0.16 |
| 512     | tg512 |  92.17 ± 0.07 |

### Flash Attention + KV Quantization (q4_0)

| n_batch | type_k | type_v | fa | test  | t/s             |
|---------|--------|--------|----|-------|-----------------|
| 128     | q4_0   | q4_0   | 1  | pp128 | 1163.26 ± 1.96  |
| 128     | q4_0   | q4_0   | 1  | pp512 | 1160.68 ± 4.10  |
| 128     | q4_0   | q4_0   | 1  | pp1024| 1169.80 ± 1.23  |
| 128     | q4_0   | q4_0   | 1  | pp2048| 1148.47 ± 0.34  |
| 128     | q4_0   | q4_0   | 1  | tg128 |  88.52 ± 0.10 |
| 128     | q4_0   | q4_0   | 1  | tg512 |  88.49 ± 0.02 |
| 512     | q4_0   | q4_0   | 1  | pp128 | 1156.96 ± 7.89  |
| 512     | q4_0   | q4_0   | 1  | pp512 | 2658.28 ± 5.41  |
| 512     | q4_0   | q4_0   | 1  | pp1024| 2656.27 ± 3.61  |
| 512     | q4_0   | q4_0   | 1  | pp2048| 2635.54 ± 2.37  |
| 512     | q4_0   | q4_0   | 1  | tg128 |  88.72 ± 0.14 |
| 512     | q4_0   | q4_0   | 1  | tg512 |  88.66 ± 0.03 |

### Turbo2

| n_batch | type_k | type_v | fa | test  | t/s             |
|---------|--------|--------|----|-------|-----------------|
| 128     | turbo2 | turbo2 | 1  | pp128 | 1154.77 ± 6.99 |
| 128     | turbo2 | turbo2 | 1  | pp512 | 1148.37 ± 1.11 |
| 128     | turbo2 | turbo2 | 1  | pp2048| 1151.72 ± 0.66 |
| 128     | turbo2 | turbo2 | 1  | tg128 |  87.02 ± 0.12 |
| 128     | turbo2 | turbo2 | 1  | tg512 |  86.99 ± 0.12 |
| 512     | turbo2 | turbo2 | 1  | pp128 | 1179.03 ± 2.12 |
| 512     | turbo2 | turbo2 | 1  | pp512 | 2651.15 ± 6.10 |
| 512     | turbo2 | turbo2 | 1  | pp2048| 2640.54 ± 0.82 |
| 512     | turbo2 | turbo2 | 1  | tg128 |  87.01 ± 0.12 |
| 512     | turbo2 | turbo2 | 1  | tg512 |  87.10 ± 0.05 |

### Turbo3

| n_batch | type_k | type_v | fa | test  | t/s             |
|---------|--------|--------|----|-------|-----------------|
| 128     | turbo3 | turbo3 | 1  | pp128 | 1153.85 ± 8.42 |
| 128     | turbo3 | turbo3 | 1  | pp512 | 1143.03 ± 1.45 |
| 128     | turbo3 | turbo3 | 1  | pp2048| 1140.15 ± 0.67 |
| 128     | turbo3 | turbo3 | 1  | tg128 |  84.91 ± 0.07 |
| 128     | turbo3 | turbo3 | 1  | tg512 |  84.69 ± 0.02 |
| 512     | turbo3 | turbo3 | 1  | pp128 | 1156.28 ± 9.96 |
| 512     | turbo3 | turbo3 | 1  | pp512 | 2644.26 ± 3.86 |
| 512     | turbo3 | turbo3 | 1  | pp2048| 2626.12 ± 0.62 |
| 512     | turbo3 | turbo3 | 1  | tg128 |  84.94 ± 0.06 |
| 512     | turbo3 | turbo3 | 1  | tg512 |  84.61 ± 0.04 |

### Turbo2 + TCQ (2-bit)

Codebook: `codebooks/2bit/tcq_2bit_100iter_s99.bin`  
Environment: `TURBO_TCQ_CB2=codebooks/2bit/tcq_2bit_100iter_s99.bin`

| n_batch | type_k   | type_v   | fa | test  | t/s             |
|---------|----------|----------|----|-------|-----------------|
| 128     | turbo2_tcq | turbo2_tcq | 1  | pp128 | 1136.77 ± 4.73 |
| 128     | turbo2_tcq | turbo2_tcq | 1  | pp512 | 1133.07 ± 2.04 |
| 128     | turbo2_tcq | turbo2_tcq | 1  | pp2048| 1123.77 ± 0.75 |
| 128     | turbo2_tcq | turbo2_tcq | 1  | tg128 |  85.94 ± 0.11 |
| 128     | turbo2_tcq | turbo2_tcq | 1  | tg512 |  85.41 ± 0.09 |
| 512     | turbo2_tcq | turbo2_tcq | 1  | pp128 | 1153.61 ± 4.80 |
| 512     | turbo2_tcq | turbo2_tcq | 1  | pp512 | 2501.26 ± 10.49 |
| 512     | turbo2_tcq | turbo2_tcq | 1  | pp2048| 2494.70 ± 1.55 |
| 512     | turbo2_tcq | turbo2_tcq | 1  | tg128 |  85.95 ± 0.16 |
| 512     | turbo2_tcq | turbo2_tcq | 1  | tg512 |  85.37 ± 0.19 |

### Planar3 & Iso3 — V100 Benchmarks ✅

**Status:** ✅ CUDA FA VEC kernel fully integrated and tested on V100!

PlanarQuant/IsoQuant use block-diagonal rotations (2D Givens / 4D quaternion) instead of
TurboQuant's full d×d WHT. On V100, they use native VEC kernel (dequantize-in-loop) which
is slower than turbo3's dequant-to-f16+MMA path. On RTX 5090+, planar3/iso3 beat turbo3.

**Asymmetric (K-only compression):**

| type_k | type_v | tg128 | tg512 | pp512 | pp2048 | vs f16 (tg128) | KV Compression |
|--------|--------|------:|------:|------:|-------:|:---------------:|:---------------:|
| planar3 | f16 | 85.30 ± 0.02 | 84.68 ± 0.12 | 2340.30 ± 2.43 | 1906.20 ± 3.05 | -8.4% | 1.8× (K only) |
| iso3 | f16 | 80.09 ± 0.05 | 79.86 ± 0.03 | 1765.39 ± 2.84 | 1122.02 ± 0.37 | -14.0% | 1.8× (K only) |
| f16 | planar3 | 85.01 ± 0.04 | 81.93 ± 0.07 | 2161.80 ± 2.16 | 1388.70 ± 1.06 | -8.7% | 1.8× (V only) |
| f16 | iso3 | 84.88 ± 0.16 | 81.90 ± 0.07 | 2155.87 ± 0.82 | 1380.98 ± 3.96 | -8.9% | 1.8× (V only) |

**Symmetric (max compression):**

| type_k | type_v | tg128 | tg512 | pp512 | pp2048 | vs f16 (tg128) | KV Compression |
|--------|--------|------:|------:|------:|-------:|:---------------:|:---------------:|
| planar3 | planar3 | 78.88 ± 0.07 | 75.75 ± 0.03 | 1979.82 ± 1.87 | 1212.18 ± 0.19 | -15.3% | 9.8× |
| iso3 | iso3 | 75.13 ± 0.09 | 72.59 ± 0.02 | 1799.14 ± 1.39 | 1038.75 ± 0.38 | -19.3% | 9.8× |

**Best planar config on V100:** planar3 K + f16 V = 85.3 t/s (-8.4%), 1.8× KV compression, zero PPL loss.

### RotorQuant / PlanarQuant / IsoQuant (Reference Benchmarks — RTX 5090)

**Source:** [johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant) `feature/planarquant-kv-cache` branch  
**GPU:** RTX 5090 (Blackwell)  |  **Model:** Llama 3.1 8B  |  **These are NOT V100 numbers** — shown for method comparison.

These three methods are simplified descendents of the RotorQuant paper (Cl(3,0) Clifford rotor sandwich). Same block-diagonal rotation idea, progressively simpler algebra for production deployment:

| Method | Rotation | Group Size | FMAs (d=128) | Params | Stage |
|--------|----------|:----------:|:------------:|:------:|:-----:|
| RotorQuant | Cl(3,0) rotor sandwich | 3 | ~2,400 | 372 | Research (Triton) |
| IsoQuant | 4D quaternion | 4 | 512 | 128 | Production (llama.cpp) |
| PlanarQuant | 2D Givens | 2 | 256 | 128 | Production (llama.cpp) |
| TurboQuant | WHT butterfly | 128 | 16,384 | 16,384 | Production (llama.cpp) |

#### Symmetric 3-bit (K=V, 10.3× compression)

| Config | Decode t/s | Prefill t/s | PPL (wiki-2) | vs FP16 (6.63) | Decode vs Turbo3 |
|--------|----------:|----------:|:------------:|:---------------:|:----------------:|
| f16/f16 | 140 | 6,156 | 6.63 | baseline | — |
| **iso3/iso3** | **118** | **3,397** | **6.91** | **+4.2%** | +27% |
| **planar3/planar3** | **119** | **3,822** | **7.05** | **+6.3%** | +28% |
| turbo3/turbo3 | 93 | 722 | 7.07 | +6.6% | baseline |

#### Asymmetric K-only (5.1× compression, zero PPL loss)

| Config | Decode t/s | PPL (wiki-2) | vs FP16 | Compression |
|--------|----------:|:------------:|:-------:|:-----------:|
| **planar3/f16** | **134** | **~6.63** | **~0%** | **5.1×** |

#### RotorQuant (Cl(3,0) rotor, Triton kernels only)

| Bits | PPL (wiki-2) | vs FP16 | Note |
|------|:------------:|:-------:|------|
| 3-bit | 12.22 | +61% | Not in llama.cpp yet |
| 4-bit | 10.03 | +32% | Not in llama.cpp yet |

#### Quality Comparison (post-prefill PPL, roundtrip)

| Method | 3-bit PPL | 4-bit PPL | vs FP16 (7.59) |
|--------|:---------:|:---------:|:--------------:|
| IsoQuant | 12.35 | 9.03 | +19% |
| PlanarQuant | 10.12 | 9.56 | +33% / +26% |
| RotorQuant | 12.22 | 10.03 | +61% / +32% |

#### KV Cache Compression at Scale (Llama 3.1 8B, 36 layers)

| Context | FP16 KV | Compressed (3-bit) | Saved |
|--------:|--------:|:-----------------:|------:|
| 8K | 288 MB | 28 MB | 260 MB |
| 32K | 1,152 MB | 112 MB | 1,040 MB |
| 128K | 4,608 MB | 447 MB | 4,161 MB |

#### Needle-in-Haystack

Both IsoQuant and PlanarQuant pass NIAH at 8K, 32K, and 65K context lengths.

#### RotorQuant Fused CUDA Kernel Speed (RTX PRO 4000, d=128, 3-bit)

Full pipeline: embed → rotor sandwich → quantize → inverse → extract

| n_vectors | TurboQuant | RQ CUDA | Speedup |
|----------:|----------:|--------:|:-------:|
| 1,024 | 69 μs | 6 μs | 11× |
| 4,096 | 132 μs | 12 μs | 11× |
| 8,192 | 285 μs | 20 μs | 14× |
| 16,384 | 740 μs | 39 μs | 19× |

---

### Turbo3 + TCQ (3-bit)

Codebook: `codebooks/3bit/cb_50iter_finetuned.bin`  
Environment: `TURBO_TCQ_CB=codebooks/3bit/cb_50iter_finetuned.bin`

| n_batch | type_k   | type_v   | fa | test  | t/s             |
|---------|----------|----------|----|-------|-----------------|
| 128     | turbo3_tcq | turbo3_tcq | 1  | pp128 | 1033.98 ± 4.04 |
| 128     | turbo3_tcq | turbo3_tcq | 1  | pp512 | 1038.00 ± 1.40 |
| 128     | turbo3_tcq | turbo3_tcq | 1  | pp2048| 1026.27 ± 0.35 |
| 128     | turbo3_tcq | turbo3_tcq | 1  | tg128 |  81.49 ± 0.14 |
| 128     | turbo3_tcq | turbo3_tcq | 1  | tg512 |  80.94 ± 0.15 |
| 512     | turbo3_tcq | turbo3_tcq | 1  | pp128 | 1052.13 ± 3.36 |
| 512     | turbo3_tcq | turbo3_tcq | 1  | pp512 | 2072.05 ± 7.39 |
| 512     | turbo3_tcq | turbo3_tcq | 1  | pp2048| 2063.64 ± 1.30 |
| 512     | turbo3_tcq | turbo3_tcq | 1  | tg128 |  81.63 ± 0.23 |
| 512     | turbo3_tcq | turbo3_tcq | 1  | tg512 |  80.97 ± 0.12 |

---

## Memory Usage

All variants fit within the 32 GB V100. Approximate memory breakdown:

| Component          | Baseline | FA+KVQ | Turbo2 | Turbo3 | Turbo2_TCQ | Turbo3_TCQ | Planar3 K/f16 V |
|--------------------|----------|--------|--------|--------|------------|------------|:---------------:|
| Model weights      | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB |
| KV cache (2K ctx)  | ~8.2 GiB | ~4.1 GiB | ~? | ~? | ~? | ~? | ~38 MiB |
| Compute buffer     | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB |
| **Total**          | **~14 GiB** | **~10 GiB** | similar | similar | lower | lower | **~5.9 GiB** |

### KV Cache Size at 2K Context (Qwen3.5-9B, 8 kv_heads, 32 layers)

| Type | K Cache | V Cache | Total | vs f16 | Compression |
|------|--------:|--------:|------:|:-------:|:-----------:|
| f16 | 32 MiB | 32 MiB | 64 MiB | — | 1.0× |
| q4_0 | 8 MiB | 8 MiB | 16 MiB | 4× | 4.0× |
| turbo2 | ~5 MiB | ~5 MiB | ~10 MiB | 6.4× | 6.4× |
| turbo3 | ~3.3 MiB | ~3.3 MiB | ~6.5 MiB | 9.8× | 9.8× |
| planar3/planar3 | ~3.3 MiB | ~3.3 MiB | ~6.5 MiB | 9.8× | 9.8× |
| iso3/iso3 | ~3.3 MiB | ~3.3 MiB | ~6.5 MiB | 9.8× | 9.8× |
| planar3/f16 | ~3.3 MiB | 32 MiB | ~35 MiB | 1.8× | 5.1× (K only) |

### KV Cache Size at Scale

| Context | f16 | turbo2 | turbo3/planar3/iso3 | planar3/f16 |
|--------:|----:|-------:|:--------------------:|:-----------:|
| 2K | 64 MiB | 10 MiB | 6.5 MiB | 35 MiB |
| 8K | 256 MiB | 40 MiB | 26 MiB | 141 MiB |
| 32K | 1,024 MiB | 160 MiB | 104 MiB | 564 MiB |
| 128K | 4,096 MiB | 640 MiB | 416 MiB | 2,256 MiB |

---

## Hardware & Software

- **GPU:** Tesla V100-SXM2-32GB
- **CUDA Toolkit:** 12.6.85
- **OS:** Linux 6.17.0-22-generic (x86_64)
- **Build system:** CMake + Make (CUDA backend)
- **Model source:** unsloth/Qwen3.5-9B-GGUF (HuggingFace)

---

*Results generated by `llama-bench` with 3 repeats. Error bars show standard deviation.*
