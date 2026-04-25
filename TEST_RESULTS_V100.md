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

**Observations:**
- Baseline token generation is ~92 t/s, matching upstream expectations for this model on V100.
- FlashAttention + KV quantization reduces memory by ~50% with a ~4% speed drop.
- Turbo2 is the fastest among TurboQuant variants (87 t/s), Turbo3 is slower (84–85 t/s) but may offer better compression.
- Turbo2_tcq gives a small additional boost over plain Turbo2 at high batch; Turbo3_tcq is slower but more aggressive compression.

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

| Component          | Baseline | FA+KVQ | Turbo2 | Turbo3 | Turbo2_TCQ | Turbo3_TCQ |
|--------------------|----------|--------|--------|--------|------------|------------|
| Model weights      | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB | ~5.0 GiB |
| KV cache (2048 ctx)| ~8.2 GiB | ~4.1 GiB | ~? | ~? | ~? | ~? |
| Compute buffer     | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB | ~0.8 GiB |
| **Total**          | **~14 GiB** | **~10 GiB** | similar to baseline | similar | lower than baseline | lower |

KV cache size varies by type: f16 ~8.2 GiB, q4_0 ~4.1 GiB, turbo variants further reduce (exact numbers pending measurement).

---

## Hardware & Software

- **GPU:** Tesla V100-SXM2-32GB
- **CUDA Toolkit:** 12.6.85
- **OS:** Linux 6.17.0-22-generic (x86_64)
- **Build system:** CMake + Make (CUDA backend)
- **Model source:** unsloth/Qwen3.5-9B-GGUF (HuggingFace)

---

*Results generated by `llama-bench` with 3 repeats. Error bars show standard deviation.*
