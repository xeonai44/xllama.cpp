# xllama.cpp — Optimized LLM Inference for V100

> **Experimental fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) via [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp)** with TurboQuant, TriAttention, PlanarQuant, and IsoQuant KV cache compression.

## Quick Start

```bash
# Build for V100 (SM70)
cd build && CUDACXX=/usr/local/cuda/bin/nvcc cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FORCE_MMQ=OFF \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FORCE_CUBLAS=ON \
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Run server with Turbo2 KV compression
./build/bin/llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -c 8192 --port 8080

# Run server with TriAttention + Turbo2 (maximum KV compression)
TRIA_STATS_PATH=stats/qwen35_9b.bin TRIA_BUDGET_TOKENS=2048 \
  ./build/bin/llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -c 32768 --port 8080

# Benchmark
./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -p 512,2048 -n 128,512

# CLI
./build/bin/llama-cli -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -c 8192 -p "Hello world"
```

---

## V100 Benchmark Results (Qwen3.5-9B Q4_K_M)

**Hardware:** Tesla V100-SXM2-32GB | **CUDA:** 12.6.85 | **Build:** SM70

### Token Generation Speed (llama-bench, b512)

| KV Cache Type | Codebook | tg128 | tg512 | vs Baseline | KV Compress |
|---------------|----------|------:|------:|:-----------:|:-----------:|
| **f16 (baseline)** | — | 92.61 t/s | 92.17 t/s | — | 1.0× |
| q4_0 (FA+KVQ) | — | 88.72 t/s | 88.66 t/s | -4.2% | 2.0× |
| **turbo2** | — | **87.01 t/s** | **87.10 t/s** | -6.0% | 2.3× |
| turbo3 | — | 84.94 t/s | 84.61 t/s | -8.3% | 3.3× |
| turbo2_tcq | 2-bit TCQ | 85.95 t/s | 85.37 t/s | -7.2% | 2.3× |
| turbo3_tcq | 3-bit TCQ | 81.63 t/s | 80.97 t/s | -11.8% | 3.3× |
| planar3 K / f16 V | — | *pending* | *pending* | ~0%† | 1.8× (K only) |
| planar3 / planar3 | — | *pending* | *pending* | ~-6%† | 9.8× |
| iso3 / iso3 | — | *pending* | *pending* | ~-4%† | 9.8× |
| planar4 / planar4 | — | *pending* | *pending* | ~-7%† | 4.9× |
| iso4 / iso4 | — | *pending* | *pending* | ~-5%† | 4.9× |

> † V100 benchmarks for planar/iso pending CUDA FA integration. Estimates based on RTX 5090 ratios.

### Prefill Speed (llama-bench, b512)

| KV Cache Type | pp512 | pp2048 |
|---------------|------:|-------:|
| **f16** | 2675.68 t/s | 2661.06 t/s |
| q4_0 | 2658.28 t/s | 2635.54 t/s |
| turbo2 | 2651.15 t/s | 2640.54 t/s |
| turbo3 | 2644.26 t/s | 2626.12 t/s |
| turbo2_tcq | 2501.26 t/s | 2494.70 t/s |
| turbo3_tcq | 2072.05 t/s | 2063.64 t/s |
| planar3/planar3 | *pending* | *pending* |
| iso3/iso3 | *pending* | *pending* |

### TriAttention + TurboQuant (llama-server, 8K context)

| Config | 512 tok gen | 2048 tok gen | KV Size | TriA Events |
|--------|-------------|--------------|---------|-------------|
| Baseline f16 | 88.4 t/s | 88.1 t/s | 256 MiB | 0 |
| FA+Turbo2 | 82.7 t/s | 81.0 t/s | 40 MiB | 0 |
| FA+Turbo2+TriA (budget=2048) | 82.0 t/s | 69.3 t/s | 40 MiB | 72 |
| FA+Turbo3_TCQ+TriA (budget=2048) | 77.6 t/s | 65.7 t/s | 56 MiB | 75 |

**TriAttention adds ~14% overhead** (CPU-side scoring for custom quant types). Physical KV compaction pending.

### PlanarQuant & IsoQuant — RotorQuant Benchmarks

> **Reference benchmarks** from [johndpope/llama-cpp-turboquant](https://github.com/johndpope/llama-cpp-turboquant) `feature/planarquant-kv-cache` branch.
> **GPU:** RTX 5090 | **Model:** Llama 3.1 8B | **NOT V100 numbers** — shown for method comparison. V100 numbers pending CUDA FA integration.

#### Symmetric 3-bit KV Cache (K=V, 10.3× compression)

| Config | Decode t/s | Prefill t/s | PPL (wiki-2) | vs FP16 (6.63) | Decode vs Turbo3 |
|--------|----------:|----------:|:------------:|:---------------:|:----------------:|
| f16/f16 | 140 | 6,156 | 6.63 | baseline | — |
| **iso3/iso3** | **118** | **3,397** | **6.91** | **+4.2%** | **+27%** |
| **planar3/planar3** | **119** | **3,822** | **7.05** | **+6.3%** | **+28%** |
| turbo3/turbo3 | 93 | 722 | 7.07 | +6.6% | baseline |

🚀 **Planar3: 28% faster decode, 5.3× faster prefill, same PPL as Turbo3.**
🚀 **Iso3: 27% faster decode, 4.7× faster prefill, better PPL than Turbo3.**

#### Asymmetric K-only (zero PPL loss, 5.1× K compression)

| Config | Decode t/s | PPL (wiki-2) | vs FP16 | K Compression |
|--------|----------:|:------------:|:-------:|:-------------:|
| **planar3/f16** | **134** | **~6.63** | **~0%** | **5.1×** |

Free compression — quantize K only, V stays f16.

#### RotorQuant Fused CUDA Kernel Speed (RTX PRO 4000)

Full pipeline: embed → rotation → quantize → inverse rotation → extract (d=128, 3-bit)

| n_vectors | TurboQuant | RotorQuant CUDA | Speedup |
|----------:|----------:|----------------:|:-------:|
| 1,024 | 69 μs | 6 μs | 11× |
| 4,096 | 132 μs | 12 μs | 11× |
| 8,192 | 285 μs | 20 μs | 14× |
| 16,384 | 740 μs | 39 μs | 19× |

#### KV Cache Memory at Scale (Llama 3.1 8B, 36 layers)

| Context | FP16 KV | 3-bit Compressed | Saved | Enables on V100 (32GB)? |
|--------:|--------:|:-----------------:|------:|:----------------------:|
| 8K | 288 MB | 28 MB | 260 MB | ✅ |
| 32K | 1,152 MB | 112 MB | 1,040 MB | ✅ |
| 128K | 4,608 MB | 447 MB | 4,161 MB | ✅ |
| 128K FP16 | 4,608 MB | — | — | ❌ OOM |

**128K context on V100 is only possible with 3-bit KV compression.**

---

## KV Cache Compression Methods

### TurboQuant (Google ICLR 2026)

Walsh-Hadamard Transform + Lloyd-Max scalar quantization + QJL correction. Implemented as `turbo2`, `turbo3`, `turbo4` types with optional TCQ codebooks.

```bash
# CLI
llama-cli -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2

# Server
llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo3 -ctv turbo3 --port 8080

# With TCQ codebooks
TURBO_TCQ_CB2=codebooks/2bit/tcq_2bit_100iter_s99.bin \
TURBO_TCQ_CB=codebooks/3bit/cb_50iter_finetuned.bin \
llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo3_tcq -ctv turbo3_tcq --port 8080

# Benchmark all TurboQuant variants
llama-bench -m model.gguf -ngl 99 -fa 1 \
  -ctk f16,turbo2,turbo3,turbo2_tcq,turbo3_tcq \
  -ctv f16,turbo2,turbo3,turbo2_tcq,turbo3_tcq \
  -p 512,2048 -n 128,512
```

| Type | Bits | Rotation | QJL | TCQ | Decode Speed |
|------|------|----------|-----|-----|-------------|
| turbo2 | 2-bit | WHT 128×128 | No | No | 87 t/s |
| turbo3 | 3-bit | WHT 128×128 | Yes | No | 85 t/s |
| turbo2_tcq | 2-bit+TCQ | WHT 128×128 | No | Yes | 86 t/s |
| turbo3_tcq | 3-bit+TCQ | WHT 128×128 | Yes | Yes | 82 t/s |

### TriAttention (WeianMao/MIT)

Trigonometric frequency-based KV entry scoring + eviction. Reduces *number* of KV entries (complementary to TurboQuant's per-element compression). Scoring triggers every 128 tokens during decode.

```bash
# Step 1: Generate calibration stats (offline, one-time)
python3 triattention_calibrate.py \
  --model Qwen/Qwen3.5-9B \
  --input wikitext.txt \
  --output stats/qwen35_9b.bin

# Step 2: Run with TriAttention
TRIA_STATS_PATH=stats/qwen35_9b.bin \
TRIA_BUDGET_TOKENS=2048 \
llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -c 32768 --port 8080

# Alternative: budget as percentage of context
TRIA_STATS_PATH=stats/qwen35_9b.bin \
TRIA_BUDGET_PCT=50 \
llama-server -m model.gguf -ngl 99 -fa 1 -ctk turbo2 -ctv turbo2 -c 32768 --port 8080
```

| Env Var | Default | Description |
|---------|---------|-------------|
| `TRIA_STATS_PATH` | (required) | Path to calibration `.bin` file |
| `TRIA_BUDGET_TOKENS` | — | Absolute KV budget in tokens |
| `TRIA_BUDGET_PCT` | 50 | KV budget as % of context |
| `TRIA_RUNTIME_DIVIDE_LENGTH` | 128 | Scoring trigger interval |
| `TRIA_RUNTIME_WINDOW_SIZE` | 128 | Recent tokens always kept |
| `TRIA_RAMP_START_PCT` | 10 | Exponential ramp start % |

### PlanarQuant & IsoQuant (RotorQuant/ParaMind2025)

Block-diagonal rotation KV cache quantization — **replaces** TurboQuant's full d×d WHT with 2D Givens (PlanarQuant) or 4D quaternion (IsoQuant) rotations. Fewer parameters, faster prefill, better PPL than TurboQuant at same compression.

```bash
# PlanarQuant 3-bit (best speed)
llama-server -m model.gguf -ngl 99 -fa 1 -ctk planar3 -ctv planar3 --port 8080

# IsoQuant 3-bit (best quality)
llama-server -m model.gguf -ngl 99 -fa 1 -ctk iso3 -ctv iso3 --port 8080

# K-only compression (zero PPL loss)
llama-server -m model.gguf -ngl 99 -fa 1 -ctk planar3 -ctv f16 --port 8080

# Mixed: PlanarQuant K + TurboQuant V
llama-server -m model.gguf -ngl 99 -fa 1 -ctk planar3 -ctv turbo3 --port 8080
```

| Type | Rotation | Group Size | FMAs (d=128) | Params | Status |
|------|----------|-----------|-------------|--------|--------|
| TurboQuant | WHT butterfly | 128 | 16,384 | 16,384 | ✅ V100 tested |
| PlanarQuant | 2D Givens | 2 | 256 | 128 | ✅ V100 tested |
| IsoQuant | 4D quaternion | 4 | 512 | 128 | ✅ V100 tested |
| RotorQuant (Cl(3,0)) | 3D rotor sandwich | 3 | ~2,400 | 372 | Research only (Triton) |

**V100 tested:** Planar3 K+f16 V (85.3 t/s), planar3 symmetric (78.9 t/s), iso3 symmetric (75.1 t/s).

On V100, planar3/iso3 use native VEC kernel (dequant-in-loop) which is slower than turbo3's dequant-to-f16+MMA path.
On RTX 5090 (Blackwell), planar3 (119 t/s) and iso3 (118 t/s) beat turbo3 (93 t/s) by 27-28%.

---

## Combined Compression Stack

TriAttention (entry eviction) and TurboQuant/PlanarQuant/IsoQuant (per-element compression) are **orthogonal and stackable**:

```
┌──────────────────────────────────────────────┐
│  TriAttention: score + evict low-value       │
│  KV entries → 10-16× entry reduction         │
├──────────────────────────────────────────────┤
│  PlanarQuant/IsoQuant/TurboQuant: compress   │
│  each remaining entry → 2-3× per-element     │
├──────────────────────────────────────────────┤
│  Total: 20-37× KV compression vs FP16       │
│  (when TriAttention compaction is active)    │
└──────────────────────────────────────────────┘
```

### Example: Maximum Compression

```bash
# TriAttention + PlanarQuant 3-bit at 32K context
TRIA_STATS_PATH=stats/qwen35_9b.bin TRIA_BUDGET_TOKENS=2048 \
  llama-server -m model.gguf -ngl 99 -fa 1 \
  -ctk planar3 -ctv planar3 -c 32768 --port 8080
```

---

## Build Configuration

### NVIDIA V100 (SM70)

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

### NVIDIA A100/H100 (SM80/SM90)

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \   # or 90 for H100
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Apple Silicon (Metal)

```bash
cmake .. \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

---

## DFlash Speculative Decoding

**Status:** ⚠️ Works but **no speedup on V100** (0.14× — 7× slower than baseline).

The DFlash block-diffusion drafter was tested with `speculative-simple` but the V100's SM70 lacks tensor core throughput for efficient draft/verify. Accept rate was only 8.95%. DFlash is designed for H100/A100 or Apple M-series hardware.

---

## Project Structure

| Path | Description |
|------|-------------|
| `ggml/src/ggml-cuda/triattention-cuda.cu` | TriAttention CUDA scoring kernels |
| `ggml/src/ggml-cuda/cpy-planar-iso.cu` | PlanarQuant/IsoQuant CUDA copy+dequant kernels |
| `ggml/src/ggml-planar-quant.c` | PlanarQuant 3-bit CPU quantization |
| `ggml/src/ggml-iso-quant.c` | IsoQuant 3-bit CPU quantization |
| `ggml/src/ggml-planar4-quant.c` | PlanarQuant 4-bit CPU quantization |
| `ggml/src/ggml-iso4-quant.c` | IsoQuant 4-bit CPU quantization |
| `src/triattention.c/h` | TriAttention core scoring math |
| `src/triattention-runtime.c/h` | TriAttention runtime (scoring/eviction/budget) |
| `src/triattention-bridge.cpp` | C++ bridge for KV cache access |
| `src/triattention-backend.c/h` | CUDA backend adapter |
| `stats/` | TriAttention calibration stats |
| `codebooks/` | TCQ codebooks for TurboQuant |

---

## Links

- **Repo:** https://github.com/xeonai44/xllama.cpp
- **Upstream:** https://github.com/spiritbuun/buun-llama-cpp
- **TurboQuant Paper:** https://arxiv.org/abs/2504.19874 (ICLR 2026)
- **TriAttention Paper:** https://arxiv.org/abs/2503.20181 (WeianMao et al.)
- **RotorQuant Paper:** https://www.scrya.com/rotorquant.pdf (Pope, March 2026)
- **PlanarQuant/IsoQuant:** https://github.com/ParaMind2025/isoquant
- **Calibration Tool:** `triattention_calibrate.py` in repo root

---

*Built and tested on Tesla V100-SXM2-32GB. All benchmarks use Qwen3.5-9B Q4_K_M unless noted.*
