/*
 * triattention-bridge.cpp — C++ bridge for accessing llama internals from C
 *
 * Adapted from domvox's triattention-bridge.cpp for the spiritbuun/buun-llama-cpp fork.
 * Uses friend struct to access private KV cache members.
 */

#include "llama.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-context.h"

#include <algorithm>
#include <numeric>
#include <vector>

/* Friend accessor struct — granted access via friend declaration in llama-kv-cache.h */
struct tria_bridge_access {
    static ggml_tensor * get_k_tensor(llama_kv_cache * kv, int layer_idx) {
        if (layer_idx >= (int)kv->layers.size()) return nullptr;
        return kv->layers[layer_idx].k;
    }
    static ggml_tensor * get_v_tensor(llama_kv_cache * kv, int layer_idx) {
        if (layer_idx >= (int)kv->layers.size()) return nullptr;
        return kv->layers[layer_idx].v;
    }
    static size_t get_layers_count(llama_kv_cache * kv) {
        return kv->layers.size();
    }
};

/* Helper: extract llama_kv_cache from either pure KV or hybrid memory */
static llama_kv_cache * get_kv(void * ctx_void) {
    auto * ctx = (llama_context *)ctx_void;
    auto * mem = ctx->get_memory();
    if (!mem) {
        static int warned1 = 0;
        if (!warned1) { fprintf(stderr, "tria_bridge: get_memory() returned null\n"); warned1 = 1; }
        return nullptr;
    }

    /* Try direct cast first (pure attention models) */
    auto * kv = dynamic_cast<llama_kv_cache *>(mem);
    if (kv) return kv;

    /* Try hybrid memory (SSM+attention models like Qwen3.5) */
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
    if (hybrid) return hybrid->get_mem_attn();

    static int warned2 = 0;
    if (!warned2) { fprintf(stderr, "tria_bridge: dynamic_cast failed, type=%s\n", typeid(*mem).name()); warned2 = 1; }
    return nullptr;
}

extern "C" {
#include "triattention-runtime.h"

struct ggml_tensor * tria_get_k_tensor(void * ctx_void, int layer_idx) {
    auto * kv = get_kv(ctx_void);
    if (!kv) return nullptr;
    return tria_bridge_access::get_k_tensor(kv, layer_idx);
}

struct ggml_tensor * tria_get_v_tensor(void * ctx_void, int layer_idx) {
    auto * kv = get_kv(ctx_void);
    if (!kv) return nullptr;
    return tria_bridge_access::get_v_tensor(kv, layer_idx);
}

int tria_get_n_kv(void * ctx_void) {
    auto * kv = get_kv(ctx_void);
    if (!kv) return 0;

    auto * ctx = (llama_context *)ctx_void;
    const uint32_t n_seq = llama_n_seq_max(ctx);
    llama_pos pmax = -1;
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
        pmax = std::max(pmax, kv->seq_pos_max(s));
    }
    return (pmax >= 0) ? (int) (pmax + 1) : 0;
}

int tria_get_used_n_kv(void * ctx_void) {
    /* For now, use n_kv as approximation (works for single-slot server) */
    return tria_get_n_kv(ctx_void);
}

int tria_get_n_ctx(void * ctx_void) {
    auto * ctx = (llama_context *)ctx_void;
    if (!ctx) return 0;
    return (int) llama_n_ctx(ctx);
}

int tria_get_kv_positions(void * ctx_void, int * positions, int max_positions) {
    if (!ctx_void || !positions || max_positions <= 0) return 0;

    auto * kv = get_kv(ctx_void);
    if (!kv) return 0;

    /* Iterate through sequences to find positions */
    int n = 0;
    auto * ctx = (llama_context *)ctx_void;
    const uint32_t n_seq = llama_n_seq_max(ctx);

    /* For single-sequence: iterate positions from 0 to n_kv */
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq && n < max_positions; ++s) {
        llama_pos pmax = kv->seq_pos_max(s);
        if (pmax < 0) continue;
        for (llama_pos p = 0; p <= pmax && n < max_positions; ++p) {
            positions[n++] = (int)p;
        }
        break; /* single-slot: only first sequence */
    }
    return n;
}

int tria_compact_kv(struct tria_runtime * rt, void * ctx_void) {
    /* TODO: implement physical KV cache compaction.
     * For now, return 0 (no compaction) — scoring + eviction mask still works.
     * Physical compaction requires deeper integration with the KV cache's
     * internal tensor management. */
    return 0;
}

} /* extern "C" */
