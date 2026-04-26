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
#include "ggml.h"
#include "ggml-backend.h"
#include "triattention-backend.h"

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
    static llama_kv_cells & get_cells(llama_kv_cache * kv, uint32_t stream = 0) {
        return kv->v_cells[stream];
    }
    static uint32_t get_n_stream(llama_kv_cache * kv) {
        return kv->n_stream;
    }
    static size_t get_layers_size(llama_kv_cache * kv) {
        return kv->layers.size();
    }
    static ggml_tensor * get_layer_k(llama_kv_cache * kv, int li) {
        if (li >= (int)kv->layers.size()) return nullptr;
        return kv->layers[li].k;
    }
    static ggml_tensor * get_layer_v(llama_kv_cache * kv, int li) {
        if (li >= (int)kv->layers.size()) return nullptr;
        return kv->layers[li].v;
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
    if (!rt || !ctx_void) return 0;
    if (!rt->global_scores || rt->global_budget <= 0) return 0;

    auto * kv = get_kv(ctx_void);
    if (!kv) return 0;

    int n_kv = tria_get_n_kv(ctx_void);
    int n_used = tria_get_used_n_kv(ctx_void);
    if (n_kv <= 0 || n_used <= 0) return 0;

    int n_old = n_used - rt->window;
    if (n_old <= 0) return 0;

    int budget = rt->global_budget;
    if (budget >= n_old) return 0;  /* nothing to evict */

    int n_to_evict = n_old - budget;
    if (n_to_evict <= 0) return 0;

    /* ── Step 1: Build keep-index list from global_scores ────────────── */
    /* Pair (score, position) for old tokens, sort descending, keep top budget */
    std::vector<std::pair<float, int>> scored;
    scored.reserve(n_old);
    for (int i = 0; i < n_old; i++) {
        scored.emplace_back(rt->global_scores[i], i);
    }

    /* Partial sort: keep top budget positions by score */
    std::nth_element(scored.begin(), scored.begin() + budget, scored.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });

    /* Extract kept positions and sort them (must be in position order for sequential gather) */
    std::vector<int> keep_positions;
    keep_positions.reserve(budget);
    for (int i = 0; i < budget && i < (int)scored.size(); i++) {
        keep_positions.push_back(scored[i].second);
    }
    std::sort(keep_positions.begin(), keep_positions.end());

    /* Build evicted positions set for cell cleanup */
    std::vector<bool> is_kept(n_old, false);
    for (int p : keep_positions) {
        if (p < n_old) is_kept[p] = true;
    }

    /* ── Step 2: Compact each layer's K and V tensors ─────────────── */
    int n_layers = (int)tria_bridge_access::get_layers_size(kv);
    int compacted_layers = 0;

    /* Build the full keep-index array: kept old positions + window positions.
     * After compaction, the tensor layout will be:
     *   [0..budget)       = kept old rows (gathered from original positions)
     *   [budget..budget+window) = window rows (originally at n_old..n_used-1)
     *   [budget+window..) = unused (old data, will be overwritten) */
    const int window = n_used - n_old;
    const int total_keep = budget + window;

    std::vector<uint32_t> keep_indices;
    keep_indices.reserve(total_keep);
    for (int p : keep_positions) {
        keep_indices.push_back((uint32_t)p);
    }
    for (int i = n_old; i < n_used; i++) {
        keep_indices.push_back((uint32_t)i);
    }

    for (int li = 0; li < n_layers; li++) {
        ggml_tensor * k_tensor = tria_bridge_access::get_layer_k(kv, li);
        ggml_tensor * v_tensor = tria_bridge_access::get_layer_v(kv, li);

        for (ggml_tensor * t : {k_tensor, v_tensor}) {
            if (!t || !t->data) continue;

            const int64_t row_elems = t->ne[0];
            const size_t row_bytes = ggml_row_size(t->type, row_elems);

            if (g_tria_backend.compact_rows) {
                /* CUDA gather via backend.
                 * compact_rows(tensor_data, h_indices, n_keep, first_move, row_bytes)
                 * does: gather rows from indices[first_move..n_keep) into scratch,
                 *       then copy scratch back to tensor[first_move..n_keep).
                 * We want to gather ALL indices (first_move=0), so it copies
                 * keep_indices[0..total_keep) rows into positions 0..total_keep. */
                int rc = g_tria_backend.compact_rows(
                    t->data, keep_indices.data(),
                    (uint32_t)total_keep, 0, (uint32_t)row_bytes);

                if (rc != 0) {
                    fprintf(stderr, "tria_compact: CUDA gather failed for layer %d (%s), rc=%d\n",
                            li, (t == k_tensor ? "K" : "V"), rc);
                    continue;
                }
            } else {
                /* CPU fallback: gather rows manually via ggml_backend_tensor_get/put */
                const size_t tensor_bytes = (size_t)n_used * row_bytes;
                std::vector<uint8_t> src_buf(tensor_bytes);
                std::vector<uint8_t> dst_buf((size_t)total_keep * row_bytes);

                ggml_backend_tensor_get(t, src_buf.data(), 0, tensor_bytes);

                for (int i = 0; i < total_keep; i++) {
                    memcpy(dst_buf.data() + (size_t)i * row_bytes,
                           src_buf.data() + (size_t)keep_indices[i] * row_bytes,
                           row_bytes);
                }

                ggml_backend_tensor_set(t, dst_buf.data(), 0, (size_t)total_keep * row_bytes);
            }
        }
        compacted_layers++;
    }

    /* ── Step 3: Update KV cells metadata ─────────────────────────── */
    {
        const uint32_t n_stream = tria_bridge_access::get_n_stream(kv);
        for (uint32_t s = 0; s < n_stream; s++) {
            llama_kv_cells & cells = tria_bridge_access::get_cells(kv, s);
            /* Remove evicted cells — iterate from highest position to lowest */
            for (int i = n_old - 1; i >= 0; i--) {
                if (!is_kept[i] && i < (int)cells.size() && !cells.is_empty(i)) {
                    cells.rm(i);
                }
            }
        }
    }

    /* ── Step 4: Update runtime state ──────────────────────────────── */
    int new_n_old = budget;

    /* Rebuild global_scores for kept positions only */
    float * new_scores = (float *)malloc((size_t)new_n_old * sizeof(float));
    if (new_scores) {
        int j = 0;
        for (int p : keep_positions) {
            if (j < new_n_old && p < rt->global_n)
                new_scores[j++] = rt->global_scores[p];
        }
        free(rt->global_scores);
        rt->global_scores = new_scores;
        rt->global_n = new_n_old;
    }

    rt->compaction_active = 1;
    rt->n_scored = tria_get_n_kv(ctx_void);

    fprintf(stderr, "tria_compact: evicted %d/%d tokens across %d layers (budget=%d, window=%d)\n",
            n_to_evict, n_old, compacted_layers, budget, rt->window);

    return n_to_evict;
}

} /* extern "C" */
