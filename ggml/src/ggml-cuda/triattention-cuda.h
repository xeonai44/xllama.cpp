/*
 * triattention-cuda.h — TriAttention CUDA backend interface
 *
 * Mirrors triattention-hip.h but with CUDA types and naming.
 */

#ifndef TRIATTENTION_CUDA_H
#define TRIATTENTION_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compact KV cache rows on GPU (gather surviving rows contiguously) */
int tria_cuda_compact_rows(
        void * tensor_data,
        const uint32_t * h_indices,
        uint32_t n_keep,
        uint32_t first_move,
        uint32_t row_bytes);

/* Upload calibration stats to GPU memory */
int tria_cuda_stats_upload(
        const float * omega, int freq_count,
        const float * q_mean_real, const float * q_mean_imag,
        int n_kv_heads,
        float ** omega_dev_out,
        float ** q_mean_real_dev_out,
        float ** q_mean_imag_dev_out);

/* Free GPU stats */
void tria_cuda_stats_free(float * omega_dev, float * q_mean_real_dev, float * q_mean_imag_dev);

/* Download scores from GPU */
int tria_cuda_scores_download(float * scores, const float * scores_dev, int n_scores);

/* Score q8_0 K cache on GPU */
int tria_cuda_score_q8_0(
        const void * k_data_dev,
        int n_tokens,
        int score_start,
        int cur_pos,
        int n_embd_k_gqa,
        int n_kv_heads,
        int head_dim,
        int freq_count,
        const int * key_pos,
        const float * omega_dev,
        const float * q_mean_real_dev,
        const float * q_mean_imag_dev,
        int q_mean_offset,
        float layer_weight,
        float * global_scores_dev,
        int n_offsets,
        const int * offsets);

#ifdef __cplusplus
}
#endif

#endif /* TRIATTENTION_CUDA_H */
