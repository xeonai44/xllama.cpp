/*
 * triattention-backend.c — resolve GPU acceleration at init time
 *
 * For CUDA builds: uses triattention-cuda.cu kernels
 * For CPU-only builds: no GPU scoring, CPU fallback only
 */
#include "triattention-backend.h"
#include <string.h>

struct tria_backend g_tria_backend;

#ifdef GGML_USE_CUDA
#include "triattention-cuda.h"

int tria_backend_init(void) {
    g_tria_backend.stats_upload    = tria_cuda_stats_upload;
    g_tria_backend.stats_free      = tria_cuda_stats_free;
    g_tria_backend.score_q8_0      = tria_cuda_score_q8_0;
    g_tria_backend.scores_download = tria_cuda_scores_download;
    g_tria_backend.compact_rows    = tria_cuda_compact_rows;
    return 1;
}

#else
/* CPU-only build — no GPU acceleration */

int tria_backend_init(void) {
    memset(&g_tria_backend, 0, sizeof(g_tria_backend));
    return 0;
}

#endif
