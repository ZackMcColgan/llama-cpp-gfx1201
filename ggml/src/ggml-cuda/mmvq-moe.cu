#define GGML_CUDA_TQ_SHARED_LUT 1
#include "mmvq-moe.cuh"
#include "mmvq-vecdot.cuh"
#include "mmvq.cuh"
#include "moe-expert-cache.h"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>

// Verify-batch expert deduplication (Rank 4): groups (channel_dst, token_idx) entries that hit
// the same expert so each distinct expert is loaded once across all T verify tokens.
struct moe_verify_plan_buf_t {
    int32_t * d_expert = nullptr; // [256]
    int32_t * d_offset = nullptr; // [256]
    int32_t * d_count  = nullptr; // [256]
    int32_t * d_pairs  = nullptr; // [256]
    int32_t * d_ngrp   = nullptr; // [1]
    bool      failed   = false;
};
static moe_verify_plan_buf_t g_verify_plan[GGML_CUDA_MAX_DEVICES];
static std::mutex            g_verify_plan_mu;

static __global__ void moe_verify_dedup_plan_kernel(
        const int32_t * __restrict__ ids,
        uint32_t nchannels_dst, uint32_t ncols_dst, uint32_t ids_stride,
        int32_t * __restrict__ grp_expert,
        int32_t * __restrict__ grp_offset,
        int32_t * __restrict__ grp_count,
        int32_t * __restrict__ grp_pairs,
        int32_t * __restrict__ out_ngrp) {
    if (threadIdx.x != 0) {
        return;
    }
    int32_t ngrp = 0;
    const int32_t total = (int32_t) (nchannels_dst * ncols_dst);
    int32_t tmp_exp[256];
    int32_t tmp_cnt[256];
    int32_t tmp_pair[256];
    for (int32_t tok = 0; tok < (int32_t) ncols_dst; tok++) {
        for (int32_t ch = 0; ch < (int32_t) nchannels_dst; ch++) {
            const int32_t eid = ids[ch + tok * ids_stride];
            if (eid < 0) {
                tmp_pair[tok * (int32_t) nchannels_dst + ch] = -1;
                continue;
            }
            int32_t g = -1;
            for (int32_t k = 0; k < ngrp; k++) {
                if (tmp_exp[k] == eid) {
                    g = k;
                    break;
                }
            }
            if (g < 0) {
                g = ngrp++;
                tmp_exp[g] = eid;
                tmp_cnt[g] = 0;
            }
            tmp_cnt[g]++;
            tmp_pair[tok * (int32_t) nchannels_dst + ch] = g;
        }
    }
    int32_t off = 0;
    for (int32_t g = 0; g < ngrp; g++) {
        grp_expert[g] = tmp_exp[g];
        grp_offset[g] = off;
        grp_count[g]  = 0;
        off += tmp_cnt[g];
    }
    for (int32_t tok = 0; tok < (int32_t) ncols_dst; tok++) {
        for (int32_t ch = 0; ch < (int32_t) nchannels_dst; ch++) {
            const int32_t g = tmp_pair[tok * (int32_t) nchannels_dst + ch];
            if (g < 0) {
                continue;
            }
            const int32_t pos = grp_offset[g] + grp_count[g]++;
            grp_pairs[pos] = (ch << 8) | tok;
        }
    }
    (void) total;
    *out_ngrp = ngrp;
}

template <ggml_type type, int c_rows_per_block>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr,
        const int32_t * __restrict__ grp_expert,
        const int32_t * __restrict__ grp_offset,
        const int32_t * __restrict__ grp_count,
        const int32_t * __restrict__ grp_pairs,
        const int32_t * __restrict__ d_ngrp,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride) {
    const int32_t g = (int32_t) blockIdx.y;
    if (g >= *d_ngrp) {
        return;
    }
    const int row0 = c_rows_per_block * (int) blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;
    }
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

#if defined(GGML_CUDA_TQ_SHARED_LUT) && !defined(GGML_CUDA_TQ_F32_DOT)
    if constexpr (ggml_cuda_type_is_tq(type)) {
        tq_lut_i8_load_shared(threadIdx.x, warp_size);
    }
#endif

    const int32_t raw_id = grp_expert[g];
    const uint32_t channel_x_raw = (uint32_t) raw_id;
    const bool cold = cold_base != nullptr && channel_x_raw >= n_res_cold;
    const void * vx_use = cold ? cold_base : vx_ptr;
    const uint32_t channel_x = cold ? (channel_x_raw - n_res_cold) : channel_x_raw;
    const uint32_t stride_channel_x_use = cold ? cold_channel_stride : stride_channel_x;
    const uint32_t stride_row_x_use     = (cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
    const int kbx_offset = (int) (channel_x * stride_channel_x_use + (uint32_t) row0 * stride_row_x_use);

    const int blocks_per_row_x = (int) ncols_x / qk;
    const int rows_left  = (int) nrows_x - row0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;
    const int n_items    = rows_valid * blocks_per_row_x;
    const int n_groups   = warp_size / (qi / vdr);
    const int kqs        = vdr * (threadIdx.x % (qi / vdr));

    const int32_t off = grp_offset[g];
    const int32_t cnt = grp_count[g];

    for (int32_t p0 = 0; p0 < cnt; p0 += 4) {
        const int32_t p_end = (p0 + 4 < cnt) ? (p0 + 4) : cnt;
        const int32_t np = p_end - p0;
        const block_q8_1 * ys[4] = {};
        uint32_t chs[4] = {};
        uint32_t toks[4] = {};
        for (int32_t k = 0; k < np; k++) {
            const int32_t packed = grp_pairs[off + p0 + k];
            chs[k]  = (uint32_t) (packed >> 8);
            toks[k] = (uint32_t) (packed & 0xff);
            const uint32_t channel_y = fastmodulo(chs[k], nchannels_y);
            ys[k] = ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y + toks[k] * stride_col_y;
        }
        float tmp[4][c_rows_per_block] = {};
        for (int it = threadIdx.x / (qi / vdr); it < n_items; it += n_groups) {
            const int i   = it / blocks_per_row_x;
            const int kbx = it % blocks_per_row_x;
            const int kby = kbx * (qk / QK8_1);
            const int row_kbx = kbx_offset + i * (int) stride_row_x_use + kbx;
            for (int32_t k = 0; k < np; k++) {
                tmp[k][i] += vec_dot_q_cuda(vx_use, &ys[k][kby], row_kbx, kqs);
            }
        }
        for (int32_t k = 0; k < np; k++) {
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[k][i] = warp_reduce_sum<warp_size>(tmp[k][i]);
            }
            if (threadIdx.x < (uint32_t) c_rows_per_block && (c_rows_per_block == 1 || (uint32_t) (row0 + threadIdx.x) < nrows_x)) {
                dst_ptr[chs[k] * stride_channel_dst + toks[k] * stride_col_dst + row0 + threadIdx.x] = tmp[k][threadIdx.x];
            }
        }
    }
}

#if defined(GGML_CUDA_TQ_SHARED_LUT) && !defined(GGML_CUDA_TQ_F32_DOT)
// Wave32-native fused dynamic-m grouped MoE kernel for TQK6/TQK7 (m=1..4):
// - Loads and dequantizes each unique expert's weights ONCE per step regardless of how many tokens route to it.
// - Fuses gate and up projections into a single launch per expert group when has_gate is true.
// - Uses c_rows_per_block=2 to keep register pressure low and scratch=0.
template <ggml_type type, int c_rows_per_block, bool has_gate>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_moe_grouped_v2(
        const void * vx_ptr, const void * vgate_ptr, const void * vy_ptr, float * dst_ptr,
        const int32_t * __restrict__ grp_expert,
        const int32_t * __restrict__ grp_offset,
        const int32_t * __restrict__ grp_count,
        const int32_t * __restrict__ grp_pairs,
        const int32_t * __restrict__ d_ngrp,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const ggml_glu_op active_glu, const float glu_limit,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride,
        const void * cold_gate_base, const uint32_t cold_gate_n_res,
        const uint32_t cold_gate_channel_stride, const uint32_t cold_gate_row_stride) {
    const int32_t g = (int32_t) blockIdx.y;
    if (g >= *d_ngrp) {
        return;
    }
    const int row0 = c_rows_per_block * (int) blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;
    }
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr int warp_size = 32;
    typedef typename tq_block_info<type>::block_t block_t;

    tq_lut_i8_load_shared(threadIdx.x, warp_size);

    const int32_t raw_id = grp_expert[g];
    const uint32_t channel_x_raw = (uint32_t) raw_id;
    const bool cold = cold_base != nullptr && channel_x_raw >= n_res_cold;
    const void * vx_use = cold ? cold_base : vx_ptr;
    const uint32_t channel_x = cold ? (channel_x_raw - n_res_cold) : channel_x_raw;
    const uint32_t stride_channel_x_use = cold ? cold_channel_stride : stride_channel_x;
    const uint32_t stride_row_x_use     = (cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
    const int kbx_offset = (int) (channel_x * stride_channel_x_use + (uint32_t) row0 * stride_row_x_use);

    const void * vgate_use = nullptr;
    int kbx_gate_offset = 0;
    uint32_t stride_row_gate_use = 0;
    if constexpr (has_gate) {
        const bool cold_g = cold_gate_base != nullptr && channel_x_raw >= cold_gate_n_res;
        vgate_use = cold_g ? cold_gate_base : vgate_ptr;
        const uint32_t ch_g = cold_g ? (channel_x_raw - cold_gate_n_res) : channel_x_raw;
        const uint32_t sc_g = cold_g ? cold_gate_channel_stride : stride_channel_x;
        stride_row_gate_use = (cold_g && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
        kbx_gate_offset = (int) (ch_g * sc_g + (uint32_t) row0 * stride_row_gate_use);
    }

    const int blocks_per_row_x = (int) ncols_x / qk;
    const int rows_left  = (int) nrows_x - row0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;
    const int n_items    = rows_valid * blocks_per_row_x;
    const int n_groups   = warp_size / (qi / vdr);
    const int kqs        = vdr * (threadIdx.x % (qi / vdr));
    const int l          = kqs / VDR_TQ_Q8_1_MMVQ;

    const int32_t off = grp_offset[g];
    const int32_t cnt = grp_count[g];

    for (int32_t p0 = 0; p0 < cnt; p0 += 4) {
        const int32_t p_end = (p0 + 4 < cnt) ? (p0 + 4) : cnt;
        const int32_t np = p_end - p0;
        const block_q8_1 * ys[4] = {};
        uint32_t chs[4] = {};
        uint32_t toks[4] = {};
        for (int32_t k = 0; k < np; k++) {
            const int32_t packed = grp_pairs[off + p0 + k];
            chs[k]  = (uint32_t) (packed >> 8);
            toks[k] = (uint32_t) (packed & 0xff);
            const uint32_t channel_y = fastmodulo(chs[k], nchannels_y);
            ys[k] = ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y + toks[k] * stride_col_y;
        }

        float tmp_up[4][c_rows_per_block] = {};
        float tmp_gate[4][c_rows_per_block] = {};

        for (int it = threadIdx.x / (qi / vdr); it < n_items; it += n_groups) {
            const int i   = it / blocks_per_row_x;
            const int kbx = it % blocks_per_row_x;
            const int kby = kbx * (qk / QK8_1);
            const int row_kbx = kbx_offset + i * (int) stride_row_x_use + kbx;

            // Load and dequantize up-projection weights ONCE for all np tokens
            const block_t * b_up = (const block_t *) vx_use + row_kbx;
            uint32_t s_up[TQ_STEPS_LANE];
            tq_states4<type>(b_up->qs, l, s_up);
            int w_up[TQ_STEPS_LANE];
#pragma unroll
            for (int j = 0; j < TQ_STEPS_LANE; ++j) {
                const uint32_t x = (s_up[j] & TQ_STATE_MASK) * 0x9e3779b1u;
                w_up[j] = (int) ((uint32_t) tq_lut_i8_s[x >> 21] | ((uint32_t) tq_lut_i8_s[(x >> 10) & 2047u] << 16));
            }
            const float d_up = __half2float(b_up->d) * TQ_LUT_I8_SCALE;

            for (int32_t k = 0; k < np; k++) {
                const block_q8_1 * b8 = &ys[k][kby] + l / 2;
                const int * q8 = (const int *) b8->qs + 4 * (l & 1);
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < TQ_STEPS_LANE; ++j) {
                    sumi = ggml_cuda_dp4a(w_up[j], q8[j], sumi);
                }
                tmp_up[k][i] += d_up * __low2float(b8->ds) * (float) sumi;
            }

            if constexpr (has_gate) {
                const int row_kbx_g = kbx_gate_offset + i * (int) stride_row_gate_use + kbx;
                const block_t * b_g = (const block_t *) vgate_use + row_kbx_g;
                uint32_t s_g[TQ_STEPS_LANE];
                tq_states4<type>(b_g->qs, l, s_g);
                int w_g[TQ_STEPS_LANE];
#pragma unroll
                for (int j = 0; j < TQ_STEPS_LANE; ++j) {
                    const uint32_t x = (s_g[j] & TQ_STATE_MASK) * 0x9e3779b1u;
                    w_g[j] = (int) ((uint32_t) tq_lut_i8_s[x >> 21] | ((uint32_t) tq_lut_i8_s[(x >> 10) & 2047u] << 16));
                }
                const float d_g = __half2float(b_g->d) * TQ_LUT_I8_SCALE;

                for (int32_t k = 0; k < np; k++) {
                    const block_q8_1 * b8 = &ys[k][kby] + l / 2;
                    const int * q8 = (const int *) b8->qs + 4 * (l & 1);
                    int sumi = 0;
#pragma unroll
                    for (int j = 0; j < TQ_STEPS_LANE; ++j) {
                        sumi = ggml_cuda_dp4a(w_g[j], q8[j], sumi);
                    }
                    tmp_gate[k][i] += d_g * __low2float(b8->ds) * (float) sumi;
                }
            }
        }

        for (int32_t k = 0; k < np; k++) {
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp_up[k][i] = warp_reduce_sum<warp_size>(tmp_up[k][i]);
                if constexpr (has_gate) {
                    tmp_gate[k][i] = warp_reduce_sum<warp_size>(tmp_gate[k][i]);
                }
            }
            if (threadIdx.x < (uint32_t) c_rows_per_block && (c_rows_per_block == 1 || (uint32_t) (row0 + threadIdx.x) < nrows_x)) {
                float result = tmp_up[k][threadIdx.x];
                if constexpr (has_gate) {
                    const float gate_value = tmp_gate[k][threadIdx.x];
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
                dst_ptr[chs[k] * stride_channel_dst + toks[k] * stride_col_dst + row0 + threadIdx.x] = result;
            }
        }
    }
}
#endif // defined(GGML_CUDA_TQ_SHARED_LUT) && !defined(GGML_CUDA_TQ_F32_DOT)

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// The block is (warp_size, ncols_dst) and ncols_dst spans the whole decode/verify band, and this
// kernel is the one that keeps the band on a single accumulation order (see the has_ids branch in
// mul_mat_vec_q_switch_ncols_dst), so its launch bound must cover the band rather than the per-type
// cap -- otherwise a launch with ncols_dst > cap fails outright.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false, int cold_pass = 0>
__launch_bounds__(MMVQ_MOE_MAX_BATCH_SIZE*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride, const uint32_t nchannels_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride,
        const void * cold_gate_base, const uint32_t cold_gate_n_res,
        const uint32_t cold_gate_channel_stride, const uint32_t cold_gate_row_stride,
        const void * stage_base = nullptr, const int32_t * stage_ids = nullptr) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
        // Per-(expert, token) MoE scale (down x topk weights). Indexed by
        // channel_dst + token_idx*nchannels_dst, one scalar per (expert, token).
        if (fusion.x_scale_channel_dst) {
            x_scale = (const float *) fusion.x_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;   // the padding block of ggml_cuda_grid_stall_pad (never block 0)
    }
    const int      blocks_per_row_x = ncols_x / qk;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

#if defined(GGML_CUDA_TQ_SHARED_LUT) && !defined(GGML_CUDA_TQ_F32_DOT)
    if constexpr (ggml_cuda_type_is_tq(type)) {
        tq_lut_i8_load_shared(threadIdx.y*warp_size + threadIdx.x, blockDim.y*warp_size); // all threads, before any return
    }
#endif

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    // The shared-expert lane reads its own table at channel 0; its routing id is not in `ids`,
    // so the cache slot lookup and the UVA cold seam apply to the routed lanes only.
    const int32_t raw_id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (!shared_expert && raw_id < 0) {
        return;
    }
    // The cache serves the routed lane through a materialized slot-remapped id (or the raw id for an
    // identity table); the shared-expert lane reads its own table at channel 0.
    const uint32_t channel_x_raw = (uint32_t) raw_id;
    // Phase 1b/3 UVA cold read.  An id >= n_res_cold is not a VRAM slot but host expert `id - n_res_cold`,
    // read in place from the pinned host alias.  The host geometry (per-expert stride `cold_channel_stride`,
    // per-row stride `cold_row_stride`) is returned by `moe_cache_get_cold`: for an unsplit or contiguous
    // axis-1 slice the row stride matches the arena (`cold_row_stride == 0`), while a strided axis-0 slice
    // uses the host pitch.  The default (cold_base == nullptr, n_res_cold == 0) leaves the resident-only
    // 1a contract untouched.
    const bool     cold      = !shared_expert && cold_base != nullptr && channel_x_raw >= n_res_cold;
    // The fused gate lane is a SEPARATE expert table with its own host geometry (same raw routing id,
    // but its own slot count and pinned host master), so resolve it independently of the up lane.
    const bool     gate_cold        = !shared_expert && cold_gate_base != nullptr && channel_x_raw >= cold_gate_n_res;
    if constexpr (cold_pass == 1) {
        if (cold || gate_cold) {
            return;
        }
    } else if constexpr (cold_pass == 2) {
        if (!cold && !gate_cold) {
            return;
        }
    }
    const void *   vx_use    = cold ? cold_base : vx;
    uint32_t       channel_x = shared_expert ? 0u : (cold ? (channel_x_raw - n_res_cold) : channel_x_raw);
    uint32_t       stride_channel_x_use = cold ? cold_channel_stride : stride_channel_x;
    uint32_t       stride_row_x_use     = (cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
    if constexpr (cold_pass == 2) {
        if (cold && stage_base != nullptr && stage_ids != nullptr) {
            for (int s = 0; s < 16; ++s) {
                if (stage_ids[s] == (int32_t) channel_x) {
                    vx_use = stage_base;
                    channel_x = (uint32_t) s;
                    stride_channel_x_use = stride_channel_x;
                    stride_row_x_use = stride_row_x;
                    break;
                }
            }
        }
    }
    const void *   vgate_use        = gate_cold ? cold_gate_base : vgate;
    const uint32_t gate_channel_x   = shared_expert ? 0u : (gate_cold ? (channel_x_raw - cold_gate_n_res) : channel_x_raw);
    const uint32_t gate_channel_x_st = gate_cold ? cold_gate_channel_stride : stride_channel_x;
    const uint32_t gate_row_x_st     = (gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset      = channel_x*stride_channel_x_use + row0*stride_row_x_use;
    const int kbx_offset_gate = gate_channel_x*gate_channel_x_st + row0*gate_row_x_st;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // split (row, kblock) items across the 8 thread groups: the K-split loop
    // leaves most groups idle on short-K MoE GEMMs (down K=512 -> 2 K-blocks)
    //
    // Row-loop clamp: the last row-block may hold fewer than `c_rows_per_block` valid rows, but the loop
    // below used to read all of them (only the write was guarded).  The dead loads walk `rpb - rem` rows
    // past the expert's last row -- into the next expert, and off the end of the tensor for the last
    // expert of the last host tensor (a cold read sources the pinned master in place).  Clamping the item
    // count skips them and leaves the valid-row accumulation order unchanged.
    const int rows_left  = row0 < (int) nrows_x ? (int) nrows_x - row0 : 0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;
    const int n_items    = rows_valid * blocks_per_row_x;
    const int n_groups = warp_size / (qi/vdr);
    const int kqs      = vdr * (threadIdx.x % (qi/vdr));
#if defined(RDNA2)
    // RDNA2: the item loop below costs a divide per (row, K-block) item and keeps one dot product in flight.
    // Walk the K-blocks with the rows of the block side by side instead.  A thread group g takes the items
    // it == g (mod n_groups), so in row i it takes the K-blocks kbx == g - i*blocks_per_row_x (mod n_groups), in
    // rising order: each row's partial sum is built from the same K-blocks in the same order as the item loop
    // builds it, so the result is bit-identical.  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    const bool rows_abreast = fusion.moe_rows_abreast;
#else
    constexpr bool rows_abreast = false;
#endif
    static_assert((n_groups & (n_groups - 1)) == 0, "the thread group count must be a power of two");
    if (rows_abreast && blocks_per_row_x % n_groups == 0) {
        // every row keeps the same K-blocks: one y block serves all rows
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += n_groups) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i < rows_valid) {
                    tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else if (rows_abreast && type != GGML_TYPE_IQ2_XS) {
        // the group's first K-block shifts from row to row; a row past the last valid one gets none
        // (IQ2_XS stays on the item loop here: its two items in flight are faster, k=2560 n=1 15.6 vs 16.5 us)
        const int g = threadIdx.x / (qi/vdr);
        int kb0[c_rows_per_block];
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            kb0[i] = i < rows_valid ? ((g - i*blocks_per_row_x) & (n_groups - 1)) : blocks_per_row_x;
        }
        for (int k0 = 0; k0 < blocks_per_row_x; k0 += n_groups) {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int kbx = kb0[i] + k0;
                if (kbx < blocks_per_row_x) {
                    const int kby = kbx * (qk/QK8_1);
                    tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else {
    // IQ2_XS is ALU/latency bound here: two items in flight per thread (-9 %); the other types lose from it
#pragma unroll type == GGML_TYPE_IQ2_XS ? 2 : 1
    for (int it = threadIdx.x / (qi/vdr); it < n_items; it += n_groups) {
        const int i   = it / blocks_per_row_x;
        const int kbx = it % blocks_per_row_x;
        const int kby = kbx * (qk/QK8_1);
        tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
            }
        }
    }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (fusion.x_scale_channel_dst) {
                result *= x_scale[channel_dst + token_idx * nchannels_dst];
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    // MoE down + weighted reduction (fusion.red_dst, 1 token, no shared lane): each expert lane of a row block counts in; the
    // last one sums the block's rows over the experts as moe_weighted_reduction does (same order, same expression).
    if constexpr (has_fusion) {
        if (warp_size == 32 && fusion.red_dst != nullptr && !shared_expert) {
            int * cnt = fusion.red_cnt + blockIdx.x;
            __threadfence();
            int prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(cnt, 1);
            }
            prev = ggml_cuda_shfl(prev, 0, 32);
            if (prev == (int) nchannels_dst - 1) {
                __threadfence();
                if ((int) threadIdx.x < rows_valid) {
                    const int   r  = row0 + threadIdx.x;
                    const float s0 = fusion.red_scale != nullptr ? fusion.red_scale[0] : 1.0f;
                    // This sum must be moe_weighted_reduction's own order AND expression: contracted, HIP clang
                    // turns `sum + (x * scale) * w` into an fma and the fold stops matching the graph's MUL + ADD
                    // chain (KLD 0.0021 against it on Qwen3-30B-A3B decode).  fusion.red_contract
                    // (GGML_CUDA_MWR_EXACT=0) is the pre-r324 sum, and it contracts the standalone kernels too.
                    if (!fusion.red_contract) {
#pragma clang fp contract(off)
                        float sum = (__builtin_nontemporal_load(&dst[r]) * s0) * fusion.red_w[0];
                        for (int e = 1; e < (int) nchannels_dst; ++e) {
                            const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                            sum += (__builtin_nontemporal_load(&dst[e*stride_channel_dst + r]) * s) * fusion.red_w[e];
                        }
                        fusion.red_dst[r] = sum;
                    } else {
                        float sum = (__builtin_nontemporal_load(&dst[r]) * s0) * fusion.red_w[0];
                        for (int e = 1; e < (int) nchannels_dst; ++e) {
                            const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                            sum += (__builtin_nontemporal_load(&dst[e*stride_channel_dst + r]) * s) * fusion.red_w[e];
                        }
                        fusion.red_dst[r] = sum;
                    }
                }
                if (threadIdx.x == 0) {
                    *cnt = 0;
                }
            }
        }
    }

    // GLU output -> Q8_1 for the down projection (fusion.glu_q8, 1 token, routed lanes): the 32 rows of a Q8_1 block come from
    // 32/rpb blocks, so each block adds its rows to the (slot, group) counter and the block that completes the group quantizes
    // it with one warp exactly as quantize_q8_1 does (same 32-lane reductions and rounding), then resets the counter.
    if constexpr (has_fusion) {
        if (warp_size == 32 && use_gate && (shared_expert ? fusion.shared_glu_q8 != nullptr : fusion.glu_q8 != nullptr)) {
            const int g = row0 / QK8_1;
            // the shared lane counts after the routed lanes (its channel_dst is 0, like the first routed lane's)
            const uint32_t lane = shared_expert ? gridDim.y - 1 : channel_dst;
            int * cnt = fusion.glu_q8_cnt + lane*(nrows_x/QK8_1) + g;
            __threadfence();
            int prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(cnt, rows_valid);
            }
            prev = ggml_cuda_shfl(prev, 0, 32);
            if (prev + rows_valid == QK8_1) {
                __threadfence();
                if (threadIdx.x < QK8_1) {
                    const float xi = __builtin_nontemporal_load(&dst[channel_dst*stride_channel_dst + g*QK8_1 + threadIdx.x]);
                    float amax = fabsf(xi);
                    float sum  = xi;
                    amax = warp_reduce_max<QK8_1>(amax);
                    sum  = warp_reduce_sum<QK8_1>(sum);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    block_q8_1 * ybase  = shared_expert ? fusion.shared_glu_q8 : fusion.glu_q8 + channel_dst*fusion.glu_q8_stride_channel;
                    const uint32_t ystr = shared_expert ? fusion.shared_glu_q8_stride : fusion.glu_q8_stride_channel;
                    block_q8_1 * y = ybase + g;
                    y->qs[threadIdx.x] = q;
                    if (threadIdx.x == 0) {
                        y->ds = make_half2(d, sum);
                        *cnt = 0;
                    }
                    // The row's padding blocks (its length padded to MATRIX_ROW_PADDING) are written as zeros, exactly as
                    // quantize_q8_1 writes them: the cache arena is reused across graphs, so a padded-row reader must not
                    // find stale blocks.  Only the block that completes the row's last group does it, and it owns the row.
                    if (g == (int) (nrows_x/QK8_1) - 1 && ystr > nrows_x/QK8_1) {
                        char * pad0 = (char *) (ybase + nrows_x/QK8_1);
                        char * pad1 = (char *) (ybase + ystr);
                        for (char * p = pad0 + threadIdx.x; p < pad1; p += QK8_1) {
                            *p = 0;
                        }
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template <ggml_type type>
void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    // Phase 1b/3 UVA cold seam.  The slot-remap consumer redirects the op's `src0` to the cache arena, so
    // `vx` IS the arena base here; look the table up by it and, when it serves cold experts
    // (MOE_EXPERT_CACHE_COLD=uva), pass the pinned host alias + resident slot count + host geometry to the
    // kernel.  The default lookup misses and the kernel gets (nullptr, 0, 0, 0): the resident-only 1a
    // contract, unchanged.  The fused gate lane is a different table/arena, so resolve its cold geometry
    // too (without it the fused kernel would index the compact gate arena with a cold (host) expert id).
    void *  cold_base  = nullptr;
    int64_t n_res_cold = 0;
    size_t  cold_channel_bytes = 0;
    size_t  cold_row_bytes     = 0;
    void *  cold_gate_base     = nullptr;
    int64_t cold_gate_n_res    = 0;
    size_t  cold_gate_channel_bytes = 0;
    size_t  cold_gate_row_bytes     = 0;
    if (moe_cache_enabled()) {
        (void) moe_cache_get_cold(vx, &cold_base, &n_res_cold, &cold_channel_bytes, &cold_row_bytes);
        if (cold_base != nullptr && fusion.gate != nullptr) {
            (void) moe_cache_get_cold(fusion.gate, &cold_gate_base, &cold_gate_n_res,
                                      &cold_gate_channel_bytes, &cold_gate_row_bytes);
        }
    }
    // The kernel indexes in type-block units; the cold geometry is reported in bytes.
    const size_t   ts = ggml_type_size(type);
    const uint32_t cold_channel_stride      = cold_channel_bytes      > 0 ? (uint32_t) (cold_channel_bytes      / ts) : 0;
    const uint32_t cold_row_stride          = cold_row_bytes          > 0 ? (uint32_t) (cold_row_bytes          / ts) : 0;
    const uint32_t cold_gate_channel_stride = cold_gate_channel_bytes > 0 ? (uint32_t) (cold_gate_channel_bytes / ts) : 0;
    const uint32_t cold_gate_row_stride     = cold_gate_row_bytes     > 0 ? (uint32_t) (cold_gate_row_bytes     / ts) : 0;

    // rows_per_block scaled for short-K expert GEMMs: the item-split loop in
    // mul_mat_vec_q_moe spreads (row, kblock) items over the 8 thread groups,
    // so pick rows_per_block to fill them (e.g. the down K=512 -> rpb=4).
    const int blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;
    int rpb = 2;
    if (blocks_per_row_x > 0 && blocks_per_row_x < 8) {
        rpb = std::min((8 + blocks_per_row_x - 1) / blocks_per_row_x, 8);
    }
    // mul_mat_vec_q_moe is only instantiated for RPB 2/4/8, and nblocks_rows below must be sized with
    // the value the kernel actually launches with.  ceil(8/blocks_per_row_x) is 3 for
    // blocks_per_row_x == 3 (k == 3*qk), which armed the grid for RPB 3 and then fell through the
    // switch to the RPB 2 default: only the first 2/3 of the rows were computed and the rest of the
    // output was left unwritten (test-backend-ops MUL_MAT_ID, m=64/n=16/k=96, ERR ~0.5).  Snap to a
    // supported value before sizing the grid.
    if (rpb != 4 && rpb != 8) {
        rpb = 2;
    }
    // RDNA4: a short-K expert GEMM (fewer than 8 K-blocks per row, e.g. the Flash-Next down projection split under
    // -sm tensor, K = 320) gives each lane at most one dot product at 2 rows per block, so the warps are too short
    // to stream: 8 rows per block measured q2_0 43.0 -> 29.8 us per 4-token verify call (gfx1201, 16/32 rows were
    // slower again: one full-warp reduction per row), same greedy output.  GGML_CUDA_MOE_RPB_SHORT=0 restores the
    // ceil(8 / K-blocks) rule; 2/4/8 force a value.
    if (ncols_x < 1024) {
        static const int rpb_env = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_SHORT"); return e ? atoi(e) : -1; }();
        if (rpb_env == 2 || rpb_env == 4 || rpb_env == 8 || rpb_env == 16) {
            rpb = rpb_env;
        } else if (rpb_env != 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
            rpb = 16;
        }
    } else if constexpr (ggml_cuda_type_is_tq(type)) {
        static const int rpb_tq_env = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_TQ"); return e ? atoi(e) : -1; }();
        if (rpb_tq_env == 2 || rpb_tq_env == 4 || rpb_tq_env == 8) {
            rpb = rpb_tq_env;
        } else if (rpb_tq_env != 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
            rpb = 4;
        }
    }
    // RDNA3_0, K of 8+ blocks: 4 rows per block while that still leaves >= 32 blocks per multiprocessor (HIP counts WGPs, 48 on a
    // 7900 XTX), so each wave streams twice the rows for the same y load and warp reduction.  gfx1100: Qwen3-30B-A3B gate/up
    // (768 rows x 8 experts) 24.1 -> 19.2 us; Qwen3.6-35B-A3B gate/up (512 rows x 9) stays at 2 (4 measured 15.4 -> 17.3 us).
    // Bit-identical: with blocks_per_row_x % n_groups == 0 every row keeps its K-blocks in the same thread group and order, and
    // the per-row warp reduction does not depend on rows per block.  GGML_CUDA_MOE_RPB_WIDE=0: off.
    static const bool wide_on = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_WIDE"); return e == nullptr || atoi(e) != 0; }();
    const int dev = ggml_cuda_get_device();
    const int n_groups = warp_size / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type, true));
    const int64_t nch = nchannels_dst + (fusion.shared_up != nullptr);
    if (wide_on && rpb == 2 && blocks_per_row_x >= 8 && n_groups > 0 && blocks_per_row_x % n_groups == 0 &&
            GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[dev].cc) &&
            ((int64_t) nrows_x + 3) / 4 * nch >= 32 * (int64_t) ggml_cuda_info().devices[dev].nsm) {
        rpb = 4;
    }
    // The down + weighted reduction fold costs one counter atomic per block: 8 rows per block quarters them.  Bit-identical
    // under the same rule as above, or when n_groups <= 2 (even rows per block keep each row's group assignment).
    if (fusion.red_dst != nullptr && rpb == 2 && n_groups > 0 && (blocks_per_row_x % n_groups == 0 || n_groups <= 2)) {
        rpb = 8;
    }
    const int64_t nblocks_rows = (nrows_x + rpb - 1) / rpb;
    // Upstream's fused shared-expert lane is the last blockIdx.y column.
    dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    if (ggml_cuda_grid_stall_pad(block_nums, block_dims, "mul_mat_vec_q_moe")) {
        block_nums.x++;   // the kernel returns for row0 >= nrows_x
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.x_scale_channel_dst ||
                            fusion.red_dst != nullptr;

    // RDNA2: rows side by side in the kernel's K loop (see mul_mat_vec_q_moe).  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    static const bool rows_abreast_on = [] { const char * e = getenv("GGML_CUDA_MOE_ROWS_ABREAST"); return e == nullptr || atoi(e) != 0; }();
    ggml_cuda_mm_fusion_args_device fusion_k = fusion;
    fusion_k.moe_rows_abreast = rows_abreast_on && GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[dev].cc);

    void *          stage_base = nullptr;
    const int32_t * stage_ids  = nullptr;
    void *          ev_stage   = nullptr;
    const bool      use_stage  = cold_base != nullptr && cold_row_bytes == 0 && fusion.gate == nullptr &&
        moe_cache_stage_cold_begin(dev, ids, (uint32_t) nchannels_dst, ncols_dst, ids_stride,
            cold_base, n_res_cold, cold_channel_bytes, (size_t) stride_channel_x * ts,
            (void *) stream, &stage_base, &stage_ids, &ev_stage);

    const auto launch = [&](auto rpb_c, auto fusion_c, auto pass_c) {
        constexpr int  RPB   = decltype(rpb_c)::value;
        constexpr bool CFUSE = decltype(fusion_c)::value;
        constexpr int  CPASS = decltype(pass_c)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, CFUSE, CPASS>, launch_params,
            vx, vy, ids, fusion_k, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, nchannels_dst,
            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
            cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride,
            stage_base, stage_ids);
    };
    const auto launch_rpb = [&](auto rpb_c) {
        if (use_stage) {
            if (has_fusion) {
                launch(rpb_c, std::true_type{},  std::integral_constant<int, 1>{});
                if (ev_stage != nullptr) {
                    (void) cudaStreamWaitEvent(stream, (cudaEvent_t) ev_stage, 0);
                }
                launch(rpb_c, std::true_type{},  std::integral_constant<int, 2>{});
            } else {
                launch(rpb_c, std::false_type{}, std::integral_constant<int, 1>{});
                if (ev_stage != nullptr) {
                    (void) cudaStreamWaitEvent(stream, (cudaEvent_t) ev_stage, 0);
                }
                launch(rpb_c, std::false_type{}, std::integral_constant<int, 2>{});
            }
        } else {
            if (has_fusion) {
                launch(rpb_c, std::true_type{},  std::integral_constant<int, 0>{});
            } else {
                launch(rpb_c, std::false_type{}, std::integral_constant<int, 0>{});
            }
        }
    };
    // Verify-batch expert deduplication (T = 2..8, unfused, non-staged): reads each distinct expert once
    static const bool verify_grouped_on = [] {
        const char * e = getenv("GGML_CUDA_MOE_VERIFY_GROUPED");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool verify_grouped_v2_on = [] {
        const char * e = getenv("GGML_CUDA_MOE_VERIFY_GROUPED_V2");
        return e == nullptr || atoi(e) != 0;
    }();
    const bool v2_fusion_ok = fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                              fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                              !fusion.x_scale_channel_dst && fusion.shared_up == nullptr &&
                              fusion.red_dst == nullptr;
    const bool use_v2 = verify_grouped_v2_on &&
                        (type == GGML_TYPE_TQK6 || type == GGML_TYPE_TQK7) &&
                        warp_size == 32 && !use_stage && v2_fusion_ok &&
                        ncols_dst > 1 && ncols_dst <= 4 &&
                        nchannels_dst * ncols_dst <= 256 && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES;
    if (use_v2 || (verify_grouped_on && !has_fusion && !use_stage && ncols_dst > 1 && ncols_dst <= 8 &&
            nchannels_dst * ncols_dst <= 256 && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES)) {
#if defined(GGML_USE_HIP)
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        const bool capturing = (hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone);
#else
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
#endif
        moe_verify_plan_buf_t * pb = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_verify_plan_mu);
            moe_verify_plan_buf_t & b = g_verify_plan[dev];
            if (!b.failed && b.d_expert == nullptr && !capturing) {
                if (cudaMalloc((void **) &b.d_expert, 256 * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc((void **) &b.d_offset, 256 * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc((void **) &b.d_count,  256 * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc((void **) &b.d_pairs,  256 * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc((void **) &b.d_ngrp,   sizeof(int32_t))       != cudaSuccess) {
                    (void) cudaGetLastError();
                    b.failed = true;
                }
            }
            if (!b.failed && b.d_expert != nullptr) {
                pb = &b;
            }
        }
        if (pb != nullptr) {
            moe_verify_dedup_plan_kernel<<<1, 32, 0, stream>>>(
                ids, (uint32_t) nchannels_dst, ncols_dst, ids_stride,
                pb->d_expert, pb->d_offset, pb->d_count, pb->d_pairs, pb->d_ngrp);
#if defined(GGML_CUDA_TQ_SHARED_LUT) && !defined(GGML_CUDA_TQ_F32_DOT)
            if constexpr (type == GGML_TYPE_TQK6 || type == GGML_TYPE_TQK7) {
                if (use_v2) {
                    constexpr int v2_rpb = 2;
                    const uint32_t v2_nblocks_rows = (uint32_t) ((nrows_x + v2_rpb - 1) / v2_rpb);
                    const dim3 v2_nums(v2_nblocks_rows, (uint32_t) nchannels_dst * ncols_dst);
                    const dim3 v2_dims(32, 1);
                    const ggml_cuda_kernel_launch_params v2_params(v2_nums, v2_dims, 0, stream);
                    if (fusion.gate != nullptr) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped_v2<type, v2_rpb, true>, v2_params,
                            vx, fusion.gate, vy, dst, pb->d_expert, pb->d_offset, pb->d_count, pb->d_pairs, pb->d_ngrp,
                            ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            fusion.glu_op, fusion.glu_limit,
                            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
                            cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped_v2<type, v2_rpb, false>, v2_params,
                            vx, nullptr, vy, dst, pb->d_expert, pb->d_offset, pb->d_count, pb->d_pairs, pb->d_ngrp,
                            ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            fusion.glu_op, fusion.glu_limit,
                            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
                            nullptr, 0u, 0u, 0u);
                    }
                    return;
                }
            }
#endif
            const dim3 g_nums(nblocks_rows, (uint32_t) nchannels_dst * ncols_dst);
            const dim3 g_dims(warp_size, 1);
            const ggml_cuda_kernel_launch_params g_params(g_nums, g_dims, 0, stream);
            const auto launch_grp = [&](auto rpb_c) {
                constexpr int RPB = decltype(rpb_c)::value;
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, RPB>, g_params,
                    vx, vy, dst, pb->d_expert, pb->d_offset, pb->d_count, pb->d_pairs, pb->d_ngrp,
                    ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride);
            };
            switch (rpb) {
                case 2:  launch_grp(std::integral_constant<int, 2>{});  break;
                case 4:  launch_grp(std::integral_constant<int, 4>{});  break;
                case 8:  launch_grp(std::integral_constant<int, 8>{});  break;
                case 16: launch_grp(std::integral_constant<int, 16>{}); break;
                default: launch_grp(std::integral_constant<int, 2>{});  break;
            }
            return;
        }
    }

    switch (rpb) {
        case 2:  launch_rpb(std::integral_constant<int, 2>{});  break;
        case 4:  launch_rpb(std::integral_constant<int, 4>{});  break;
        case 8:  launch_rpb(std::integral_constant<int, 8>{});  break;
        case 16: launch_rpb(std::integral_constant<int, 16>{}); break;
        default: launch_rpb(std::integral_constant<int, 2>{});  break;
    }
}

// The dense dispatch (mmvq.cu) instantiates the surrounding per-type switch, so every
// type it can reach must have its MoE launch specialization available here.
#define GGML_CUDA_MMVQ_MOE_INSTANTIATE(TYPE) \
    template void mul_mat_vec_q_moe_launch<TYPE>( \
        const void *, const void *, const int32_t *, const ggml_cuda_mm_fusion_args_device, float *, \
        const uint32_t, const uint3, const uint32_t, const uint32_t, const uint32_t, const uint32_t, \
        const uint32_t, const uint32_t, const uint32_t, const uint32_t, const uint32_t, const int, \
        const int, cudaStream_t);
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q1_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q8_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_MXFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_NVFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q3_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q6_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_M)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_NL)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ2_T)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQK6)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQK7)
#undef GGML_CUDA_MMVQ_MOE_INSTANTIATE
