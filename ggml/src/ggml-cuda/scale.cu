#include "scale.cuh"
#include "convert.cuh"

#include <cstdlib>

#define MAX_GRIDDIM_X 0x7FFFFFFF

// src and dst may be views: rows are contiguous, dims 1..3 follow the strides (in elements).
template <typename T>
static __global__ void scale_f32(const T * x, T * dst, const float scale, const float bias, const uint32_t k,
                                 const uint3 ne0, const uint3 ne1, const uint3 ne2,
                                 const uint32_t s01, const uint32_t s02, const uint32_t s03,
                                 const uint32_t s1,  const uint32_t s2,  const uint32_t s3) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    ne0); // <i / ne0, i0>
    const uint2 d1 = fast_div_modulo(d0.x, ne1); // <i / (ne0*ne1), i1>
    const uint2 d2 = fast_div_modulo(d1.x, ne2); // <i3, i2>

    const size_t i_src = d0.y + size_t(d1.y)*s01 + size_t(d2.y)*s02 + size_t(d2.x)*s03;
    const size_t i_dst = d0.y + size_t(d1.y)*s1  + size_t(d2.y)*s2  + size_t(d2.x)*s3;

    dst[i_dst] = ggml_cuda_cast<T>(scale * ggml_cuda_cast<float>(x[i_src]) + bias);
}

template <typename T>
static void scale_f32_cuda(const T * x, T * dst, const float scale, const float bias, const ggml_tensor * src0, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t k  = ggml_nelements(src0);
    const size_t  ts = sizeof(T);
    GGML_ASSERT(k <= std::numeric_limits<uint32_t>::max());

    const uint3 ne0 = init_fastdiv_values(src0->ne[0]);
    const uint3 ne1 = init_fastdiv_values(src0->ne[1]);
    const uint3 ne2 = init_fastdiv_values(src0->ne[2]);

    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(scale_f32<T>, launch_params, x, dst, scale, bias, (uint32_t) k, ne0, ne1, ne2,
        src0->nb[1]/ts, src0->nb[2]/ts, src0->nb[3]/ts,
        t->nb[1]/ts,    t->nb[2]/ts,    t->nb[3]/ts);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (src0->type == GGML_TYPE_BF16) {
        scale_f32_cuda((const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data, scale, bias, src0, dst, stream);
    } else {
        scale_f32_cuda((const float *) src0->data, (float *) dst->data, scale, bias, src0, dst, stream);
    }
}

template <bool scale_first>
static __global__ void scale_mul_f32_flat(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const float scale, const float bias, const uint32_t k) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    if constexpr (scale_first) {
        const float s = scale * x[i] + bias;
        dst[i] = __fmul_rn(s, y[i]);
    } else {
        const float p = __fmul_rn(x[i], y[i]);
        dst[i] = scale * p + bias;
    }
}

template <bool scale_first, bool bcast_x>
static __global__ void scale_mul_f32_bcast(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const float scale, const float bias, const uint32_t k,
        const uint3 ne0, const uint3 ne1, const uint3 ne2,
        const uint3 nb0, const uint3 nb1, const uint3 nb2, const uint3 nb3,
        const uint32_t sb1, const uint32_t sb2, const uint32_t sb3) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    ne0);
    const uint2 d1 = fast_div_modulo(d0.x, ne1);
    const uint2 d2 = fast_div_modulo(d1.x, ne2);

    const size_t i_bcast = fastmodulo(d0.y, nb0)
                         + size_t(fastmodulo(d1.y, nb1)) * sb1
                         + size_t(fastmodulo(d2.y, nb2)) * sb2
                         + size_t(fastmodulo(d2.x, nb3)) * sb3;

    const float vx = bcast_x ? x[i_bcast] : x[i];
    const float vy = bcast_x ? y[i]       : y[i_bcast];

    if constexpr (scale_first) {
        const float s = scale * vx + bias;
        dst[i] = __fmul_rn(s, vy);
    } else {
        const float p = __fmul_rn(vx, vy);
        dst[i] = scale * p + bias;
    }
}

static bool scale_mul_fuse_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_MOE_FUSE_SCALE_MUL");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool scale_mul_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

int ggml_cuda_scale_mul_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!scale_mul_fuse_enabled() || i + 1 >= cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor * n0 = cgraph->nodes[i];
    ggml_tensor * n1 = cgraph->nodes[i + 1];

    bool scale_first = false;
    bool bcast_x     = false;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * y = nullptr;
    const ggml_tensor * scale_node = nullptr;

    if (n0->op == GGML_OP_SCALE && n1->op == GGML_OP_MUL) {
        const enum ggml_op ops[2] = { GGML_OP_SCALE, GGML_OP_MUL };
        if (!ggml_can_fuse(cgraph, i, ops, 2)) {
            return 0;
        }
        scale_first = true;
        scale_node  = n0;
        if (n1->src[0] == n0) {
            x = n0->src[0];
            y = n1->src[1];
            bcast_x = false;
        } else if (n1->src[1] == n0) {
            x = n0->src[0];
            y = n1->src[0];
            bcast_x = !ggml_are_same_shape(x, y);
        } else {
            return 0;
        }
    } else if (n0->op == GGML_OP_MUL && n1->op == GGML_OP_SCALE && n1->src[0] == n0) {
        const enum ggml_op ops[2] = { GGML_OP_MUL, GGML_OP_SCALE };
        if (!ggml_can_fuse(cgraph, i, ops, 2)) {
            return 0;
        }
        scale_first = false;
        scale_node  = n1;
        x = n0->src[0];
        y = n0->src[1];
        bcast_x = false;
    } else {
        return 0;
    }

    ggml_tensor * dst = n1;
    if (x == n0 || y == n0) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        n0->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(y) || !ggml_is_contiguous(dst)) {
        return 0;
    }

    const int64_t k = ggml_nelements(dst);
    if (k <= 0 || k > std::numeric_limits<uint32_t>::max()) {
        return 0;
    }

    const bool same_shape = ggml_are_same_shape(x, dst) && ggml_are_same_shape(y, dst);
    const ggml_tensor * full_src  = bcast_x ? y : x;
    const ggml_tensor * bcast_src = bcast_x ? x : y;
    if (!ggml_are_same_shape(full_src, dst)) {
        return 0;
    }
    if (!same_shape && !ggml_can_repeat(bcast_src, dst)) {
        return 0;
    }

    // In-place overwrite is safe only on exact same-pointer full-shape operands.
    if (scale_mul_overlap(dst, full_src) && dst->data != full_src->data) {
        return 0;
    }
    if (same_shape) {
        if (scale_mul_overlap(dst, bcast_src) && dst->data != bcast_src->data) {
            return 0;
        }
    } else {
        if (scale_mul_overlap(dst, bcast_src)) {
            return 0;
        }
    }

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scale_node->op_params + 1, sizeof(float));

    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, ctx.stream());

    if (same_shape) {
        if (scale_first) {
            ggml_cuda_kernel_launch(scale_mul_f32_flat<true>, launch_params,
                (const float *) x->data, (const float *) y->data, (float *) dst->data, scale, bias, (uint32_t) k);
        } else {
            ggml_cuda_kernel_launch(scale_mul_f32_flat<false>, launch_params,
                (const float *) x->data, (const float *) y->data, (float *) dst->data, scale, bias, (uint32_t) k);
        }
        return 1;
    }

    const uint3 ne0 = init_fastdiv_values(dst->ne[0]);
    const uint3 ne1 = init_fastdiv_values(dst->ne[1]);
    const uint3 ne2 = init_fastdiv_values(dst->ne[2]);
    const uint3 nb0 = init_fastdiv_values(bcast_src->ne[0]);
    const uint3 nb1 = init_fastdiv_values(bcast_src->ne[1]);
    const uint3 nb2 = init_fastdiv_values(bcast_src->ne[2]);
    const uint3 nb3 = init_fastdiv_values(bcast_src->ne[3]);
    const uint32_t sb1 = (uint32_t) (bcast_src->nb[1] / sizeof(float));
    const uint32_t sb2 = (uint32_t) (bcast_src->nb[2] / sizeof(float));
    const uint32_t sb3 = (uint32_t) (bcast_src->nb[3] / sizeof(float));

    if (scale_first) {
        if (bcast_x) {
            ggml_cuda_kernel_launch(scale_mul_f32_bcast<true, true>, launch_params,
                (const float *) x->data, (const float *) y->data, (float *) dst->data, scale, bias, (uint32_t) k,
                ne0, ne1, ne2, nb0, nb1, nb2, nb3, sb1, sb2, sb3);
        } else {
            ggml_cuda_kernel_launch(scale_mul_f32_bcast<true, false>, launch_params,
                (const float *) x->data, (const float *) y->data, (float *) dst->data, scale, bias, (uint32_t) k,
                ne0, ne1, ne2, nb0, nb1, nb2, nb3, sb1, sb2, sb3);
        }
    } else {
        ggml_cuda_kernel_launch(scale_mul_f32_bcast<false, false>, launch_params,
            (const float *) x->data, (const float *) y->data, (float *) dst->data, scale, bias, (uint32_t) k,
            ne0, ne1, ne2, nb0, nb1, nb2, nb3, sb1, sb2, sb3);
    }
    return 1;
}
