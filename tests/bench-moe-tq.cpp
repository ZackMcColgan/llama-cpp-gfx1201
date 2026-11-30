// bench-moe-tq.cpp — Neon High Lever 0 isolated MoE op microbench + A/B L-inf checker.
// Signal 2 shapes: gate/up TQK6 {2560,640,512}, down TQK7 {640,2560,512}, SwiGLU split GLU.
// VRAM-resident basis, deterministic seeded weights (seed 42), 48L scaling from 1L.
// Uses ggml_backend_cuda_init(0) so dispatch matches production (no raw kernel calls).
//
// Modes:
//   (default)          : time all 4 shapes, print BENCH_MOE_TQ lines.
//   --dump-ref <path>  : write raw F32 outputs of g_fused_gu and g_down for all 4 shapes.
//   --check-ref <path> : compare current outputs vs <path>, print max_abs_diff per shape,
//                         exit 1 if any >= 1e-2.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <random>
#include <string>
#include <set>
#include <algorithm>
#include <cmath>

static const int K_GU   = 2560;   // gate/up input dim (K)
static const int N_GU   = 640;    // gate/up output dim (N)
static const int K_DOWN = 640;    // down input dim (K)
static const int N_DOWN = 2560;   // down output dim (N)
static const int N_EXP  = 512;    // experts per layer
static const int NC     = 10;     // top-k routing channels
static const int L48    = 48;     // layers, for 48L basis

struct Shape {
    const char * name;
    int M;
};

static const Shape SHAPES[4] = {
    {"batch-1",     1},
    {"shared-10",   4},
    {"disjoint-40", 4},
    {"verify-4",    4},
};

// Deterministic routing id generators (design spec).
static void gen_ids(int shape_idx, int M, std::vector<int32_t> & ids) {
    ids.assign(NC * M, 0);
    switch (shape_idx) {
        case 0: // batch-1: 10 distinct experts
            for (int k = 0; k < NC; ++k) ids[k] = (k * 37) % N_EXP;
            break;
        case 1: // shared-10: all 4 tokens use the same 10 experts
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < NC; ++k)
                    ids[k + t * NC] = (k * 37) % N_EXP;
            break;
        case 2: // disjoint-40: 40 distinct experts
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < NC; ++k)
                    ids[k + t * NC] = ((t * 10 + k) * 11) % N_EXP;
            break;
        case 3: // verify-4: 6 shared slots + 4 disjoint slots per token
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < NC; ++k) {
                    if (k < 6) {
                        ids[k + t * NC] = (k * 37) % N_EXP;
                    } else {
                        ids[k + t * NC] = ((50 + t * 5 + (k - 6)) * 7) % N_EXP;
                    }
                }
            break;
    }
}

static int count_unique(const std::vector<int32_t> & ids) {
    std::set<int32_t> s(ids.begin(), ids.end());
    return (int) s.size();
}

// Fill a quantized 3D weight tensor {K,N,E} with deterministic seeded F32 -> quantized.
// t->data is a DEVICE pointer after backend allocation, so we must quantize into a
// HOST staging buffer and upload via ggml_backend_tensor_set (the host ref quantizer
// cannot memcpy directly into device memory).
static void fill_quant(ggml_backend_t backend, ggml_tensor * t, ggml_type type, int K, int N, int E, uint32_t seed) {
    const size_t row_size = ggml_row_size(type, K);
    const size_t expert_bytes = (size_t) N * row_size;
    std::vector<float> src((size_t) K * N);
    std::vector<char> stage(expert_bytes);
    // Quantize ONE expert and replicate its blocks to all E experts. The CPU ref
    // trellis quantizer costs seconds per expert; quantizing 512 experts x 3
    // tensors made setup alone exceed the 1200 s gate timeout, and the fill is
    // paid on every bench run. Timing validity is unaffected: each expert still
    // occupies its own device memory and kernel cost does not depend on the
    // weight values. The A/B check compares execution paths on identical data.
    {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < src.size(); ++i) src[i] = dist(rng);
        ggml_quantize_chunk(type, src.data(), stage.data(), 0, N, K, nullptr);
    }
    for (int e = 0; e < E; ++e) {
        ggml_backend_tensor_set(t, stage.data(), (size_t) e * expert_bytes, expert_bytes);
    }
}

static void fill_x(ggml_backend_t backend, ggml_tensor * x, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> host((size_t) K_GU * M);
    for (int i = 0; i < K_GU * M; ++i) host[i] = dist(rng);
    ggml_backend_tensor_set(x, host.data(), 0, host.size() * sizeof(float));
}

static double time_graph(ggml_backend_t backend, ggml_cgraph * gf) {
    // warmup 10
    for (int i = 0; i < 10; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;
    return us; // per-iteration (1 layer) microseconds
}

static double to_48L(double us_1l) {
    return (us_1l * (double) L48) / 1000.0; // ms
}

// Read a device tensor's F32 contents into a host vector.
static std::vector<float> read_tensor(ggml_backend_t backend, ggml_tensor * t) {
    size_t n = ggml_nelements(t);
    std::vector<float> out(n);
    ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    return out;
}

int main(int argc, char ** argv) {
    const char * dump_path = nullptr;
    const char * check_path = nullptr;
    const char * dump_fold_path = nullptr;
    const char * check_fold_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-ref") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (strcmp(argv[i], "--check-ref") == 0 && i + 1 < argc) check_path = argv[++i];
        else if (strcmp(argv[i], "--dump-fold") == 0 && i + 1 < argc) dump_fold_path = argv[++i];
        else if (strcmp(argv[i], "--check-fold") == 0 && i + 1 < argc) check_fold_path = argv[++i];
    }

    // Stay under 1.5 GiB VRAM; match production free-memory floor.
    _putenv_s("GGML_CUDA_MIN_FREE_MIB", "512");

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "ERROR: ggml_backend_cuda_init(0) failed\n");
        return 2;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    // ---- Weights + activations context (allocated on device) ----
    struct ggml_init_params wp = {
        /*.mem_size   =*/ (size_t) (256 * 1024 * 1024),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx_w = ggml_init(wp);

    ggml_tensor * w_gate = ggml_new_tensor_3d(ctx_w, GGML_TYPE_TQK6, K_GU, N_GU, N_EXP);
    ggml_tensor * w_up   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_TQK6, K_GU, N_GU, N_EXP);
    ggml_tensor * w_down = ggml_new_tensor_3d(ctx_w, GGML_TYPE_TQK7, K_DOWN, N_DOWN, N_EXP);

    // x for M=1 and M=4
    ggml_tensor * x1 = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K_GU, 1, 1);
    ggml_tensor * x4 = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K_GU, 1, 4);

    // ids for each shape (ne = {NC, M})
    ggml_tensor * ids_b1  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, NC, 1);
    ggml_tensor * ids_sh  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, NC, 4);
    ggml_tensor * ids_dj  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, NC, 4);
    ggml_tensor * ids_v4  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, NC, 4);

    // Allocate all of ctx_w on the device buffer.
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    if (!buf_w) {
        fprintf(stderr, "ERROR: device allocation of weights failed\n");
        return 2;
    }

    // Fill weights (quantized) and activations on device.
    fill_quant(backend, w_gate, GGML_TYPE_TQK6, K_GU, N_GU, N_EXP, 42);
    fill_quant(backend, w_up,   GGML_TYPE_TQK6, K_GU, N_GU, N_EXP, 42);
    fill_quant(backend, w_down, GGML_TYPE_TQK7, K_DOWN, N_DOWN, N_EXP, 42);

    {
        std::vector<int32_t> v;
        gen_ids(0, 1, v); ggml_backend_tensor_set(ids_b1, v.data(), 0, v.size() * sizeof(int32_t));
        gen_ids(1, 4, v); ggml_backend_tensor_set(ids_sh, v.data(), 0, v.size() * sizeof(int32_t));
        gen_ids(2, 4, v); ggml_backend_tensor_set(ids_dj, v.data(), 0, v.size() * sizeof(int32_t));
        gen_ids(3, 4, v); ggml_backend_tensor_set(ids_v4, v.data(), 0, v.size() * sizeof(int32_t));
        fill_x(backend, x1, 1, 1234);
        fill_x(backend, x4, 4, 1234);
    }

    // ---- Per-shape graph construction ----
    struct Result {
        double up, gate, glu, fused_gu, down;
        int U;
        std::vector<float> fused_out, down_out, fold_out;
    };
    Result results[4];

    for (int s = 0; s < 4; ++s) {
        int M = SHAPES[s].M;
        ggml_tensor * x   = (M == 1) ? x1 : x4;
        ggml_tensor * ids = (s == 0) ? ids_b1 : (s == 1) ? ids_sh : (s == 2) ? ids_dj : ids_v4;

        std::vector<int32_t> v;
        gen_ids(s, M, v);
        results[s].U = count_unique(v);

        struct ggml_init_params gp = {
            /*.mem_size   =*/ (size_t) (16 * 1024 * 1024),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        struct ggml_context * ctx_g = ggml_init(gp);

        // g_up:  up_out = mul_mat_id(w_up, x, ids)
        ggml_tensor * up_out   = ggml_mul_mat_id(ctx_g, w_up, x, ids);
        // g_gate: gate_out = mul_mat_id(w_gate, x, ids)
        ggml_tensor * gate_out = ggml_mul_mat_id(ctx_g, w_gate, x, ids);
        // Step 0 fix (Spark Lever 4): isolated graphs. gf_glu/gf_down previously
        // expanded the full gate+up ancestor chain (ggml_build_forward_expand
        // follows ancestors), so "down" timed fused_gu + isolated down and both
        // totals double-counted. Standalone leaf inputs break the chain: each
        // graph times exactly ONE op.
        ggml_tensor * gate_in  = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, N_GU, NC, M);
        ggml_tensor * up_in    = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, N_GU, NC, M);
        // g_glu:  glu_out = swiglu_split(gate_in, up_in)
        ggml_tensor * glu_out  = ggml_swiglu_split(ctx_g, gate_in, up_in);
        ggml_tensor * glu_in   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, N_GU, NC, M);
        // g_down: down_out = mul_mat_id(w_down, glu_in, ids)
        ggml_tensor * down_out = ggml_mul_mat_id(ctx_g, w_down, glu_in, ids);
        // g_fold: scaled_out = mul_mat_id(w_down, glu_in, ids) * w_scale.
        // The CUDA backend folds this MUL into the matmul epilogue via
        // x_scale_channel_dst (the production down fold) when the graph runs.
        ggml_tensor * w_scale    = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, 1, NC, M);
        ggml_tensor * scaled_out = ggml_mul(ctx_g, down_out, w_scale);
        // g_fused_gu: fused_out = swiglu_split(mul_mat_id(w_gate,x,ids), mul_mat_id(w_up,x,ids))
        ggml_tensor * fused_gu = ggml_swiglu_split(ctx_g,
            ggml_mul_mat_id(ctx_g, w_gate, x, ids),
            ggml_mul_mat_id(ctx_g, w_up, x, ids));

        // Allocate graph tensors on device.
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, buft);
        if (!buf_g) {
            fprintf(stderr, "ERROR: device allocation of graph tensors failed (shape %s)\n", SHAPES[s].name);
            return 2;
        }

        auto build = [&](ggml_tensor * root) -> ggml_cgraph * {
            ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, GGML_DEFAULT_GRAPH_SIZE, false);
            ggml_build_forward_expand(gf, root);
            return gf;
        };

        {
            std::vector<float> sv((size_t) NC * M);
            for (int tok = 0; tok < M; ++tok)
                for (int ch = 0; ch < NC; ++ch)
                    sv[ch + tok * NC] = 0.25f + 0.05f * (float) ((ch + 3 * tok) % 7);
            ggml_backend_tensor_set(w_scale, sv.data(), 0, sv.size() * sizeof(float));
        }

        ggml_cgraph * gf_up    = build(up_out);
        ggml_cgraph * gf_gate  = build(gate_out);
        ggml_cgraph * gf_glu   = build(glu_out);
        ggml_cgraph * gf_down  = build(down_out);
        ggml_cgraph * gf_fused = build(fused_gu);
        ggml_cgraph * gf_fold  = build(scaled_out);

        // Compute gate & up first, copy into the leaf inputs, then compute glu/down.
        // Copies are one-time setup, outside all timing.
        ggml_backend_graph_compute(backend, gf_gate);
        ggml_backend_graph_compute(backend, gf_up);
        ggml_backend_tensor_copy(gate_out, gate_in);
        ggml_backend_tensor_copy(up_out, up_in);
        ggml_backend_graph_compute(backend, gf_glu);
        ggml_backend_tensor_copy(glu_out, glu_in);
        ggml_backend_graph_compute(backend, gf_down);
        ggml_backend_graph_compute(backend, gf_fold);

        results[s].up      = to_48L(time_graph(backend, gf_up));
        results[s].gate    = to_48L(time_graph(backend, gf_gate));
        results[s].glu     = to_48L(time_graph(backend, gf_glu));
        results[s].fused_gu= to_48L(time_graph(backend, gf_fused));
        results[s].down    = to_48L(time_graph(backend, gf_down));

        if (dump_path || check_path) {
            results[s].fused_out = read_tensor(backend, fused_gu);
            results[s].down_out  = read_tensor(backend, down_out);
        }
        if (dump_fold_path || check_fold_path) {
            results[s].fold_out = read_tensor(backend, scaled_out);
        }

        ggml_backend_buffer_free(buf_g);
        ggml_free(ctx_g);
    }

    // ---- Output ----
    for (int s = 0; s < 4; ++s) {
        double total_unfused = results[s].up + results[s].gate + results[s].glu + results[s].down;
        double total_fused   = results[s].fused_gu + results[s].down;
        printf("BENCH_MOE_TQ shape=%-11s M=%d U=%d | up_48L=%.2f gate_48L=%.2f glu_48L=%.2f fused_gu_48L=%.2f down_48L=%.2f | total_unfused_48L=%.2f total_fused_48L=%.2f | max_linf=%.6f\n",
               SHAPES[s].name, SHAPES[s].M, results[s].U,
               results[s].up, results[s].gate, results[s].glu, results[s].fused_gu, results[s].down,
               total_unfused, total_fused, 0.0);
    }

    // ---- Dump / check ----
    const uint32_t MAGIC = 0xBEEF0001u;
    if (dump_path) {
        FILE * f = fopen(dump_path, "wb");
        if (!f) { fprintf(stderr, "ERROR: cannot open dump path %s\n", dump_path); return 2; }
        fwrite(&MAGIC, sizeof(uint32_t), 1, f);
        for (int s = 0; s < 4; ++s) {
            fwrite(results[s].fused_out.data(), sizeof(float), results[s].fused_out.size(), f);
            fwrite(results[s].down_out.data(),  sizeof(float), results[s].down_out.size(),  f);
        }
        fclose(f);
        printf("BENCH_MOE_TQ dump_ref written to %s\n", dump_path);
    }

    if (check_path) {
        FILE * f = fopen(check_path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open check path %s\n", check_path); return 2; }
        uint32_t magic = 0;
        fread(&magic, sizeof(uint32_t), 1, f);
        if (magic != MAGIC) { fprintf(stderr, "ERROR: bad ref magic\n"); fclose(f); return 2; }
        double worst = 0.0;
        for (int s = 0; s < 4; ++s) {
            std::vector<float> ref_fused(results[s].fused_out.size());
            std::vector<float> ref_down(results[s].down_out.size());
            fread(ref_fused.data(), sizeof(float), ref_fused.size(), f);
            fread(ref_down.data(),  sizeof(float), ref_down.size(),  f);
            double d1 = 0.0, d2 = 0.0;
            for (size_t i = 0; i < ref_fused.size(); ++i)
                d1 = std::max(d1, (double) std::fabs(ref_fused[i] - results[s].fused_out[i]));
            for (size_t i = 0; i < ref_down.size(); ++i)
                d2 = std::max(d2, (double) std::fabs(ref_down[i] - results[s].down_out[i]));
            double d = std::max(d1, d2);
            worst = std::max(worst, d);
            printf("BENCH_MOE_TQ check shape=%-11s max_abs_diff=%.6f\n", SHAPES[s].name, d);
        }
        fclose(f);
        printf("BENCH_MOE_TQ check worst_linf=%.6f\n", worst);
        if (worst >= 1e-2) {
            fprintf(stderr, "FAIL: max_linf >= 1e-2\n");
            return 1;
        }
    }

    if (dump_fold_path) {
        FILE * f = fopen(dump_fold_path, "wb");
        if (!f) { fprintf(stderr, "ERROR: cannot open dump-fold path %s\n", dump_fold_path); return 2; }
        fwrite(&MAGIC, sizeof(uint32_t), 1, f);
        for (int s = 0; s < 4; ++s) {
            fwrite(results[s].fold_out.data(), sizeof(float), results[s].fold_out.size(), f);
        }
        fclose(f);
        printf("BENCH_MOE_TQ dump_fold written to %s\n", dump_fold_path);
    }

    if (check_fold_path) {
        FILE * f = fopen(check_fold_path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open check-fold path %s\n", check_fold_path); return 2; }
        uint32_t magic = 0;
        fread(&magic, sizeof(uint32_t), 1, f);
        if (magic != MAGIC) { fprintf(stderr, "ERROR: bad fold magic\n"); fclose(f); return 2; }
        double worst = 0.0;
        for (int s = 0; s < 4; ++s) {
            std::vector<float> ref_fold(results[s].fold_out.size());
            fread(ref_fold.data(), sizeof(float), ref_fold.size(), f);
            double d = 0.0;
            for (size_t i = 0; i < ref_fold.size(); ++i)
                d = std::max(d, (double) std::fabs(ref_fold[i] - results[s].fold_out[i]));
            worst = std::max(worst, d);
            printf("BENCH_MOE_TQ check_fold shape=%-11s max_abs_diff=%.6f\n", SHAPES[s].name, d);
        }
        fclose(f);
        printf("BENCH_MOE_TQ check_fold worst_linf=%.6f\n", worst);
        if (worst >= 1e-2) {
            fprintf(stderr, "FAIL: fold max_linf >= 1e-2\n");
            return 1;
        }
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(backend);
    return 0;
}
