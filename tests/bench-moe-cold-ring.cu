// bench-moe-cold-ring.cu
//
// M0 Task 05 (F1) — Ring transport & wraparound checksum falsifier.
//
// Standalone microbenchmark (no llama.cpp engine code). It emulates the
// cold-expert streaming ring from the final design:
//   * 4 pinned host slots x 64 MiB (256 MiB ring).
//   * Each slot carries one layer batch: a 4 KiB header + 60 MiB payload
//     (60 experts x 1 MiB), written by one of 4 CPU worker threads pinned
//     to logical processors 4-7. The producer writes the payload, computes
//     its CRC-32C, writes the header fields, then publishes the slot by
//     storing the sequence number last (release semantics).
//   * A GPU consumer processes slots strictly in order and verifies the
//     CRC-32C of every slot on-device (segmented CRC + GF(2) combine).
//
// Arm A (zero-copy): slot memory is hipHostMalloc'd with coherent/mapped
// flags; the consumer kernel reads the payload directly from host memory
// through the mapped device pointer.
// Arm B (DMA): the slot (header + payload) is staged with hipMemcpyAsync
// into a 64 MiB VRAM buffer; the consumer kernel reads from VRAM.
//
// One "cycle" = one full ring wraparound = 4 slots = 240 MiB of payload.
// The benchmark reports per-arm ms/cycle (mean + p95), effective GB/s and
// CRC error count, plus the hipHostMalloc flags actually granted and the
// pointer attributes of the mapped allocation.
//
// Build: tests/bench-moe-cold-ring-build.bat (hipcc, ROCm toolchain).

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <nmmintrin.h>

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>

namespace {

// ---------------------------------------------------------------- constants
constexpr uint64_t SLOT_SIZE        = 64ull << 20;          // 64 MiB
constexpr int      SLOT_COUNT       = 4;
constexpr uint64_t RING_SIZE        = SLOT_SIZE * SLOT_COUNT; // 256 MiB
constexpr uint64_t HEADER_SIZE      = 4096;
constexpr uint64_t EXPERT_SIZE      = 1ull << 20;           // 1 MiB
constexpr uint32_t EXPERTS_PER_SLOT = 60;
constexpr uint64_t PAYLOAD_SIZE     = EXPERT_SIZE * EXPERTS_PER_SLOT; // 60 MiB
constexpr int      CRC_SEGMENTS     = 3840;                 // per slot
constexpr uint64_t SEG_SIZE         = PAYLOAD_SIZE / CRC_SEGMENTS;    // 16384
constexpr uint32_t CRC32C_POLY      = 0x82F63B78u;          // reflected Castagnoli

static_assert(PAYLOAD_SIZE % CRC_SEGMENTS == 0, "segments must divide payload");
static_assert(HEADER_SIZE + PAYLOAD_SIZE <= SLOT_SIZE, "payload must fit slot");

struct slot_header {
    uint64_t seq;           // publish token: global slot sequence + 1 (0 = empty)
    uint64_t payload_bytes;
    uint32_t crc32c;
    uint32_t expert_count;
    uint64_t fill_index;
    uint64_t reserved[5];
};
static_assert(sizeof(slot_header) <= HEADER_SIZE, "header must fit header page");

struct bench_result {
    uint32_t ok;
    uint32_t computed_crc;
    uint32_t expected_crc;
    uint32_t reserved;
};

// ---------------------------------------------------------------- utilities
#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

using clock_type = std::chrono::steady_clock;
inline double ms_between(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ------------------------------------------------- CRC-32C software reference
uint32_t g_crc_table[256];
void crc_table_init() {
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (CRC32C_POLY ^ (c >> 1)) : (c >> 1);
        g_crc_table[n] = c;
    }
}
uint32_t crc32c_ref(const uint8_t * data, uint64_t len, uint32_t crc = 0) {
    crc = ~crc;
    for (uint64_t i = 0; i < len; i++) crc = g_crc_table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}
// Raw remainder form (no pre/post inversion) used by the combine math:
// crc32c_raw(data) with state seeded by caller; standard CRC of a buffer is
// ~update(~0, data). Segment CRCs below are standard CRCs (init/final XOR),
// matching zlib crc32_combine semantics.
uint32_t crc32c_intrinsic(const uint8_t * data, uint64_t len) {
    uint64_t crc = 0xFFFFFFFFull;
    const uint64_t * p = reinterpret_cast<const uint64_t *>(data);
    uint64_t n = len / 8;
    for (uint64_t i = 0; i < n; i++) crc = _mm_crc32_u64(crc, p[i]);
    const uint8_t * tail = data + n * 8;
    for (uint64_t i = n * 8; i < len; i++) crc = _mm_crc32_u8((uint32_t) crc, tail[i - n * 8]);
    return (uint32_t)(crc ^ 0xFFFFFFFFull);
}

// --------------------------------------- GF(2) CRC combine (zlib algorithm)
constexpr int GF2_DIM = 32;
void gf2_matrix_square(uint32_t * square, const uint32_t * mat);
uint32_t gf2_matrix_times(const uint32_t * mat, uint32_t vec) {
    uint32_t sum = 0;
    int idx = 0;
    while (vec) {
        if (vec & 1) sum ^= mat[idx];
        vec >>= 1;
        idx++;
    }
    return sum;
}
void gf2_matrix_square(uint32_t * square, const uint32_t * mat) {
    for (int n = 0; n < GF2_DIM; n++) square[n] = gf2_matrix_times(mat, mat[n]);
}
// Advance a standard CRC by len zero bytes (zlib crc32_combine_ inner loop).
uint32_t crc32c_advance(uint32_t crc1, uint64_t len2) {
    uint32_t odd[GF2_DIM], even[GF2_DIM];
    odd[0] = CRC32C_POLY;
    uint32_t row = 1;
    for (int n = 1; n < GF2_DIM; n++) { odd[n] = row; row <<= 1; }
    gf2_matrix_square(even, odd);   // two zero bits
    gf2_matrix_square(odd, even);   // four zero bits
    do {
        gf2_matrix_square(even, odd);       // one zero byte
        if (len2 & 1) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);       // two zero bytes
        if (len2 & 1) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1;
}
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    return crc32c_advance(crc1, len2) ^ crc2;
}
// Build a single operator matrix OP with gf2_matrix_times(OP, crc) ==
// crc32c_advance(crc, len), by replaying the advance loop symbolically.
void crc32c_build_advance_op(uint32_t * op, uint64_t len) {
    uint32_t odd[GF2_DIM], even[GF2_DIM], tmp[GF2_DIM];
    for (int n = 0; n < GF2_DIM; n++) op[n] = 1u << n;   // identity
    odd[0] = CRC32C_POLY;
    uint32_t row = 1;
    for (int n = 1; n < GF2_DIM; n++) { odd[n] = row; row <<= 1; }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    uint64_t len2 = len;
    auto compose = [&](const uint32_t * m) {
        for (int n = 0; n < GF2_DIM; n++) tmp[n] = gf2_matrix_times(m, op[n]);
        for (int n = 0; n < GF2_DIM; n++) op[n] = tmp[n];
    };
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1) compose(even);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1) compose(odd);
        len2 >>= 1;
    } while (len2 != 0);
}

// ------------------------------------------------------------ device kernels
// Segment CRC kernel: thread i computes the standard CRC-32C of segment i.
// Segments are seg_bytes long except possibly the last. Reads use uint4
// loads so the access pattern is coalesced-friendly.
__global__ void crc_segment_kernel(const uint8_t * __restrict__ data,
                                   uint64_t total_bytes,
                                   uint64_t seg_bytes,
                                   uint32_t * __restrict__ seg_crcs,
                                   int nseg,
                                   const uint32_t * __restrict__ table) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nseg) return;
    uint64_t start = (uint64_t) i * seg_bytes;
    uint64_t len = total_bytes - start;
    if (len > seg_bytes) len = seg_bytes;
    const uint8_t * p = data + start;
    uint32_t crc = 0xFFFFFFFFu;
    uint64_t n16 = len / 16;
    const uint4 * p4 = reinterpret_cast<const uint4 *>(p);
    for (uint64_t k = 0; k < n16; k++) {
        uint4 v = p4[k];
        const uint32_t words[4] = { v.x, v.y, v.z, v.w };
        for (int w = 0; w < 4; w++) {
            uint32_t word = words[w];
            crc = table[(crc ^ word) & 0xFF] ^ (crc >> 8);
            crc = table[(crc ^ (word >> 8)) & 0xFF] ^ (crc >> 8);
            crc = table[(crc ^ (word >> 16)) & 0xFF] ^ (crc >> 8);
            crc = table[(crc ^ (word >> 24)) & 0xFF] ^ (crc >> 8);
        }
    }
    for (uint64_t k = n16 * 16; k < len; k++) {
        crc = table[(crc ^ p[k]) & 0xFF] ^ (crc >> 8);
    }
    seg_crcs[i] = crc ^ 0xFFFFFFFFu;
}

__device__ uint32_t d_gf2_times(const uint32_t * mat, uint32_t vec) {
    uint32_t sum = 0;
    int idx = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[idx];
        vec >>= 1;
        idx++;
    }
    return sum;
}
__device__ void d_gf2_square(uint32_t * square, const uint32_t * mat) {
    for (int n = 0; n < GF2_DIM; n++) square[n] = d_gf2_times(mat, mat[n]);
}
__device__ uint32_t d_crc_advance_generic(uint32_t crc1, uint64_t len2) {
    uint32_t odd[GF2_DIM], even[GF2_DIM];
    odd[0] = CRC32C_POLY;
    uint32_t row = 1;
    for (int n = 1; n < GF2_DIM; n++) { odd[n] = row; row <<= 1; }
    d_gf2_square(even, odd);
    d_gf2_square(odd, even);
    do {
        d_gf2_square(even, odd);
        if (len2 & 1) crc1 = d_gf2_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        d_gf2_square(odd, even);
        if (len2 & 1) crc1 = d_gf2_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1;
}
// Build the advance-by-seg_bytes operator into op (device memory), once.
__global__ void build_op_kernel(uint32_t * op, uint64_t seg_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t odd[GF2_DIM], even[GF2_DIM], tmp[GF2_DIM];
    for (int n = 0; n < GF2_DIM; n++) op[n] = 1u << n;
    odd[0] = CRC32C_POLY;
    uint32_t row = 1;
    for (int n = 1; n < GF2_DIM; n++) { odd[n] = row; row <<= 1; }
    d_gf2_square(even, odd);
    d_gf2_square(odd, even);
    uint64_t len2 = seg_bytes;
    do {
        d_gf2_square(even, odd);
        if (len2 & 1) {
            for (int n = 0; n < GF2_DIM; n++) tmp[n] = d_gf2_times(even, op[n]);
            for (int n = 0; n < GF2_DIM; n++) op[n] = tmp[n];
        }
        len2 >>= 1;
        if (len2 == 0) break;
        d_gf2_square(odd, even);
        if (len2 & 1) {
            for (int n = 0; n < GF2_DIM; n++) tmp[n] = d_gf2_times(odd, op[n]);
            for (int n = 0; n < GF2_DIM; n++) op[n] = tmp[n];
        }
        len2 >>= 1;
    } while (len2 != 0);
}
// Combine kernel: fold segment CRCs in order, compare against header CRC.
__global__ void crc_combine_kernel(const uint32_t * __restrict__ seg_crcs,
                                   int nseg,
                                   uint64_t total_bytes,
                                   uint64_t seg_bytes,
                                   const uint32_t * __restrict__ op,
                                   const slot_header * __restrict__ hdr,
                                   bench_result * __restrict__ result) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = seg_crcs[0];
    for (int i = 1; i < nseg; i++) {
        uint64_t start = (uint64_t) i * seg_bytes;
        uint64_t len_i = total_bytes - start;
        if (len_i > seg_bytes) len_i = seg_bytes;
        if (len_i == seg_bytes) acc = d_gf2_times(op, acc) ^ seg_crcs[i];
        else                    acc = d_crc_advance_generic(acc, len_i) ^ seg_crcs[i];
    }
    uint32_t expected = hdr->crc32c;
    result->computed_crc = acc;
    result->expected_crc = expected;
    result->ok = (acc == expected) ? 1u : 0u;
}

// ------------------------------------------------------------- shared state
struct shared_state {
    uint8_t * ring_host = nullptr;              // pinned host ring
    std::atomic<int64_t> consumed_fill[SLOT_COUNT]; // last consumed fill per slot
    std::vector<double>   fill_ms;              // per global slot seq
    std::vector<uint64_t> fill_bytes;
};

inline slot_header * header_of(uint8_t * ring, int slot) {
    return reinterpret_cast<slot_header *>(ring + (uint64_t) slot * SLOT_SIZE);
}
inline uint8_t * payload_of(uint8_t * ring, int slot) {
    return ring + (uint64_t) slot * SLOT_SIZE + HEADER_SIZE;
}

// Producer: owns one slot, fills it wraparounds times.
void producer_thread(shared_state * st, int slot, int fills) {
    uint8_t * payload = payload_of(st->ring_host, slot);
    for (int f = 0; f < fills; f++) {
        // Wait until the previous fill of this slot has been consumed.
        while (st->consumed_fill[slot].load(std::memory_order_acquire) < (int64_t) f - 1) {
            std::this_thread::yield();
        }
        uint64_t n = (uint64_t) f * SLOT_COUNT + (uint64_t) slot; // global seq
        auto t0 = clock_type::now();
        // Pass 1: generate the payload with 8 independent xorshift64*
        // streams (no serial dependency chain; streaming stores).
        // Pass 2: CRC-32C with 8 independent intrinsic chains over
        // contiguous eighths, combined with crc32c_combine. (A single
        // fused generate+CRC pass is latency-bound at ~3.4 GB/s/thread
        // and made run 1 producer-bound; the two-pass form is not.)
        uint64_t * buf = reinterpret_cast<uint64_t *>(payload);
        const uint64_t words = PAYLOAD_SIZE / 8;
        {
            uint64_t base_seed = 0x9E3779B97F4A7C15ull ^ (n * 0x2545F4914F6CDD1Dull) ^
                                 ((uint64_t) slot << 32) ^ 0xA0761D6478BD642Full;
            uint64_t s[8];
            for (int k = 0; k < 8; k++) s[k] = (base_seed ^ (0x9E3779B97F4A7C15ull * (uint64_t)(k + 1))) | 1ull;
            for (uint64_t i = 0; i < words; i += 8) {
                for (int k = 0; k < 8; k++) {
                    s[k] ^= s[k] >> 12; s[k] ^= s[k] << 25; s[k] ^= s[k] >> 27;
                    buf[i + k] = s[k] * 0x2545F4914F6CDD1Dull;
                }
            }
        }
        uint32_t crc;
        {
            constexpr int CHAINS = 8;
            const uint64_t chain_words = words / CHAINS;
            uint32_t sub[CHAINS];
            for (int k = 0; k < CHAINS; k++) {
                const uint64_t * p = buf + (uint64_t) k * chain_words;
                uint64_t c = 0xFFFFFFFFull;
                for (uint64_t i = 0; i < chain_words; i++) c = _mm_crc32_u64(c, p[i]);
                sub[k] = (uint32_t)(c ^ 0xFFFFFFFFull);
            }
            crc = sub[0];
            for (int k = 1; k < CHAINS; k++) crc = crc32c_combine(crc, sub[k], chain_words * 8);
        }
        auto t1 = clock_type::now();
        // Publish: fields first, release fence, sequence number last.
        slot_header * hdr = header_of(st->ring_host, slot);
        hdr->payload_bytes = PAYLOAD_SIZE;
        hdr->crc32c = crc;
        hdr->expert_count = EXPERTS_PER_SLOT;
        hdr->fill_index = (uint64_t) f;
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile uint64_t *>(&hdr->seq) = n + 1;
        st->fill_ms[n] = ms_between(t0, t1);
        st->fill_bytes[n] = PAYLOAD_SIZE;
    }
}

// ---------------------------------------------------------------- selftests
bool cpu_selftest() {
    std::vector<uint8_t> buf(1u << 20);
    uint64_t s = 0x123456789abcdef0ull;
    for (auto & b : buf) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b = (uint8_t) s; }
    uint32_t ref = crc32c_ref(buf.data(), buf.size());
    uint32_t intr = crc32c_intrinsic(buf.data(), buf.size());
    if (ref != intr) {
        std::printf("[selftest] FAIL ref=%08x intrinsic=%08x\n", ref, intr);
        return false;
    }
    // Segment + combine over several splits must reproduce the whole CRC.
    const uint64_t splits[][2] = { {65536, 16}, {100000, 11}, {32768, 32}, {1048576, 1} };
    for (auto & sp : splits) {
        uint64_t seg = sp[0];
        int nseg = (int) sp[1];
        uint32_t acc = 0;
        for (int i = 0; i < nseg; i++) {
            uint64_t start = (uint64_t) i * seg;
            uint64_t len = buf.size() - start;
            if (len > seg) len = seg;
            uint32_t c = crc32c_ref(buf.data() + start, len);
            acc = (i == 0) ? c : crc32c_combine(acc, c, len);
        }
        if (acc != ref) {
            std::printf("[selftest] FAIL combine seg=%" PRIu64 " acc=%08x ref=%08x\n", seg, acc, ref);
            return false;
        }
        // Advance-operator fast path must match the generic combine.
        uint32_t op[GF2_DIM];
        crc32c_build_advance_op(op, seg);
        uint32_t acc2 = 0;
        for (int i = 0; i < nseg; i++) {
            uint64_t start = (uint64_t) i * seg;
            uint64_t len = buf.size() - start;
            if (len > seg) len = seg;
            uint32_t c = crc32c_ref(buf.data() + start, len);
            if (i == 0) acc2 = c;
            else if (len == seg) acc2 = gf2_matrix_times(op, acc2) ^ c;
            else acc2 = crc32c_combine(acc2, c, len);
        }
        if (acc2 != ref) {
            std::printf("[selftest] FAIL op-path seg=%" PRIu64 " acc=%08x ref=%08x\n", seg, acc2, ref);
            return false;
        }
    }
    std::printf("[selftest] CPU CRC32C reference/intrinsic/combine/op: PASS\n");
    return true;
}

// ------------------------------------------------------------- arm execution
struct arm_stats {
    bool ran = false;
    double mean_ms = 0, p95_ms = 0, agg_gbps = 0, mean_gbps = 0;
    double gpu_cycle_ms = 0;   // sum of per-slot GPU spans (ev0->ev2) per cycle
    double copy_ms = -1, kernel_ms = -1, fill_ms_mean = 0;
    double producer_bound_frac = 0;
    uint64_t crc_errors = 0;
    uint64_t slots_done = 0;
};

struct gpu_ctx {
    hipStream_t stream = nullptr;
    uint32_t * d_table = nullptr;
    uint32_t * d_seg_crcs = nullptr;
    uint32_t * d_op = nullptr;
    bench_result * h_results = nullptr;  // pinned host, RING_RESULTS entries
    bench_result * d_results = nullptr;  // device pointer for h_results
    uint8_t * d_staging = nullptr;       // VRAM slot (DMA arm)
    static constexpr int RING_RESULTS = 64;
    static constexpr int EV_POOL = 16;
    hipEvent_t ev0[EV_POOL] = {};
    hipEvent_t ev1[EV_POOL] = {};
    hipEvent_t ev2[EV_POOL] = {};
};

bool wait_publish(uint8_t * ring, int slot, uint64_t expect_seq, double timeout_s) {
    volatile uint64_t * seqp = reinterpret_cast<volatile uint64_t *>(&header_of(ring, slot)->seq);
    auto t0 = clock_type::now();
    while (*seqp != expect_seq) {
        if (ms_between(t0, clock_type::now()) > timeout_s * 1000.0) return false;
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

arm_stats run_arm(const char * name, bool dma, uint8_t * ring_host, uint8_t * ring_dev,
                  int wraps, gpu_ctx * g, bool pipeline) {
    arm_stats out;
    const int total_slots = wraps * SLOT_COUNT;
    shared_state st;
    st.ring_host = ring_host;
    for (int i = 0; i < SLOT_COUNT; i++) st.consumed_fill[i].store(-1);
    st.fill_ms.assign(total_slots, 0.0);
    st.fill_bytes.assign(total_slots, 0);

    // Zero the headers so no stale publish token survives.
    for (int s = 0; s < SLOT_COUNT; s++) std::memset(header_of(ring_host, s), 0, sizeof(slot_header));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<std::thread> producers;
    std::vector<HANDLE> handles;
    for (int s = 0; s < SLOT_COUNT; s++) {
        producers.emplace_back(producer_thread, &st, s, wraps);
        HANDLE h = producers.back().native_handle();
        handles.push_back(h);
        DWORD_PTR mask = (DWORD_PTR) 1 << (4 + s);   // logical processors 4..7
        if (SetThreadAffinityMask(h, mask) == 0) {
            std::printf("[%s] WARNING: SetThreadAffinityMask(slot %d, 0x%llx) failed (err %lu)\n",
                        name, s, (unsigned long long) mask, GetLastError());
        }
    }

    std::vector<double> t_done_rel(total_slots, 0.0);
    std::vector<double> copy_ms(total_slots, 0.0), kern_ms(total_slots, 0.0), span_ms(total_slots, 0.0);
    std::vector<double> ready_lag(total_slots, 0.0);
    auto bench_t0 = clock_type::now();
    double prev_done = 0.0;
    uint64_t crc_errors = 0;

    const int threads = 128;
    const int blocks = (CRC_SEGMENTS + threads - 1) / threads;

    auto finish_slot = [&](int n, double done_t) {
        int evi = n % gpu_ctx::EV_POOL;
        float e_copy = 0, e_kern = 0, e_span = 0;
        HIP_CHECK(hipEventElapsedTime(&e_span, g->ev0[evi], g->ev2[evi]));
        if (dma) {
            HIP_CHECK(hipEventElapsedTime(&e_copy, g->ev0[evi], g->ev1[evi]));
            HIP_CHECK(hipEventElapsedTime(&e_kern, g->ev1[evi], g->ev2[evi]));
        } else {
            HIP_CHECK(hipEventElapsedTime(&e_kern, g->ev0[evi], g->ev2[evi]));
        }
        copy_ms[n] = e_copy;
        kern_ms[n] = e_kern;
        span_ms[n] = e_span;
        t_done_rel[n] = done_t;
        bench_result * res = &g->h_results[n % gpu_ctx::RING_RESULTS];
        if (res->ok != 1u) {
            crc_errors++;
            std::printf("[%s] CRC MISMATCH slot seq %d: computed=%08x expected=%08x\n",
                        name, n, res->computed_crc, res->expected_crc);
        }
        st.consumed_fill[n % SLOT_COUNT].store(n / SLOT_COUNT, std::memory_order_release);
    };

    for (int n = 0; n < total_slots; n++) {
        int slot = n % SLOT_COUNT;
        int evi = n % gpu_ctx::EV_POOL;
        if (!wait_publish(ring_host, slot, (uint64_t) n + 1, 120.0)) {
            std::fprintf(stderr, "[%s] TIMEOUT waiting for publish of slot seq %d\n", name, n);
            std::exit(2);
        }
        double ready_t = ms_between(bench_t0, clock_type::now());
        ready_lag[n] = ready_t - prev_done;

        const uint8_t * src_payload_dev;
        const slot_header * hdr_dev;
        if (dma) {
            HIP_CHECK(hipEventRecord(g->ev0[evi], g->stream));
            HIP_CHECK(hipMemcpyAsync(g->d_staging, ring_host + (uint64_t) slot * SLOT_SIZE,
                                     HEADER_SIZE + PAYLOAD_SIZE, hipMemcpyHostToDevice, g->stream));
            HIP_CHECK(hipEventRecord(g->ev1[evi], g->stream));
            src_payload_dev = g->d_staging + HEADER_SIZE;
            hdr_dev = reinterpret_cast<const slot_header *>(g->d_staging);
        } else {
            src_payload_dev = ring_dev + (uint64_t) slot * SLOT_SIZE + HEADER_SIZE;
            hdr_dev = reinterpret_cast<const slot_header *>(ring_dev + (uint64_t) slot * SLOT_SIZE);
            HIP_CHECK(hipEventRecord(g->ev0[evi], g->stream));
        }
        crc_segment_kernel<<<blocks, threads, 0, g->stream>>>(
            src_payload_dev, PAYLOAD_SIZE, SEG_SIZE, g->d_seg_crcs, CRC_SEGMENTS, g->d_table);
        crc_combine_kernel<<<1, 1, 0, g->stream>>>(
            g->d_seg_crcs, CRC_SEGMENTS, PAYLOAD_SIZE, SEG_SIZE, g->d_op, hdr_dev,
            g->d_results + (n % gpu_ctx::RING_RESULTS));
        HIP_CHECK(hipEventRecord(g->ev2[evi], g->stream));

        if (!pipeline) {
            HIP_CHECK(hipStreamSynchronize(g->stream));
            double done_t = ms_between(bench_t0, clock_type::now());
            finish_slot(n, done_t);
            prev_done = done_t;
        } else if (slot == SLOT_COUNT - 1 || n == total_slots - 1) {
            // Pipelined mode: submit the whole wraparound, sync once.
            HIP_CHECK(hipStreamSynchronize(g->stream));
            double done_t = ms_between(bench_t0, clock_type::now());
            int first = n - (n % SLOT_COUNT);
            for (int k = first; k <= n; k++) finish_slot(k, done_t);
            prev_done = done_t;
        }
    }
    for (auto & t : producers) t.join();

    out.ran = true;
    out.crc_errors = crc_errors;
    out.slots_done = total_slots;

    // Per-wraparound durations; wraparound 0 is warmup and excluded.
    std::vector<double> wrap_ms;
    for (int w = 1; w < wraps; w++) {
        double end = t_done_rel[w * SLOT_COUNT + (SLOT_COUNT - 1)];
        double start = t_done_rel[(w - 1) * SLOT_COUNT + (SLOT_COUNT - 1)];
        wrap_ms.push_back(end - start);
    }
    double sum = 0;
    for (double v : wrap_ms) sum += v;
    out.mean_ms = sum / (double) wrap_ms.size();
    std::vector<double> sorted = wrap_ms;
    std::sort(sorted.begin(), sorted.end());
    out.p95_ms = sorted[(size_t) std::ceil(0.95 * (double) sorted.size()) - 1];
    const double bytes_per_wrap = (double) (PAYLOAD_SIZE * SLOT_COUNT);
    out.mean_gbps = (bytes_per_wrap / 1e9) / (out.mean_ms / 1000.0);
    double steady_bytes = bytes_per_wrap * (double) (wraps - 1);
    double steady_ms = t_done_rel[total_slots - 1] - t_done_rel[SLOT_COUNT - 1];
    out.agg_gbps = (steady_bytes / 1e9) / (steady_ms / 1000.0);

    double csum = 0, ksum = 0, fsum = 0;
    int steady_slots = total_slots - SLOT_COUNT;
    for (int n = SLOT_COUNT; n < total_slots; n++) {
        csum += copy_ms[n];
        ksum += kern_ms[n];
        fsum += st.fill_ms[n];
    }
    // GPU transport time per cycle: sum of the 4 slots' GPU spans
    // (copy + verify kernels) within each steady-state wraparound.
    double gsum = 0;
    for (int w = 1; w < wraps; w++) {
        double cyc = 0;
        for (int sIdx = 0; sIdx < SLOT_COUNT; sIdx++) cyc += span_ms[w * SLOT_COUNT + sIdx];
        gsum += cyc;
    }
    out.gpu_cycle_ms = gsum / (double) (wraps - 1);
    out.copy_ms = dma ? csum / steady_slots : -1.0;
    out.kernel_ms = ksum / steady_slots;
    out.fill_ms_mean = fsum / steady_slots;
    int bound = 0;
    for (int n = SLOT_COUNT; n < total_slots; n++) if (ready_lag[n] > 0.05) bound++;
    out.producer_bound_frac = (double) bound / (double) steady_slots;
    return out;
}

void print_arm_report(const char * name, const arm_stats & a) {
    std::printf("[%s] slots_completed=%" PRIu64 " crc_errors=%" PRIu64 "\n",
                name, a.slots_done, a.crc_errors);
    std::printf("[%s] ms_per_cycle mean=%.3f p95=%.3f\n", name, a.mean_ms, a.p95_ms);
    std::printf("[%s] gpu_transport_ms_per_cycle mean=%.3f (sum of per-slot GPU spans)\n", name, a.gpu_cycle_ms);
    std::printf("[%s] effective_gbps mean_rate=%.2f aggregate=%.2f gpu_span_rate=%.2f\n",
                name, a.mean_gbps, a.agg_gbps,
                (240.0 * 1048576.0 / 1e9) / (a.gpu_cycle_ms / 1000.0));
    if (a.copy_ms >= 0) std::printf("[%s] dma_copy_ms_per_slot mean=%.3f\n", name, a.copy_ms);
    std::printf("[%s] consumer_kernel_ms_per_slot mean=%.3f\n", name, a.kernel_ms);
    std::printf("[%s] producer_fill_ms_per_slot mean=%.3f producer_bound_frac=%.3f\n",
                name, a.fill_ms_mean, a.producer_bound_frac);
}

} // namespace

int main(int argc, char ** argv) {
    crc_table_init();
    int wraps = 120;
    bool do_zc = true, do_dma = true, pipeline = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--wraps") == 0 && i + 1 < argc) wraps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pipeline") == 0) pipeline = true;
        else if (std::strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            const char * a = argv[++i];
            do_zc = std::strcmp(a, "zc") == 0 || std::strcmp(a, "both") == 0;
            do_dma = std::strcmp(a, "dma") == 0 || std::strcmp(a, "both") == 0;
        }
    }
    if (wraps < 8) { std::fprintf(stderr, "wraps must be >= 8\n"); return 2; }

    std::printf("=== bench-moe-cold-ring (M0 Task 05 / F1) ===\n");
    std::printf("ring: %d slots x %" PRIu64 " MiB, payload %" PRIu64 " MiB/slot, wraps=%d, mode=%s\n",
                SLOT_COUNT, SLOT_SIZE >> 20, PAYLOAD_SIZE >> 20, wraps,
                pipeline ? "pipelined (sync per wraparound)" : "per-slot sync");
    char proc[256] = "";
    GetEnvironmentVariableA("PROCESSOR_IDENTIFIER", proc, sizeof(proc));
    char ncpu[16] = "";
    GetEnvironmentVariableA("NUMBER_OF_PROCESSORS", ncpu, sizeof(ncpu));
    std::printf("cpu: %s (logical processors: %s)\n", proc, ncpu);
    std::fflush(stdout);

    if (!cpu_selftest()) return 4;

    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("gpu: %s arch=%s sm_count=%d clock=%.0f MHz mem_clock=%.0f MHz bus=%d bit vram=%.0f MiB integrated=%d can_map_host=%d\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                prop.clockRate / 1000.0, prop.memoryClockRate / 1000.0,
                prop.memoryBusWidth, prop.totalGlobalMem / 1048576.0,
                prop.integrated, prop.canMapHostMemory);
    char pci[64] = "";
    hipDeviceGetPCIBusId(pci, sizeof(pci), 0);
    std::printf("gpu_pci_bus_id: %s\n", pci);

    gpu_ctx g;
    HIP_CHECK(hipStreamCreateWithFlags(&g.stream, hipStreamNonBlocking));
    for (int i = 0; i < gpu_ctx::EV_POOL; i++) {
        HIP_CHECK(hipEventCreate(&g.ev0[i]));
        HIP_CHECK(hipEventCreate(&g.ev1[i]));
        HIP_CHECK(hipEventCreate(&g.ev2[i]));
    }
    HIP_CHECK(hipMalloc(&g.d_table, sizeof(g_crc_table)));
    HIP_CHECK(hipMemcpy(g.d_table, g_crc_table, sizeof(g_crc_table), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&g.d_seg_crcs, CRC_SEGMENTS * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&g.d_op, GF2_DIM * sizeof(uint32_t)));
    build_op_kernel<<<1, 1, 0, g.stream>>>(g.d_op, SEG_SIZE);
    HIP_CHECK(hipStreamSynchronize(g.stream));
    HIP_CHECK(hipHostMalloc(&g.h_results, sizeof(bench_result) * gpu_ctx::RING_RESULTS, hipHostMallocDefault));
    std::memset(g.h_results, 0, sizeof(bench_result) * gpu_ctx::RING_RESULTS);
    {
        void * tmp = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&tmp, g.h_results, 0));
        g.d_results = reinterpret_cast<bench_result *>(tmp);
    }
    HIP_CHECK(hipMalloc(&g.d_staging, SLOT_SIZE));

    // ---- GPU validation: segment+combine on device must match CPU reference.
    {
        const uint64_t vbytes = 4ull << 20;
        std::vector<uint8_t> vbuf(vbytes);
        uint64_t s = 0xdeadbeefcafef00dull;
        for (auto & b : vbuf) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b = (uint8_t) s; }
        uint32_t ref = crc32c_ref(vbuf.data(), vbytes);
        uint8_t * d_vbuf = nullptr;
        HIP_CHECK(hipMalloc(&d_vbuf, vbytes));
        HIP_CHECK(hipMemcpy(d_vbuf, vbuf.data(), vbytes, hipMemcpyHostToDevice));
        // Fake a header in VRAM holding the expected CRC.
        slot_header * d_hdr = nullptr;
        HIP_CHECK(hipMalloc(&d_hdr, sizeof(slot_header)));
        slot_header hh{};
        hh.crc32c = ref;
        HIP_CHECK(hipMemcpy(d_hdr, &hh, sizeof(hh), hipMemcpyHostToDevice));
        const int vseg = 64;
        const uint64_t vseg_bytes = vbytes / vseg;
        crc_segment_kernel<<<(vseg + 127) / 128, 128, 0, g.stream>>>(
            d_vbuf, vbytes, vseg_bytes, g.d_seg_crcs, vseg, g.d_table);
        // d_op is segment-length specific: build it for the validation
        // segment size before combining.
        build_op_kernel<<<1, 1, 0, g.stream>>>(g.d_op, vseg_bytes);
        crc_combine_kernel<<<1, 1, 0, g.stream>>>(
            g.d_seg_crcs, vseg, vbytes, vseg_bytes, g.d_op, d_hdr, g.d_results);
        HIP_CHECK(hipStreamSynchronize(g.stream));
        if (g.h_results[0].ok != 1u) {
            std::printf("[validation] FAIL gpu combined=%08x expected=%08x\n",
                        g.h_results[0].computed_crc, g.h_results[0].expected_crc);
            return 4;
        }
        std::printf("[validation] GPU segment+combine CRC matches CPU reference (%08x): PASS\n", ref);
        // Restore the production operator for SEG_SIZE.
        build_op_kernel<<<1, 1, 0, g.stream>>>(g.d_op, SEG_SIZE);
        HIP_CHECK(hipStreamSynchronize(g.stream));
        HIP_CHECK(hipFree(d_vbuf));
        HIP_CHECK(hipFree(d_hdr));
    }

    bool any_crc_error = false;

    // ------------------------------------------------------------- Arm A: ZC
    if (do_zc) {
        const unsigned flag_sets[] = {
            hipHostMallocCoherent | hipHostMallocMapped,
            hipHostMallocMapped,
            hipHostMallocWriteCombined | hipHostMallocMapped,
            hipHostMallocDefault,
        };
        const char * flag_names[] = {
            "hipHostMallocCoherent|hipHostMallocMapped",
            "hipHostMallocMapped",
            "hipHostMallocWriteCombined|hipHostMallocMapped",
            "hipHostMallocDefault",
        };
        uint8_t * ring = nullptr;
        int used = -1;
        for (int i = 0; i < 4; i++) {
            hipError_t e = hipHostMalloc(&ring, RING_SIZE, flag_sets[i]);
            std::printf("[zc] hipHostMalloc flags=%s (0x%x) -> %s\n",
                        flag_names[i], flag_sets[i], hipGetErrorString(e));
            if (e == hipSuccess) { used = i; break; }
            ring = nullptr;
        }
        if (!ring) { std::fprintf(stderr, "[zc] all hipHostMalloc attempts failed\n"); return 2; }
        void * ring_dev_v = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&ring_dev_v, ring, 0));
        uint8_t * ring_dev = reinterpret_cast<uint8_t *>(ring_dev_v);
        std::printf("[zc] host_ptr=%p device_ptr=%p same_address=%d\n",
                    (void *) ring, ring_dev_v, ring_dev_v == (void *) ring ? 1 : 0);
        hipPointerAttribute_t attr_h, attr_d;
        HIP_CHECK(hipPointerGetAttributes(&attr_h, ring));
        HIP_CHECK(hipPointerGetAttributes(&attr_d, ring_dev));
        std::printf("[zc] ptr_attr host: type=%d device=%d is_managed=%d | device_ptr: type=%d device=%d is_managed=%d\n",
                    (int) attr_h.type, attr_h.device, (int) attr_h.isManaged,
                    (int) attr_d.type, attr_d.device, (int) attr_d.isManaged);
        std::printf("[zc] NOTE: consumer kernel's only payload source is the mapped host pointer above; "
                    "per-fill-unique payloads + CRC make any silent device-side copy detectable.\n");
        arm_stats a = run_arm("zc", false, ring, ring_dev, wraps, &g, pipeline);
        print_arm_report("zc", a);
        if (a.crc_errors) any_crc_error = true;
        HIP_CHECK(hipHostFree(ring));
    }

    // ------------------------------------------------------------ Arm B: DMA
    if (do_dma) {
        uint8_t * ring = nullptr;
        HIP_CHECK(hipHostMalloc(&ring, RING_SIZE, hipHostMallocDefault));
        std::printf("[dma] hipHostMalloc flags=hipHostMallocDefault (0x0) -> success, host_ptr=%p\n", (void *) ring);
        arm_stats a = run_arm("dma", true, ring, nullptr, wraps, &g, pipeline);
        print_arm_report("dma", a);
        if (a.crc_errors) any_crc_error = true;
        HIP_CHECK(hipHostFree(ring));
    }

    HIP_CHECK(hipFree(g.d_staging));
    HIP_CHECK(hipHostFree(g.h_results));
    HIP_CHECK(hipFree(g.d_op));
    HIP_CHECK(hipFree(g.d_seg_crcs));
    HIP_CHECK(hipFree(g.d_table));
    HIP_CHECK(hipDeviceSynchronize());
    std::printf("=== bench complete: %s ===\n", any_crc_error ? "CRC ERRORS PRESENT" : "all CRC checks passed");
    return any_crc_error ? 3 : 0;
}
