// M1 Task 08 (S1): the MoE cold-ring pinned host staging substrate.  See moe-cold-ring.cuh for
// the contract.  Substrate init/teardown only -- no worker threads, no kernels (Tasks 11/12).

#include "moe-cold-ring.cuh"

#include "ggml.h"

#include "common.cuh"   // cudaMallocHost/cudaFreeHost (hipHostMalloc/hipHostFree on the HIP stack)

#include <cstdlib>
#include <cstring>
#include <mutex>

static std::mutex g_cold_ring_mutex;
static bool       g_cold_ring_done   = false;   // init attempted (success only -- failure aborts)
static void *     g_cold_ring_slots  = nullptr; // MOE_COLD_RING_TOTAL_BYTES pinned
static void *     g_cold_ring_hdr    = nullptr; // MOE_COLD_RING_HEADER_BYTES pinned
static size_t     g_cold_ring_pinned = 0;

bool moe_cold_ring_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_MOE_COLD_RING");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

void moe_cold_ring_init(int device) {
    if (!moe_cold_ring_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    if (g_cold_ring_done) {
        return;
    }
    g_cold_ring_done = true;
    (void) device;

    // The F1 DMA arm's exact allocation: a plain pinned host buffer (hipHostMalloc with default
    // flags; spelled cudaMallocHost in-tree, which the HIP stack maps to hipHostMalloc).  NOT
    // mapped/coherent: the GPU never reads this memory directly -- hipMemcpyAsync stages slot
    // payloads into VRAM and the consumer kernel reads from VRAM.
    cudaError_t err = cudaMallocHost(&g_cold_ring_slots, (size_t) MOE_COLD_RING_TOTAL_BYTES);
    if (err != cudaSuccess || g_cold_ring_slots == nullptr) {
        GGML_LOG_ERROR("%s: GGML_MOE_COLD_RING=1 but hipHostMalloc of the %llu MiB cold-ring "
                       "staging buffer failed (%s); the cold ring has no fallback to the host "
                       "pool -- aborting\n", __func__,
                       (unsigned long long) (MOE_COLD_RING_TOTAL_BYTES / (1024 * 1024)),
                       cudaGetErrorString(err));
        GGML_ABORT("moe cold ring: pinned staging buffer allocation failed");
    }
    err = cudaMallocHost(&g_cold_ring_hdr, (size_t) MOE_COLD_RING_HEADER_BYTES);
    if (err != cudaSuccess || g_cold_ring_hdr == nullptr) {
        GGML_LOG_ERROR("%s: GGML_MOE_COLD_RING=1 but hipHostMalloc of the %d B cold-ring "
                       "header/control page failed (%s); the cold ring has no fallback to the "
                       "host pool -- aborting\n", __func__, MOE_COLD_RING_HEADER_BYTES,
                       cudaGetErrorString(err));
        GGML_ABORT("moe cold ring: pinned header page allocation failed");
    }

    moe_cold_ring_header * hdr = (moe_cold_ring_header *) g_cold_ring_hdr;
    memset(hdr, 0, sizeof(*hdr));
    hdr->magic       = 0x3152434du;   // 'MCR1'
    hdr->version     = 1;
    hdr->n_slots     = MOE_COLD_RING_SLOTS;
    hdr->slot_bytes  = MOE_COLD_RING_SLOT_BYTES;
    hdr->total_bytes = MOE_COLD_RING_TOTAL_BYTES;

    g_cold_ring_pinned = (size_t) MOE_COLD_RING_TOTAL_BYTES + (size_t) MOE_COLD_RING_HEADER_BYTES;
    atexit(moe_cold_ring_free);
    GGML_LOG_INFO("%s: cold_ring=%.1f MiB (%d x %.1f MiB) pinned host staging ring allocated "
                  "(hipHostMalloc, DMA staging source for hipMemcpyAsync into VRAM) + %d B "
                  "header/control page; total pinned %.1f MiB\n", __func__,
                  (double) MOE_COLD_RING_TOTAL_BYTES / (1024.0 * 1024.0),
                  MOE_COLD_RING_SLOTS,
                  (double) MOE_COLD_RING_SLOT_BYTES / (1024.0 * 1024.0),
                  MOE_COLD_RING_HEADER_BYTES,
                  (double) g_cold_ring_pinned / (1024.0 * 1024.0));
}

void moe_cold_ring_free() {
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    if (g_cold_ring_slots != nullptr) {
        (void) cudaFreeHost(g_cold_ring_slots);
        g_cold_ring_slots = nullptr;
    }
    if (g_cold_ring_hdr != nullptr) {
        (void) cudaFreeHost(g_cold_ring_hdr);
        g_cold_ring_hdr = nullptr;
    }
    g_cold_ring_pinned = 0;
}

bool moe_cold_ring_ready() {
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    return g_cold_ring_slots != nullptr && g_cold_ring_hdr != nullptr;
}

void * moe_cold_ring_slot_host_ptr(int slot) {
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    if (g_cold_ring_slots == nullptr || slot < 0 || slot >= MOE_COLD_RING_SLOTS) {
        return nullptr;
    }
    return (void *) ((char *) g_cold_ring_slots + (size_t) slot * (size_t) MOE_COLD_RING_SLOT_BYTES);
}

moe_cold_ring_header * moe_cold_ring_header_host_ptr() {
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    return (moe_cold_ring_header *) g_cold_ring_hdr;
}

size_t moe_cold_ring_pinned_bytes() {
    std::lock_guard<std::mutex> lock(g_cold_ring_mutex);
    return g_cold_ring_pinned;
}
