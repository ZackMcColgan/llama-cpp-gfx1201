#pragma once

// M1 Task 08 (S1): the MoE cold-ring pinned host staging substrate.
//
// The cold ring is the host side of the expert-streaming transport decided by the M0 F1 falsifier
// (results/2026-12-02-m0/f1-ring-transport.md): DMA staging wins -- payloads are staged with
// hipMemcpyAsync from this pinned host ring into a VRAM slot and the GPU consumes from VRAM.
// Zero-copy coherent/mapped reads were falsified (9.35-12.81 GB/s in every configuration, always
// under the 16 GB/s branch condition), so the ring is allocated as a plain pinned staging source
// (hipHostMalloc, default flags -- the F1 DMA arm's exact allocation), NOT as a mapped/coherent
// device-readable buffer.
//
// This task is the SUBSTRATE ONLY: allocation, the header/control page, and teardown.  The CPU
// gather worker that fills the slots (S4, Task 11) and the in-graph prologue/plan/safe-wait
// kernels that consume them (S5, Task 12) are later tasks and are not part of this file.
//
// Shape: MOE_COLD_RING_SLOTS slots of MOE_COLD_RING_SLOT_BYTES each (4 x 64 MiB = 256 MiB) in one
// pinned region, plus one separate 4 KiB pinned header/control page.  256 MiB sits far under the
// ~9.3 GiB Windows/WDDM pinned ceiling, and -- with the Task 08 loader fence holding the legacy
// host expert pool at zero bytes -- it is the only pinned allocation of the cold path.
//
// Env (read once):
//   GGML_MOE_COLD_RING=1   allocate the substrate from moe_cache_init().  Unset/0: nothing is
//                          allocated and behaviour is identical to a build without the ring.
//
// Allocation failure is a HARD ERROR (explicit log + abort): GGML_MOE_COLD_RING=1 is an explicit
// operator request, and silently falling back to the legacy host pool would change the memory
// contract the fence exists to establish.

#include <cstddef>
#include <cstdint>

#define MOE_COLD_RING_SLOTS        4
#define MOE_COLD_RING_SLOT_BYTES   (64ull * 1024 * 1024)
#define MOE_COLD_RING_TOTAL_BYTES  (MOE_COLD_RING_SLOTS * MOE_COLD_RING_SLOT_BYTES)
#define MOE_COLD_RING_HEADER_BYTES 4096

// The header/control page layout.  Substrate-only in this task: the fields are initialised at
// allocation and read by nobody yet; S4/S5 define the producer/consumer protocol on top of them.
struct moe_cold_ring_header {
    uint32_t magic;        // 'MCR1' (0x3152434d)
    uint32_t version;      // 1
    uint32_t n_slots;      // MOE_COLD_RING_SLOTS
    uint32_t reserved0;
    uint64_t slot_bytes;   // MOE_COLD_RING_SLOT_BYTES
    uint64_t total_bytes;  // MOE_COLD_RING_TOTAL_BYTES (slots only, header page excluded)
    uint64_t reserved1[4];
};

// True when GGML_MOE_COLD_RING selects the substrate.  Cheap; safe to call anywhere.
bool moe_cold_ring_enabled();

// Allocate the ring (idempotent; a no-op when the substrate is disabled).  Called from
// moe_cache_init() so the allocation and its log line land at backend startup, before model load.
// Aborts the process on allocation failure -- see the contract above.
void moe_cold_ring_init(int device);

// Release both pinned allocations (idempotent).  Registered with atexit() by moe_cold_ring_init().
void moe_cold_ring_free();

// True after a successful moe_cold_ring_init().
bool moe_cold_ring_ready();

// Host pointer of ring slot `slot` (0..MOE_COLD_RING_SLOTS-1), or nullptr when not ready / out of
// range.  Slots are the hipMemcpyAsync staging sources for the DMA transport.
void * moe_cold_ring_slot_host_ptr(int slot);

// Host pointer of the header/control page, or nullptr when not ready.
moe_cold_ring_header * moe_cold_ring_header_host_ptr();

// Total pinned bytes held by the substrate (ring + header page); 0 when not ready.
size_t moe_cold_ring_pinned_bytes();
