# M0 Task 05 (F1) — Ring Transport & Wraparound Checksum Falsifier

**Status:** IN PROGRESS (record banked incrementally)
**Branch:** `feature/m0-falsifiers` (from `feature/stage0-instrumentation` @ bebbd384d)
**Benchmark:** `tests/bench-moe-cold-ring.cu`, built by `tests/bench-moe-cold-ring-build.bat`
(standalone hipcc build against the therock ROCm toolchain — the same toolchain
as the main build; the llama.cpp CMake tree is untouched).
**Gate script:** `scripts/gate-m0-f1.ps1` via `run-gpu-gate.ps1`.

## What is being falsified

The cold-expert streaming ring (final design S4/S5/S6) moves expert payloads
from host RAM to the GPU every cycle. Two candidate transports:

- **Arm A (zero-copy):** GPU reads payloads directly from a pinned,
  coherent/mapped host ring.
- **Arm B (DMA):** payloads are staged with `hipMemcpyAsync` into a VRAM
  slot, GPU reads from VRAM.

Ring shape under test: 4 slots x 64 MiB (256 MiB total). Each slot carries a
4 KiB header + 60 MiB payload (60 experts x 1 MiB), produced by one of 4 CPU
worker threads pinned to logical processors 4-7. The producer computes the
payload's CRC-32C (Castagnoli, reflected poly 0x82F63B78) and publishes the
slot by writing the sequence number last (release fence). The GPU consumer
processes slots strictly in order and verifies every slot's CRC-32C
on-device (1920 segments/slot, GF(2) combine). Payloads are unique per fill
(xorshift stream seeded by global sequence), so any stale/torn read fails
the CRC. One cycle = one full ring wraparound = 4 slots = 240 MiB payload.
120 wraparounds per arm; wraparound 0 excluded as warmup.

## Decision rule (binding, applied mechanically)

- DMA wins if it is >= 4.0 ms/cycle faster than zero-copy.
- Otherwise zero-copy wins iff its effective bandwidth >= 16 GB/s with
  100% CRC parity.
- Gate: 0 CRC mismatches AND winning transport's total transport
  <= 25 ms/cycle.
- Kill: both transports < 16 GB/s effective, or any CRC corruption
  -> FALSIFIED, escalate.

## Results

_(pending — build, validation, and gate run in progress)_

## Verdict

_(pending)_
