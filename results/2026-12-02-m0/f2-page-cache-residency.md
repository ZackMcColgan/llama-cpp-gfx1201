# M0 Task 06 — F2: Page-Cache Residency Falsifier (Stock vs Zero-Pool)

Branch `feature/m1-substrate`. Code under test: `cdd58bc42` (S1 fence +
ring substrate; unchanged by this task). Harness commit `75d14d766`
(`scripts/smoke-f2.ps1` + `scripts/smoke-f2-analyze.py`). All GPU runs
through the gate wrapper; every gate result JSON's `git_sha` verified
against the commit under test (`75d14d7667305016c696030d29c75e5e27a58c43`).

**Question:** with the pinned host pool eliminated (zero-pool), does the
cold expert working set stay resident in the Windows page cache on
32 GB RAM — or does the machine page from SSD in steady state?

**Method (both arms):** same binary, one server session, 20 consecutive
turns on the bench-xl smoke prompt (arenafix inners: Signal-2 GGUF + MTP
draft, `--spec-draft-n-max 3 --spec-draft-p-min 0.70 -ngl 99 -ncmoe 48
-lme auto -c 131072 -ctk q8_0 -ctv q4_0 -fa on --fit off`, port 8099,
temp 0, seed 42, n_predict 128), `GGML_CUDA_PROFILE=2` with per-cycle
JSONL out. Windows counters sampled at ~1 Hz for the whole session:
`Memory\Page Reads/sec`, `PhysicalDisk(_Total)\Disk Read Bytes/sec`,
`Memory\Standby Cache Normal Priority Bytes`, `Memory\Available Bytes`.
Steady state = turns 5–20 window. Arm order fixed by spec: A first, B
second (Arm B therefore runs with the model file's pages already cycled
through the cache once — recorded here, not hidden).

**Preflight state (both arms — read this first):** `moe_cache_preflight`
DISABLED the MoE expert cache in Arm A, exactly as in every 2026-12-02 run
(Task 08 §5: free VRAM ≈ 8.9 GiB → auto arena ≈ 4.30 GiB < floor
4.428 GiB). Experts therefore ran the CPU path from the pageable host
master in both arms, and `host_update_fill_ms` is 0.0 across every
profiler cycle in Arm A (session sum of `host_update_ms` = 16.2 ms over
4,568 cycles). Per the task spec, with preflight firing in both arms the
**disk counters are the primary evidence** and `host_update_fill` is
interpreted accordingly (it measures a cache that was off). Arm B's
preflight line is checked the same way when it lands; any asymmetry will
be flagged here.

## Arm A — stock (no env overrides)

Gate `M0T6-f2-armA-20261202-185326`: verdict RAN, elapsed 931 s,
pre_vram 2829 MiB, Strata restarted healthy. 20/20 turns completed.

- Server log: placement report as on main (`pinned 0.0 MiB of
  24600.0 MiB … auto -> a pinned per-EXPERT pool of 15567.2 MiB`);
  NO `host_pool=DISABLED` line (correct — no fence env set).
  Preflight line: arena 4300.4 MiB < floor 4428.0 MiB → cache disabled.
- Turn 1 prompt pass: 50,384 tokens at **79.20 tok/s** (636.2 s — the
  slow serving regime, same band as all of today's runs).
- Turns 2–20: tg 7.74 → 8.73 tok/s, all 108 tokens, EOS, byte-identical
  SHA-256 `fc9e9cbb…` on every turn.
- **Steady state (turns 5–20, 102 counter samples):**
  - Disk Read Bytes/sec: **mean 0.206 MB/s**, p50 0.016 MB/s,
    p95 0.226 MB/s, max single sample 14.17 MB/s.
  - Page Reads/sec: mean 4.49, p95 12.0.
  - Available RAM: mean 3.32 GiB, min **0.36 GiB**, max 7.93 GiB.
  - Standby Cache Normal Priority: mean 0.15 GiB (the expert set lives
    in the committed pageable master, not in standby page cache).
- Profiler (4,568 cycles): `host_update_fill_ms` sum 0.0 / max 0.0;
  `host_update_ms` sum 16.2 ms (cache disabled — see preflight note).

Arm A verdict so far: the STOCK configuration does **not** page from SSD
in steady state either (0.21 MB/s mean, three orders under the 50 MB/s
gate line) — but it runs with very thin available-RAM headroom
(min 0.36 GiB inside the steady window).

## Arm B — zero-pool (MOE_HOST_POOL_MIB=0)

_(pending — appended when the arm completes)_

## Gate / kill evaluation

_(pending Arm B)_

## Banked evidence (this directory)

- `f2-armA-turns.jsonl`, `f2-armA-counters.csv`, `f2-armA-prof.jsonl`,
  `f2-armA-server.err`, `f2-armA-session.json`, `f2-armA-analysis.json`,
  `f2-armA-counterloop.ps1` (generated capture loop)
- `gate-results/M0T6-f2-armA-*.json` + `.log.out`
- Arm B files join with the `f2-armB-` prefix.
