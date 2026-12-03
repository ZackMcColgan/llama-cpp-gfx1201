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

Gate `M0T6-f2-armB-20261202-191440`: verdict RAN, elapsed 919 s,
pre_vram 2829 MiB, Strata restarted healthy. Gate `git_sha` =
`42b9398d2` (the Arm A records commit — HEAD advanced between arms
because Arm A was banked first, per spec; the code under test is
unchanged, still `cdd58bc42`). 20/20 turns completed.

- **Fence verified in the startup log:**
  `host_pool=DISABLED (0.0 MiB): MOE_HOST_POOL_MIB=0 / GGML_MOE_COLD_RING
  fence active`. Session env record: `MOE_HOST_POOL_MIB="0"`,
  `GGML_MOE_COLD_RING` unset (null) — no ring for this arm, per spec.
  No `cold_ring=` line in the log.
- Preflight line: arena 4285.0 MiB < floor 4428.0 MiB → cache disabled.
  **Symmetric with Arm A** (same free-VRAM shortfall band, 8893.0 vs
  8908.4 MiB) — no arm asymmetry to flag.
- Turn 1 prompt pass: 50,384 tokens at **80.70 tok/s** (624.3 s).
- Turns 2–20: tg 7.82–8.75 tok/s, all 108 tokens, EOS, byte-identical
  SHA-256 on every turn (same single hash as Arm A).
- **Steady state (turns 5–20, 102 counter samples):**
  - Disk Read Bytes/sec: **mean 0.996 MB/s**, p50 0.033 MB/s,
    p95 1.17 MB/s, max single sample 79.1 MB/s (one-sample burst;
    total steady-window read volume ≈ 205 MB against a 24.6 GiB
    working set).
  - Page Reads/sec: mean 50.8 (spike-driven; p50 0.99, p95 85.2).
  - Available RAM: mean 2.88 GiB, min **0.22 GiB**, max 6.81 GiB.
  - Standby Cache Normal Priority: mean 0.066 GiB.
- Profiler (4,568 cycles): `host_update_fill_ms` sum 0.0 / max 0.0;
  `host_update_ms` sum 15.2 ms (cache disabled — see preflight note).

## Gate / kill evaluation

**Primary gate — Arm B steady-state Disk Read Bytes/sec < 50 MB/s:
PASS.** Mean 0.996 MB/s is ~50× under the line; p95 is 1.17 MB/s. The
cold expert working set is NOT being paged in from SSD in steady state
under zero-pool. Total disk traffic across the whole steady window
(≈205 MB) is noise against the 24.6 GiB resident set.

**Kill criterion — sustained > 200 MB/s, or hard-fault cold latency
> 60 ms/cycle: NOT TRIPPED.** No sample run sustains anywhere near
200 MB/s (the largest single 1 Hz sample is 79.1 MB/s, isolated), and
with the expert cache preflight-disabled there is no cache fill path
whose latency could blow the 60 ms/cycle bound (`host_update_fill_ms`
= 0.0 in both arms; tg in Arm B matches Arm A's band, 7.8–8.8 tok/s).

**Headroom clause — "Arm B leaves ≥ 4 GiB OS headroom": NOT MET on a
strict Available Bytes reading, in EITHER arm.** Arm B available RAM:
mean 2.88 GiB, min 0.22 GiB. Arm A (stock) is the same picture
(mean 3.32 GiB, min 0.36 GiB) — zero-pool did not make headroom worse.
The binding consumer is the **24.6 GiB committed pageable host-expert
master** (identical in both arms; the fence only removes the *pinned*
pool, which preflight-era runs never got to allocate anyway), plus the
rest of the 32 GB system's working sets. So: the residency premise —
the thing F2 exists to falsify — **survives**; the 4 GiB headroom
figure does not, and the shortfall is structural (pageable master size
vs 32 GB), not a zero-pool regression. Any future gate that needs a
hard 4 GiB free-RAM floor must first shrink the pageable master or
accept the ~2.9–3.3 GiB mean / sub-0.5 GiB min band measured here.

**Contrast note (Arm A):** stock pages no more than zero-pool does
(0.21 vs 1.00 MB/s mean — both trivially low; Arm B's slightly higher
mean is spike samples, its p50 is comparable). The prediction that the
stock pinned pool would force visibly worse steady-state paging is NOT
borne out in this configuration — because preflight disables the cache
in both arms, the pinned pool never actually pins in either. F2's
result is therefore a verdict about the *pageable-master + page-cache*
regime that both arms actually ran, and it should be re-examined if
the preflight arena floor is ever fixed and the cache (and, in stock,
the 15.5 GiB pinned pool) actually engages.

**F2 VERDICT: PASS with the headroom qualification above. The
zero-pool page-cache premise is NOT falsified.**

## Banked evidence (this directory)

- `f2-armA-turns.jsonl`, `f2-armA-counters.csv`, `f2-armA-prof.jsonl`,
  `f2-armA-server.err`, `f2-armA-session.json`, `f2-armA-analysis.json`,
  `f2-armA-counterloop.ps1` (generated capture loop)
- `gate-results/M0T6-f2-armA-*.json` + `.log.out`
- `f2-armB-turns.jsonl`, `f2-armB-counters.csv`, `f2-armB-prof.jsonl`,
  `f2-armB-server.err`, `f2-armB-session.json`, `f2-armB-analysis.json`,
  `f2-armB-counterloop.ps1`
- `gate-results/M0T6-f2-armB-*.json` + `.log.out`
