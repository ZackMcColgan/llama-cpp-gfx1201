# Task 03 Record — S0 Honest Profiler

Date: 2026-12-02. Branch: `feature/stage0-instrumentation`. Code commit:
`a385bc4f1e248312f7d747ccd4e4623e5bd93842` (feat(ggml-cuda): honest profiler
buckets - disjoint host_sched_excl_ids, un-clamped host_dispatch, ring
wait/gather fields). All GPU runs went through the gate wrapper; every result
JSON below carries `git_sha` = that commit.

## What changed (3 files, +24/−5)

- `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_profile_decode_end`):
  emits `host_sched_excl_ids_ms = host_sched_ms − host_ids_sync_ms` and, in
  Mode 2, the un-clamped `host_dispatch_ms = backend_ms` alongside the existing
  clamped `host_submission_ms`; both also appear as rows in the stderr
  PROFILE table. New `gpu_ring_wait_ms` / `cpu_ring_gather_ms` in JSONL +
  stderr table.
- `ggml/src/ggml-cuda/moe-expert-cache.h` / `.cu`: `moe_cache_prof_t` gained
  `gpu_ring_wait_us` / `cpu_ring_gather_us` counters plus snapshot plumbing.
  Nothing populates them yet — they read 0.0 until the M2 ring lands, by
  design (fields first, so later stages diff against an existing schema).
- Not touched: any compute kernel, MoE cache allocation, scheduler split
  logic, and the PROFILE=0 path (early return on mode 0 is unchanged).
- Spec item 4 (width-agnostic aggregation): there is **no in-repo cycle
  aggregator** (verified with `git ls-files` — no aggregator script exists in
  the tree), so per the task spec nothing was invented. The acceptance
  re-aggregation below was done with a width-agnostic Python check over every
  emitted row (banked as `agg_s0.py` output in `agg-output.txt`).

## Acceptance

**(a) PROFILE=0 emits nothing — PASS.** Gate run S0T3/tgA
(`GGML_CUDA_PROFILE=0`, 5 turns): the run's own check record in `tg-raw.jsonl`
reports `profile_cycle_lines: 0` in the server stderr log.

**(b) Mode 2 identities — PASS.** Gate run S0T3/m2A (`GGML_CUDA_PROFILE=2`,
3 turns, JSONL banked as `prof-s0-m2-A.jsonl`): 709 cycle rows across widths
{1: 411, 2: 98, 3: 88, 4: 86, 1232: 2, 4092: 2, 4096: 22} (prompt chunks plus
every verify width — a width==4 filter would have dropped 88% of rows).

- max |host_sched_excl_ids_ms + host_ids_sync_ms − host_sched_ms| =
  **0.000000 ms** over all 709 rows (tolerance 0.001, kill 0.01).
- `host_dispatch_ms == backend_ms` on all 709 rows; backend_ms > 0 on all 709.
- `gpu_ring_wait_ms` / `cpu_ring_gather_ms` = 0.0 on all 709 rows.
- Step 1 ledger fields (`wall_ms`, `graph_span_ms`, `graph_active_ms`,
  `host_update_ms`) present on every row, unchanged in meaning.
- Stderr table carries the new rows on all 709 dumps; first dump:
  host_dispatch 997.28 ms vs clamped host_submission 710.67 ms — the clamp
  was hiding ~29% of backend time, the Phase B defect this task exposes.

**(c) test-backend-ops MUL_MAT_ID — PASS.** Gate run S0T3/tbo: **1085/1085
tests passed** (backend ROCm0), log banked as `tbo-mulmatid.log`.

**(d) Paired serving tg — INCONCLUSIVE vs the 13.56 baseline (cross-regime);
no within-regime regression.** Gate runs S0T3/tgA (profiler env = 0) and
S0T3/tgB (profiler env unset):

| session | prompt pass | regime | turns 2–5 tg (tok/s) | mean |
|---|---|---|---|---|
| A | 76.26 tok/s | slow | 8.39, 9.41, 9.51, 9.61 | 9.23 |
| B | 77.70 tok/s | slow | 8.62, 9.22, 9.60, 9.71 | 9.29 |

Both sessions landed in the **slow regime** (Task 02 bands: slow ≤ 150 tok/s
prompt). The 13.56 tok/s baseline was measured in the fast regime, and the
Task 02 record forbids identity/tg claims across regimes — so the paired
comparison to 13.56 is **inconclusive by rule**, not a pass and not a fail.
Within-regime evidence: A vs B means differ by 0.7%, and all 13 turns across
tgA, tgB and m2A are byte-identical to the Task 02 slow-regime trajectory
(SHA-256 `fc9e9cbb…`, EOS at 108 tokens) — the profiler change did not perturb
outputs, and the two profiler configurations (forced 0 vs unset) agree.

## Banked raw evidence (this directory)

`tg-raw.jsonl`, `mode2-raw.jsonl`, `prof-s0-m2-A.jsonl`, `srv-tgA.err`,
`srv-tgB.err`, `srv-mode2-A.err`, `tbo-mulmatid.log`, `agg-output.txt`,
`table-check.txt`, gate result JSONs `gate-S0T3-*.json`.

## Process note

Task 03 lands as two commits (code, then this record): the gate wrapper
verifies each run against a committed `git_sha`, so the code had to be
committed before its acceptance runs could execute.
