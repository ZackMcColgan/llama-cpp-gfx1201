# CORRECTED TABLES — PIVOT-2 profiler re-measurement (prepared 2026-12-01; landed under the operator's caveat-3 certification ruling, see the PIVOT-2 record)

Instrument: GGML_CUDA_PROFILE as fixed by beae840d + d68f5e8a (fork branch
review/pivot2-profiler-fix), built and gated 2026-12-01 (Gate A/B/C result JSONs all
record git_sha d68f5e8a28f86071b2f740bee2134679c5022336). Source files:
prof-p2-m2-131mt.jsonl, prof-p2-m2-131nd.jsonl, prof-p2-m1-131mt.jsonl (this folder's
siblings in scratch; to be committed under results/2026-11-30-pivot/corrected/ on landing).

Convention (PIVOT-1's own): warm rows = decode rows with computes > 3, grouped by
width, first 2 dropped; means are ratio-of-means over warm rows. Every figure below
comes from the NEW JSONLs only; no run is spliced with another.

## Certification (the audit's standard, caveat 3)

- chunks_graph + chunks_eager == computes on **every** row with computes > 3:
  179/179 rows (131K MTP file), 399/399 rows (131K width-1 file). Chunk drops: 0 in both files.
  - verify-4: 49.4 graph + 96.7 eager = 146.1 = computes (the 96.7 eager splits PIVOT-1 missed are now timed)
  - width-1: 144.8 graph + 48.2 eager = 193.0 = computes
- Mode 1 residual (the conservation identity): **+2.02%** of wall (per-row range +0.92%..+3.22%).
- residual_span_ms: **−0.30%** (verify-4), **−0.36%** (width-1) of wall; per-row ranges within ±0.6%.

## Certification note

The Mode 2 serial residual_ms (≈ −26.7% at verify-4 / −28.4% at width-1) is the
expected host/GPU overlap term in a pipelined split schedule — the host runs ahead
of the GPU across splits, so the serial sum double-counts the overlap and the
residual is negative by construction. It is **not** the certification metric.
Certification is the audit's caveat-3 standard: chunk equality 578/578
(chunks_graph + chunks_eager == computes on every warm row of both Mode 2 files),
the Mode 1 conservation residual (+2.02%), and the span residuals
(−0.30% / −0.36%). All pass. This landing proceeds under the operator's ruling
that the caveat-3 standard governs.

## Mode 2 — 131K verify-4 (MTP draft on), warm n=85

| quantity | value | divisor / note |
|---|---|---|
| wall | 268.43 ms/cycle | |
| computes | 146.1 /cycle | |
| chunks_graph / chunks_eager | 49.4 / 96.7 | counts; sum == computes |
| gpu_graph_active | **82.19 ms** | summed span of ALL executions (graph + eager) |
| graph span (first begin → last end) | 265.52 ms | |
| gpu_starved (span − active) | **183.32 ms** | |
| harvest_ms | 1.44 ms | reported separately, not in wall |
| host_build_ms | 1.27 ms | |
| host_sched_ms (pure scheduler overhead) | **80.21 ms** | 0.549 ms/compute (÷146.1) |
| host_ids_sync_ms | **19.18 ms** | 0.131 ms/compute |
| host_cache_serve_ms | **176.43 ms** | of which update_host 176.40 |
| — update fill (H2D) | 68.24 ms | |
| — update map/remap | 107.61 ms | |
| host_submission_ms | 0.00 ms | |
| host_sampling_ms (tail) | 0.001 ms | |
| backend wall | 10.50 ms | |
| residual_ms (serial identity) | −71.66 ms (−26.70% of wall) | overlap term — see note below |
| residual_span_ms | −0.81 ms (−0.30% of wall) | |
| cache per cycle | 3950 hits / 1436 colds (rate 0.733), 478.9 MB cold + 129.0 MB fill | |

## Mode 2 — 131K width-1 (no draft), warm n=379

| quantity | value | divisor / note |
|---|---|---|
| wall | 148.91 ms/cycle | |
| computes | 193.0 /cycle | |
| chunks_graph / chunks_eager | 144.8 / 48.2 | counts; sum == computes |
| gpu_graph_active | **47.39 ms** | |
| graph span | 148.63 ms | |
| gpu_starved (span − active) | **101.24 ms** | |
| harvest_ms | 1.06 ms | |
| host_build_ms | 0.05 ms | |
| host_sched_ms (pure) | **68.64 ms** | 0.356 ms/compute (÷193) |
| host_ids_sync_ms | **8.97 ms** | 0.046 ms/compute |
| host_cache_serve_ms | **75.12 ms** | = update_host 75.12 |
| — update fill (H2D) | 16.05 ms | |
| — update map/remap | 58.70 ms | |
| host_submission_ms | 0.00 ms | |
| host_sampling_ms (tail) | 0.000 ms | |
| backend wall | 5.04 ms | |
| residual_ms (serial identity) | −42.29 ms (−28.40% of wall) | overlap term — see note below |
| residual_span_ms | −0.54 ms (−0.36% of wall) | |
| cache per cycle | 987 hits / 338 colds (rate 0.745), 112.7 MB cold + 40.5 MB fill | |

**Note on the Mode 2 serial residual_ms (−26.70% / −28.40%):** the serial identity
sums every host bucket plus all GPU time and subtracts from wall. On this fork's
split scheduler the host runs ahead of the GPU across splits, so host cache-update
and scheduler time overlap GPU execution; the serial sum therefore over-counts by
the overlap (~72 ms at verify-4, ~42 ms at width-1) and the residual is negative
by construction. It is NOT a conservation check on an overlapped pipeline (the
PIVOT-1 record documented the same effect: −27.8% at width-1 on the old
instrument). The identities that do certify accounting are the span identity
(−0.30%/−0.36%), the Mode 1 conservation residual (+2.02%), and the exact chunk
certification above — all pass. residual_ms is reported as an actual, not hidden.

## Mode 1 — 131K verify-4 (MTP draft on), warm n=83

wall 388.36 ms/cycle (eager, graphs off — Mode 1's known ~2x property);
residual **+7.83 ms (+2.02% of wall)**; idle gaps 65.84 ms.

Facets (ms/cycle; FACET_EXPERT_STAGING excluded from the sum, reported as the
overlapped side-stream metric):

| facet | ms |
|---|---|
| MOE_GATE_UP | 27.09 |
| OTHER_GPU | 28.30 |
| MOE_DOWN | 25.62 |
| NORMS_ROPE | 7.28 |
| ATTENTION | 6.39 |
| SHARED_EXPERT | 3.94 |
| DELTANET | 3.81 |
| ROUTING_PLAN | 3.45 |
| PLE | 2.74 |
| SAMPLING | 0.88 |
| **facet sum (excl. staging)** | **109.51** |
| EXPERT_STAGING (side metric, NOT summed) | 0.01 |

Host (disjoint buckets): sched 28.83, ids_sync 8.95, cache_serve 157.84
(update 157.77 = fill 65.75 + map 91.34), build 1.66, submission 16.85, sampling 0.001.
Cache per cycle: 3948 hits / 1439 colds (rate 0.733), 479.9 MB cold + 129.0 MB fill —
cross-checks the Mode 2 run (3950/1436, 478.9/129.0).

**OTHER_GPU breakdown (other_top):** the per-node table covers 17.67 of the 28.30
facet (the remaining ~10.6 is a long tail of sub-threshold nodes). Separable
attention projections are negligible: attn_q (Qcur*) 0.57, attn_k (Kcur*) 0.20,
attn_v (Vcur*) 0.08 — **0.85 ms combined**. No SOFT_MAX nodes are recorded
(softmax runs inside the flash-attention kernel, classified FACET_ATTENTION =
6.39); the attention output projection is not name-identifiable in other_top.
The rest is hundreds of small ops (largest single entries: two MUL_MAT node_*
at 0.14; hc_gate MUL_MATs ~0.09 ×29; SCALE/MUL/GET_ROWS/CONT/CPY tail) — OTHER_GPU
is a misc-op tail, not hidden attention math.

## The corrected verify-4 GPU floor vs the 39.8 tok/s ceiling

- Cycle budget for 39.82 tok/s at mean accepted length 3.47:
  1000/39.82 = 25.11 ms/token × 3.47 = **87.14 ≈ 87 ms/cycle**.
- Corrected GPU-active at 131K verify-4: **82.19 ms/cycle — UNDER the ceiling by
  ~4.9 ms (~5.6%)**, and per caveat (1) it is an upper bound on true GPU-busy time.
  (At this run's observed mean accepted length ~3.31, the budget is 83.1 ms —
  still under, by ~0.9 ms.)
- But wall is 268.43 ms/cycle: the GPU starves 183.32 ms of its 265.52 ms span.
  The floor being under the ceiling means the 39.8 bar is reachable on GPU math
  alone; the entire remaining fight is the host feed — cache update_host
  (176.40 ms/cycle, map/remap 107.61 + fill 68.24) and pure scheduler overhead
  (80.21) — not GPU kernels.

## Auditor caveats (verbatim, carried into every use of these tables)

(1) gpu_graph_active on eager splits is a split-span upper bound (includes intra-split inter-kernel launch gaps); (2) host_ids_sync_ms includes GPU execution wait (drain of the previous split) plus WDDM sync/D2H overhead — not pure host work; (3) residual_span_ms is a wall-clock span check, not a GPU-vs-host conservation check; certification is chunks_graph + chunks_eager == computes plus the Mode 1 residual; (4) JSONL facets_ms[4] still stores FACET_EXPERT_STAGING — downstream sums must exclude index 4.

## Errata mapping (PIVOT-1 record → corrected)

| PIVOT-1 printed | corrected |
|---|---|
| gpu_graph_active 34.1 ms (131K verify-4) | 82.19 ms (all 146.1 executions timed) |
| gpu_starved 223.1 ms | 183.32 ms (span 265.52 − active 82.19) |
| width-1 active 44.9/46.7 (spliced runs) | 47.39 ms, single run |
| width-1 starved 90.7 | 101.24 ms |
| host_sched 255.7 ms as pure host work | disjoint: sched 80.21 + ids_sync 19.18 + update 176.40 (fill 68.24 / map 107.61) |
| ~0.97 ms per split | per-compute (÷193 w1 / ÷146.1 v4): sched 0.356/0.549, update 0.389/1.207, ids_sync 0.046/0.131 |
| span residuals −0.38% (w1) / +0.7% (v4), builder's "inter-cycle work" explanation | −0.36% / −0.30% on the fixed fallback; the explanation stays refuted (it was the chunk_n==0 fallback rows) |
| ~85 ms/token at len 3.47 | 77.20 ms/token arithmetic; corrected wall/token = 268.43/3.47 = 77.36 |
| Mode 1 width-1 EXPERT_STAGING 17.0 ms as a facet | withdrawn as a facet — staging is an overlapped side-stream metric, excluded from facet_sum (131K verify-4 measures 0.01) |
