# Route-#2 Step 1 Gate Record — Pinned Remap Staging (Dec 1, 2026)

Landed: review/step1-pinned-remap (dd527748b + corrections 4a88baa8) fast-forwarded to main after this gate. Neon pre-bench audit: CLEAR WITH CORRECTIONS (files/neon-step1-pinned-remap-audit-2026-12-01.md in the goal workspace). Build chain BENCH/TBO/SERVER all exit 0. Gate A: MUL_MAT_ID parity 1085/1085; bench check-ref v2 bit-exact 0.000000 on all four shapes; PROFILE=0 zero PROFILE_CYCLE lines.

## Gate B — n=2 Mode 2 smokes @131K verify-4, corrected-tables method (warm rows drop-2, ratio-of-means)

| metric (ms/cycle) | baseline | smoke A (n=86) | smoke B (n=88) | combined (n=174) | delta |
|---|---|---|---|---|---|
| wall_ms | 268.43 | 250.87 | 252.67 | 251.78 | -16.65 |
| host_update_map_ms | 107.61 | 0.36 | 0.36 | 0.36 | -107.25 |
| host_update_fill_ms | 68.24 | 68.42 | 77.40 | 72.96 | +4.72 |
| host_update_ms | 176.40 | 69.22 | 78.34 | 73.83 | -102.57 |
| host_ids_sync_ms | 19.18 | 19.00 | 18.93 | 18.97 | -0.21 |
| host_sched_ms | 80.21 | 169.06 | 162.50 | 165.74 | +85.53 |
| gpu_graph_active_ms | 82.19 | 79.43 | 80.36 | 79.90 | -2.29 |
| gpu_starved_ms | 183.32 | 168.35 | 171.42 | 169.90 | -13.42 |
| computes | 146.1 | 146.1 | 146.1 | 146.1 | - |
| cache hits/colds | 3950/1436 (0.733) | 3926/1435 (0.732) | 3938/1417 (0.735) | 3932/1426 (0.734) | - |

Certification: chunks_graph + chunks_eager == computes on 174/174 warm rows; chunk_drops 0; 0 degenerate lines; residual_span -1.03% (baseline class). Implied throughput 13.78 tok/s @ L=3.47 (baseline 12.93, +6.6%).

## Verdict — mechanism PROVEN, wall RE-GRADED

- The pageable-WDDM hypothesis is confirmed decisively: the map pass's host cost is gone (107.61 -> 0.36, -99.7%) at zero numerics cost.
- The design's modeled Step-1 wall (~175 ms) was WRONG. Roughly 85% of the old map time had been overlapped with GPU execution by the 146-split pipeline (the host staged split k+1 while the GPU ran split k). With the copies truly async, the host reaches the split-loop sync points early and the same drain wait is booked as host_sched_ms (+85.53). Only ~13.4 ms of the map time was un-overlapped starvation. Bars as pre-registered: PASS (wall < 185) not met; the audit's KEEP refinement (185-200 with ids_sync rise) not met (ids_sync flat); HARD KILL (map > 30) not tripped.
- Operator ruling: LAND. The change is bit-exact, free (wall still improved -16.65, active -2.29), and a hard prerequisite for Step 4 (3A split collapse): inside a 1-split graph there is no pipeline left to hide host time in, so a 107 ms pageable map pass would be fully exposed starvation there.
- Ladder re-grade: Step 1 rung = 251.78 measured (not ~175 modeled). The endgame ceiling model (66.7 ms/cycle -> 52.0 tok/s at Step 5) is NOT falsified by this result: it never depended on the split pipeline — it deletes it. Its weight now sits even more heavily on 3A, since host_sched_ms (165.74) is now the single largest bucket, larger than the whole update pass (73.83). Fill (72.96) is Step 2's (2B) target, untouched here as designed; its +4.72 vs baseline is within run variance (hit rate identical 0.734).
- Lesson banked: modeled recoveries from profiled buckets must be discounted by the bucket's overlap with GPU execution inside the split pipeline. Gross bucket size is not recoverable starvation; only the un-overlapped part is. This is the same overlap-vs-starvation distinction the PIVOT-2 certification rests on, now applied to design modeling.
