# Route-#2 Step 2 Gate Record — Arena Freeze + 70/30 Seed Blend (Dec 1, 2026)

Branch review/step2-arena-freeze @ 101ce548a1f4be74bd3cf1ca0c8100171c4dd4ef (one file, moe-expert-cache.cu, +130/−4). Driver verdict before the gate: CLEAR (first-hand diff review, Dec 1 ~04:24 CT; the driver's review replaces the pipe audit while the builder tier builds). Build chain BENCH/TBO/SERVER all exit 0 (binaries of Dec 1 05:38, verified by timestamp against this commit).

## Gate A — PASS (all knobs unset)

Result R2S2-gateA-20261201-101141.json, git_sha verified 101ce548, pre_vram 2,303 MiB, verdict RAN.
- MUL_MAT_ID parity 1085/1085 (ROCm0 OK).
- bench check-ref v2 bit-exact: max_abs_diff 0.000000 on batch-1 / shared-10 / disjoint-40 / verify-4; worst_linf 0.000000.
- PROFILE=0 smoke (s2-m0, 3 turns @131K MTP-on): PROFILE_CYCLE lines 0; degenerate lines 0. Off-knob identity confirmed empirically.

## Gate B — n=2 Mode 2 smokes @131K, FREEZE_AFTER_TURNS=2, SEED_HEAT_PCT=70, HEATMAP=load, ADAPT_ASYNC=0

Results R2S2-gateB1-20261201-101847.json and R2S2-gateB2-20261201-103748.json; git_sha verified 101ce548 on both; pre_vram 2,797 / 2,319 MiB. Corrected-tables method (warm width-4 compute rows, drop first 2, ratio-of-means):

| metric (ms/cycle) | Step 1 baseline | smoke A (n=36) | smoke B (n=120) | bar | grade |
|---|---|---|---|---|---|
| wall_ms | 251.78 | 526.82 | 238.72 | vs 251.78 | A miss 2.09×; B nominal pass on a survivorship pool (see below) |
| host_update_fill_ms | 72.96 | 45.72 | 14.40 | < 10 | MISS (pooled) |
| host_update_map_ms | 0.36 | 0.36 | 0.37 | — | flat |
| host_update_ms | 73.83 | 46.53 | 15.11 | — | — |
| host_ids_sync_ms | 18.97 | 19.85 | 17.87 | — | flat |
| host_sched_ms | 165.74 | 465.66 | 210.77 | — | up |
| gpu_graph_active_ms | 79.90 | 86.79 | 73.42 | rise < +5 | A MISS (+6.89); B inside, not certifiable (pool bias) |
| gpu_starved_ms | 169.90 | 433.24 | 162.13 | — | — |
| cache hits/colds (rate) | 3932/1426 (0.734) | 3721/1654 (0.692) | 2441/2995 (0.449) | ~0.70–0.73 expected | MISS |

Certification: chunks_graph + chunks_eager == computes on 36/36 (A) and 120/120 (B) warm rows; chunk_drops 0; 0 degenerate lines in both smokes. The data is valid; the configuration is what fails.

### What the pooled table hides — the frozen regime

Neither smoke completed its 5 turns; both were stopped by the harness's 900 s cap (INNER_STATUS=HEALTHY, graceful stop). Smoke A finished turns 1–2 and stalled inside turn 3; smoke B finished turns 1–3 (frozen turn 3 at 4.88 tok/s vs 13.90 warm) and stalled inside turn 4. Per-turn reach-level census (server "MoE arena =" lines, smoke B): turn 1 = 0.6781, turn 2 = 0.7135, **turn 3 (first frozen turn) = 0.1624** on 537,150 reaches (vs ~230K/turn warm — the reach count itself explodes as passes multiply).

Once the freeze engages, generation degrades out of the width-4 verify path into a flood of width-2 split passes: 8,591 (A) / 10,578 (B) width-2 rows vs 42 in the Step 1 baseline smoke. A sampled frozen width-2 pass: 193 computes, hits 406 / colds 2,381 (reach hit rate ~0.14), **cold_mb 795 MB per pass** (B mean: 274 MB/pass), host_update_fill ~0.5 ms. The freeze mechanism itself works — demand fills stop dead (frozen-segment fill 0.5–3 ms vs 72.96 baseline) — but the frozen resident set covers only a small fraction of the decode distribution, so nearly every reach cold-serves over PCIe or declines into the scheduler's staged-copy fallback, and throughput collapses toward zero the further generation drifts from the warmup text.

Root cause (measured): the two warmup turns are prefill-dominated (~210–236K reaches per turn, overwhelmingly prompt processing), so demand fills before the freeze install the *prefill* hot set, not the *decode* hot set; the 70% heat cap + seed top-up cannot substitute (seed-arm log lines are GGML_LOG_INFO from moe-expert-cache.cu and do not reach server stderr in this harness, so which seed arm fired is UNOBSERVED from these artifacts; the arena reads full at 3,843.8 MiB from turn 1, so the heat arm at minimum populated it). The design priced the freeze at −0.03 hit rate; measured cost is −0.04 (A pooled) to −0.29 (B pooled) at cycle level and −0.55 at reach level on the first frozen turn.

Watch items from the audit, resolved empirically: g_freeze_blocks and g_decline_all are UNOBSERVED in this run — the freeze-blocked field prints only on the cold-admission report line, which is gated on g_cold_uva (off in this config), and no decline line appears in the captured atexit report (host-pool/sink lines only). The decline path's dominance is instead proven behaviorally by the width-2 pass flood. Turn-counter seam: census lines fired exactly once per finished turn in both smokes (2 in A before the stall, 3 in B), consistent with the claimed seam; the failure is coverage, not early engagement.

## Verdict — BARS MISS, DO NOT LAND

- fill < 10: missed on the pooled gate numbers (45.72 / 14.40). The mechanism's frozen-segment fill (~0.5–3 ms) shows the lever works in isolation; the gate grades the configuration as run.
- gpu_active rise < +5: missed in A (+6.89); B's inside-bar pool is a survivorship subset (the cost fled to width-2 passes) and cannot certify the bar.
- wall: A 2.09× worse; B's nominal 238.72 is not a completed-run number (3 of 5 turns, fourth stalled). Effective frozen throughput: ~0–4.88 tok/s vs 13.78 baseline.
- The code is CORRECT (Gate A bit-exact, off-knob identity holds) and stays on this branch for the record. The rejected object is the measured configuration (freeze after 2 prefill-dominated turns + 70/30 seed), not the freeze primitive. Any retry — freeze gated on decode-side warmup, or a decode-driven seed — is a new design decision for the driver/owner, not a gate fix-forward.
- Program state unchanged: main stays f52965474 (Step 1), 13.78 tok/s @131K. Step 3 is independent (branched from main) and proceeds to its own gate.
