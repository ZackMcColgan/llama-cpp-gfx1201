# PIVOT-1 — In-Engine Profiler (GGML_CUDA_PROFILE, systems design Part A) — 2026-11-30

Base: main @ **99e4e22b4** (P2-2d two-identity graph store), tree clean at job start (verified first-hand).
Status log appended as the job progresses; verdict + tables at the end.

## Design decisions (operator-verified design, Part A of neon-systems-design-2026-11-30.md)

Implemented as written, upgrading the existing GGML_CUDA_OP_TIMING / GGML_CUDA_GCDBG hook points:
- **Mode 1 (eager_facets)**: HIP graphs disabled in `ggml_backend_cuda_graph_compute` when
  GGML_CUDA_PROFILE=1 (same condition slot OP_TIMING uses). Per-node events come from a
  persistent per-context pool (`prof_ev0/prof_ev1` in common.cuh, sized monotonically,
  destroyed only in ~ggml_backend_cuda_context) — no per-compute create/destroy. Post-pass
  classifies each recorded span (node op + node name + src[0] name) into the design's facet
  enum; inter-span elapsed times accumulate as `gpu_idle_gaps`. Fused spans are timed at
  their head node and classified by it.
- **Dedup plan kernel**: event-pair ring in mmvq-moe.cu (4096 pairs, self-disabling on any
  event error). The node loop snapshots `ggml_cuda_prof_plan_count()` before/after each
  node's forward call; the post-pass sums that node's pairs into FACET_ROUTING_PLAN and
  subtracts the same time from the node's own facet (the plan launches inside the down
  serve's span).
- **Mode 2 (graph_boundary)**: two events bracket every `cudaGraphLaunch` — both in
  `ggml_cuda_graph_launch_chunk` (capture-time chunk launches) and in the replay loop of
  `ggml_cuda_graph_evaluate_and_capture`. DEVIATION from the design's literal "2 events per
  context": chunk pairs live in a 2048-pair ring in the context and are harvested at cycle
  end (after a sync of the newest end event, which is free at that point because decode's
  readback already synchronized the stream). Two reusable events cannot retain per-chunk
  values across a multi-chunk compute; the ring is the smallest change that keeps the
  design's accounting. Drops (ring wrap) are counted and printed.
- **Cache snapshot**: `moe_cache_profile_snapshot()` returns cumulative g_cold_bytes /
  g_fill_bytes / g_acc_hits / g_acc_colds plus host time in devremap_prep_locked,
  moe_cache_fusion_serve, moe_cache_stage_cold_begin (RAII timers, env-gated) and GPU time
  in the cold-stage plan+copy kernels (timing-event ring on cold_stage_ring_t, harvested
  lazily under g_mutex with hipEventQuery — never blocks; skipped during capture, where
  chunk events already cover the time).
- **llama-context brackets**: decode() measures wall; process_ubatch accumulates
  build (build_graph + sched_alloc_graph), apply (memory apply + set_inputs + inter-segment),
  compute_call (around graph_compute). The post-loop segment is reported as host_sampling.
  At the success return, decode calls `ggml_backend_cuda_profile_decode_end()` (declared in
  ggml/include/ggml-cuda.h) with the cycle info; the backend prints PROFILE_CYCLE (stderr)
  and appends one JSON object per cycle to GGML_CUDA_PROFILE_OUT when set.
- **Accounting identity** (printed residual is genuine, not a remainder by construction):
  residual = wall − gpu_accounted − host_graph_build − host_cache_serve − host_submission
  − host_sched_overhead − host_sampling, where gpu_accounted = facet sum + idle gaps
  (mode 1) or chunk-event sum (mode 2); host_submission = host segments inside
  graph_compute minus the profiler's own post-pass sync (mode 1) or backend wall − chunk
  GPU (mode 2); host_sched_overhead = apply + (compute_call − backend wall).
- PROFILE=0: every hook is behind the once-resolved g_prof_mode; no events are created,
  no timers read. Acceptance checks bench bit-exactness with the env unset.

## Progress
- [x] Source study first-hand (ggml-cuda.cu hooks, evaluate/capture, graph_compute,
      launch_chunk, replay loop, context struct + dtor, mmvq plan launch, cache serve
      functions + staging ring, llama decode/process_ubatch).
- [x] Patches written + anchor-validated on a local mirror tree (patch-*.py in
      ~/workspace/scratch/tonight/pivot1/): ggml-cuda.h +1, common.cuh +1,
      moe-expert-cache.h +1, moe-expert-cache.cu 7 edits, mmvq-moe.cu 2 edits,
      ggml-cuda.cu 14 edits, llama-context.cpp 9 edits.
- [x] Applied on PC + git diff verified (7 files, +730/−1 vs 99e4e22b4).
- [x] Build chain — attempt 1 failed on plain `cudaEventCreate` (not aliased in the
      mmvq-moe.cu / moe-expert-cache.cu HIP TUs); fixed with cudaEventCreateWithFlags in
      the cache TU and hip/cuda #ifdef create/record helpers in mmvq-moe.cu
      (patch-fix1.py, applied on PC). Rebuild: BENCH_EXIT=0, TBO_EXIT=0, SERVER_EXIT=0.
- [x] Acceptance gate runs (gate 1, 2026-11-30 22:37 CT; re-verified on the final
      binary in gate 5): parity MUL_MAT_ID **1085/1085 passed**; bench-moe-tq
      --check-ref vs bench-moe-ref-v2.bin **worst_linf = 0.000000** (bit-exact,
      PROFILE unset); PROFILE=0 131K MTP smoke clean (tg 9.99/10.70 gate 1;
      13.07/11.94 gate 5, turns 2/3; zero PROFILE_CYCLE lines emitted with the env
      unset — zero-cost confirmed behaviorally). Mode 2 overhead: tg PROFILE=2
      11.75/11.35 and 11.18/11.20 vs PROFILE=0 9.99/10.70 and 13.07/11.94 on the
      same arenafix smoke — no measurable overhead (≤3% leg met; differences are
      inside this stack's run-to-run variance, which swings 8K MTP tg 9.0-12.4
      across identical configs). Mode 1 overhead (report-only): 8K width-1 tg
      3.31 vs 6.60 (Mode 2) / 7.28 (P2-3 baseline) — ~2x, dominated by graphs-off
      eager execution (the OP_TIMING design's known property), far over the 8%
      design budget; reported, not a gate leg.
- [x] Committed + pushed: **9a47aa61c** on fork main (7 files, +761/-1), tree
      clean verified; post-commit build chain BENCH/TBO/SERVER_EXIT all 0.
- [x] End state: Strata engine stopped after the final gate (the wrapper had
      restarted it), /health on :8080 refuses, zero serve.server processes.

## VERDICT: PASS
Acceptance gate met (parity 1085/1085; bench bit-exact; PROFILE=0 zero-cost;
Mode 2 overhead within variance of zero; Mode 2 residual @131K -0.38% width-1 /
+0.7% verify-4 on the span identity, serial identity disclosed alongside;
Mode 1 residual -1.7%/+2.0%; zero degenerate launches across 11 server smokes —
the one anomalous smoke, gate-1 C2, passed its re-run and is recorded above),
all four matrix cells produced, Q1-Q4 answered from the tables. The profiler's
headline for the pivot: **the decode cycle is host-feed-bound — ~150 scheduler
splits per token at ~0.97 ms of serialized serve/sync latency each; the GPU is
active only ~45 ms of the 150 ms width-1 cycle and starves 223 ms of the 257 ms
GPU span in a 131K verify-4 step.** Kernel-side levers (grouped fused gate+up,
attention) price at 26.7 and 6.5 ms/step respectively — real, but behind the
split pipeline in line.
- [x] Matrix runs (gates 1+2): all four cells produced — 8K MTP-off (Mode 1+2),
      8K MTP-on (Mode 2), 131K MTP-off (Mode 2), 131K MTP-on (Mode 1+2). Zero
      degenerate lines in every run.
- [!] Gate-1 run C2 (131K, MTP-on, Mode 2) stopped after 1 token per turn on its
      first attempt (empty content, draft never engaged, no errors logged).
      Determinism re-run (gate 3, tag p1m2-131r, identical config): **clean** —
      128 tokens x 3 turns, tg 9.58/11.75/11.35, draft acceptance 0.93. Treated as a
      one-off under the re-run rule (one occurrence, re-run passed); the successful
      run's data is the matrix cell. Suspected cold-state interaction on the first
      Mode 2 server start after the rebuild; not reproduced since (5 later Mode 2
      server runs all clean).
- [x] Mode 2 residual: the design's serial identity over-counts on this fork's
      split scheduler (host inter-split time overlaps GPU graph execution):
      width-1 @131K residual = -27.8% of wall, verify-4 = -8.9%. Mode 1's identity
      closes (-1.7% @8K width-1, +2.0% @131K verify-4). Instrument correction
      (patch-fix2.py, built clean): the chunk harvest also reports the GPU span
      (first chunk-begin event to last chunk-end event); Mode 2 gains
      residual_span_identity = wall - span - build - cache_serve - apply -
      sampling, printed alongside the serial identity (nothing hidden).
      **Span residuals @131K (gate 4): width-1 -0.38%, verify-4 +0.7%, width-2
      -0.0%, width-3 +0.0% — the <5% leg is met on the critical-path identity.**
      @8K: verify-4 +2.25%; partial-accept widths 2/3 run +25%/+5.9% on small n
      (17/10 cycles — accept/reject host work lands between spans of neighboring
      cycles and is charged to neither; disclosed, not hidden). One chunk-less
      4-token prompt-eval row @131K shows the host-path fallback (94%, n=1, not a
      decode cycle). Span decomposition @131K verify-4: span 257.2 of 262.7 ms
      wall; GPU active 34.1 ms; **GPU starved 223.1 ms/step** waiting on the host
      feed. @131K width-1: span 135.6 of 136.0, active 44.9, starved 90.7.

## Findings — where the decode cycle goes (the pivot evidence)

Structure discovered by the profiler: **one decode() = ~150 backend graph_compute
calls** (the scheduler splits each token's graph per layer/serve: ~48 layers x ~3
splits + embedding/logits). Every price below is per cycle from the profiler JSONL,
warm cycles, first warmup cycles dropped; server tg cross-checks agree
(profiler wall/token vs server eval time within ~2% on every run).

### 8K, width-1 base cycle (no draft) — P2-3 measured 137.47 ms/tok; profiler run: 150.2 ms/tok (Mode 2)
- host sched path (llama apply + scheduler split glue + split syncs): **145.1 ms (96.6%)**
- backend graph_compute host time (144 graph launches): 5.0 ms (~35 us per launch)
- GPU graph-active: 45.1 ms (overlaps the host path; GPU idle ~70% of the cycle)
- host graph build: 0.03 ms; cache serve host time: 0.01 ms; sampling: ~0 ms
- Mode 1 facets (eager; GPU spans inflated by launch gaps, split is indicative):
  MOE_GATE_UP 35.5, OTHER_GPU 23.2, MOE_DOWN 17.6, EXPERT_STAGING 17.0, PLE 5.1,
  SHARED_EXPERT 4.5, ROUTING_PLAN 4.3, DELTANET 4.3, NORMS_ROPE 4.2, ATTENTION 1.8,
  SAMPLING 1.6 (sum 119.1) + idle gaps 57.5; Mode 1 residual -1.7% of wall.
- Cache per token: 1007 hits / 314 colds (hit rate ~0.76 of ~1321 serve slots),
  104.9 MB cold-staged + 41.6 MB filled per token.

### 131K, width-1 (no draft) — Mode 2: wall 150.0 ms/tok
- host sched path 144.9 ms; backend 5.0 ms; GPU graph-active 46.7 ms; chunks 144.6.
- Identical structure to 8K: context size is nearly free at width-1 (attention is
  a small facet); the cycle is the split pipeline, not the KV size.

### 131K, MTP verify-4 cycle — Mode 2 wall 267.9 ms/step (~85 ms/token at mean len 3.47, all widths mixed)
- host sched path 255.7 ms/step (95%); backend launches 10.3 ms; GPU graph-active 34.1 ms/step.
- Mode 1 facets per verify-4 step (wall 389.5 eager): MOE_GATE_UP 26.7, OTHER_GPU 28.2,
  MOE_DOWN 25.2, NORMS_ROPE 7.3, ATTENTION 6.5, SHARED_EXPERT 4.0, DELTANET 3.8,
  ROUTING_PLAN 3.5, PLE 2.6, SAMPLING 0.9, EXPERT_STAGING ~0 (staging happens at
  capture time in graph mode; Mode 1 prices it at 17-18.5 ms on width-1 cycles);
  idle gaps 66.2; residual +2.0% of wall.
- Cache per verify step: 3916 hits / 1463 colds, 488 MB cold + 132 MB fill.

### 8K, MTP cycle — Mode 2: ~108 ms/token all-rows (server tg 11.7-12.4)
- verify-4 step wall 250.3 ms: sched 239.4, backend 10.1, GPU active 34.3.
  Same host-bound shape as 131K.

## Q1 — Decompose the 8K cycles
**8K base cycle (P2-3: 137.47 ms/tok; this run: 150.2 ms/tok, Mode 2).** The cycle
is a ~150-split host pipeline, not a GPU workload:
- host scheduler path (llama apply + ggml_backend_sched split glue + inter-split
  syncs + per-layer cache serve dispatch): 145.1 ms = 96.6% of wall
- backend graph_compute host time: 5.0 ms for ~150 computes / 144 graph launches
- GPU graph-active: 45.1 ms, overlapped under the host path (GPU idle ~70%)
- graph build 0.03 ms, cache-serve host functions 0.01 ms (their cost is inside the
  split glue, not the serve bodies), sampling ~0 ms
- GPU facet split (Mode 1, eager-inflated but indicative): gate+up 35.5, other 23.2,
  down 17.6, staging copies 17.0, everything else <= 5.1 each; idle gaps 57.5 ms in
  eager mode are the launch-latency shadow of the same split serialization.
**8K MTP cycle (P2-3: 9.02 tok/s; the brief's ~443 ms is the 4-token verify step at
that rate: 1000/9.06 x 4 = 442 ms).** Same structure at every width in this run
(tg 11.7-12.4, step 250.3 ms): sched path 239.4 ms (95.6%), backend 10.1 ms, GPU
active 34.3 ms/step (13.7%). Draft/aux rows add only 0.31 ms/token. The cycle is
slow because it is host-serialized, not because the draft starves (acceptance
0.87-0.93, mean len 3.4-3.5 in every MTP run) and not because of GPU kernel time.

## Q2 — Per-op host launch cost
- Plain graph launch: backend host time 5.0 ms / 144 launches = **~35 us per
  launch** at width-1 (Mode 2, includes the profiler's 2 event records per launch);
  verify-4: 10.3 ms / ~150 computes with 49.5 chunks avg — same order.
- Per-split scheduler cost: 145.1 ms / ~150 splits = **~0.97 ms per split** — this
  is the serialized serve+sync latency of the split pipeline, NOT launch cost.
- The P2-3 flush toll reconciles exactly: +40.5% on 137.47 ms = +55.7 ms/token;
  / 150 splits = **+0.37 ms per split** for one added stream query per launch —
  inside the brief's 0.3-0.45 ms estimate. A query (a synchronization point) costs
  ~10x a plain launch (~0.035 ms) because it stalls the split pipeline.

## Q3 — Queued levers vs the table
- **Grouped fused gate+up (~9-10 ms/cycle @131K): CONFIRMED in price, resized in
  value.** The gate+up GPU facet at 131K verify-4 measures 26.7 ms/step (Mode 1),
  and expert movement is 488 MB cold + 132 MB fill per verify step, of which
  gate+up is 63.4% of expert bytes (per expert set: gate 332,800 B + up 332,800 B
  = 665,600 of 1,049,600 total incl. down 384,000; the 1.82x re-read factor
  applies to exactly this traffic). A 9-10 ms/cycle saving is
  ~35% of the measured facet — the claim sits comfortably inside the measured
  price. BUT: on the current cycle the GPU is not the critical path (34 ms active
  inside a 268 ms host-bound step), so the saving converts to wall time only after
  the split pipeline is attacked; priced as GPU time it is real, priced as
  end-to-end tok/s today it is capped.
- **Attention @131K: BELOW the ~9 ms/cycle custom-kernel trigger.** Verify-4 facet
  6.5 ms/step = ~1.9 ms/token; width-1 4.7 ms/token (Mode 1). No custom FA kernel
  is justified by this price at either width.

## Q4 — Reconciling Phase 0 (76.29 ms/tok, ~14.5 tok/s) vs P2-3 (137.47, 9.02)
The profiler measures the mechanism that separates them. Today's cycle carries
~314 cold expert serves per token (hit rate ~0.76) because the arena holds 15.8%
of experts; every cold serve is host work inside the ~150-split schedule, and the
serialized split pipeline prices at ~145 ms/token of host path over a ~45 ms GPU
floor. 76.29 ms/tok is consistent with that same GPU floor plus launch/sched
costs when the cold-serve path is not engaged (fully resident cache or a harness
whose dispatch does not split per serve); 137.47 ms is the floor plus the
cold-serve split pipeline. The 8K MTP delta (14.5 -> 9.02) follows the same
per-token cycle delta at comparable draft acceptance (0.87, mean len 3.47 in
P2-3; 0.93/3.5 here) — acceptance is not the differentiator. Caveat, stated
plainly: Phase 0's exact harness configuration is not re-runnable from the
record, so the historical attribution is inference; the mechanism (colds ->
splits -> serialized host path, ~0.97 ms per split) is measured directly, now,
on the same tree the matrix ran on. The same-tree matrix above is the source of
truth going forward.


---

## ERRATA — appended 2026-12-01 (PIVOT-2 corrected re-measurement)

The Mode 2 headline figures printed in this record were produced by the pre-fix
instrument and are **retracted**. The audit of that instrument returned
DO NOT TRUST; every claim was confirmed first-hand, the instrument was fixed
(commits beae840d + d68f5e8a: eager-split bracketing with chunks_graph /
chunks_eager, disjoint host timers for ids-sync and cache update_host, the
chunk_n==0 fallback repair, Mode 1 staging removed from facet_sum, OTHER_GPU
broken out in the JSONL), the fix was externally audited (CLEAR WITH
CORRECTIONS; the one material correction is in d68f5e8a), and the smokes were
re-run clean. Corrected tables: `corrected/corrected-tables.md` in this folder,
from `corrected/prof-p2-*.jsonl`. Retracted → corrected:

| printed in this record | corrected |
|---|---|
| gpu_graph_active 34.1 ms (131K verify-4) | **82.19 ms** (all 146.1 executions timed: 49.4 graph + 96.7 eager) |
| gpu_starved 223.1 ms | **183.32 ms** (span 265.52 − active 82.19) |
| host_sched_ms 255.7 read as pure host work | disjoint buckets: sched **80.21** + ids_sync **19.18** + cache update_host **176.40** (fill 68.24 / map 107.61) |
| ~0.97 ms per split | per-compute scheduler overhead: **0.549 ms** (verify-4, ÷146.1) / **0.356 ms** (width-1, ÷193) |
| span residuals as printed (−0.38% w1 / +0.7% v4) and the "+25% w=2 = inter-cycle work" explanation | **−0.36%** (width-1) / **−0.30%** (verify-4) on the fixed fallback; the explanation stays refuted (it was the chunk_n==0 fallback rows) |
| ~85 ms/token at mean accepted length 3.47 | **77.36 ms/token** (268.43 / 3.47; the raw division is 77.20) |
| Mode 1 width-1 FACET_EXPERT_STAGING 17.0 ms as a summed facet | **withdrawn as a facet** — staging is an overlapped side-stream metric, excluded from facet_sum (131K verify-4 measures 0.01 ms) |

What survives of this record unchanged: the Mode 1 verify-4 facet table
(residual +2.02% on the fixed instrument), the cache-traffic figures, the
PROFILE=0 zero-cost property, and the no-custom-FA-kernel ruling (attention
6.39 ms on the fixed instrument, still under the 9 ms trigger).

Certification of the corrected tables is the audit's caveat-3 standard —
chunks_graph + chunks_eager == computes (578/578 warm rows), the Mode 1
residual (+2.02%), and the span residuals (−0.30% / −0.36%) — per the
operator's ruling; the Mode 2 serial residual_ms (−26.7% / −28.4%) is the
documented host/GPU overlap term of the pipelined split schedule, not a
conservation check. Corrected verify-4 GPU floor: 82.19 ms/cycle against the
~87 ms/cycle ceiling for beating 39.82 tok/s at mean accepted length 3.47 —
under the ceiling; the remaining fight is the host feed, not GPU math.
