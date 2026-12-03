# M1 Task 09 — S2: static VRAM arena, unified residency & lifecycle lock

Branch `feature/m1-substrate` (from `c203e8e6f`). Raw outputs banked in this directory
(`t09-*`). All GPU runs went through the gate wrapper (`M1T9` work order); every gate
result's `git_sha` was verified against the commit under test before its numbers were used.

**Verdict: GATE NOT PASSED — (a), (b), (c), (e) pass with the expert cache engaged;
(d) FAILS, and the failure is a real behavioral defect, characterized in §4(d).**
The lock mechanics are proven: the frozen arena's residency invariants hold exactly
(hash-stable, zero evictions, zero triplet mismatches, thousands of refused mutations).
But generations served by the frozen arena are degenerate — the S9a probe finds
NaN-contaminated logits on every turn — so the frozen configuration is not yet
behaviorally sound. No KILL criterion triggered (no OOM, no hit-rate regression, no
locked-arena mutation). The preflight repair (§1) is independent of the defect and
stands on its own.
Commits: `62833abe7` (smoke harness), `228d17dd5` + `82075c24e` (preflight repair),
`1a3160922` (S2 core), `f48bba4df` (triplet instrumentation), `1034971d2` (layer-uniform
seed floor + degraded tally leg), `9ba1ad930` (deferred unified seed sweep),
`d6e130786` (tally-guard repair), `5af512bfa` (sweep re-rank removal; comment-only vs
the tested `885e74c81`). Records + helper scripts committed separately.

---

## 1. The preflight problem — diagnosis (first work item)

Every server run for two days tripped `moe_cache_preflight` and disabled the expert cache,
forcing the CPU path. The arithmetic (Signal 2, 131K context, RX 9070 XT 16 GiB):

- Host expert bytes = 24,600.0 MiB. The preflight floor is 18% of that:
  **floor = 4,428.0 MiB**.
- Preflight declines when `avail = vram_free − (reserve 1,024 MiB + aux) < floor`.
- **Call #1** (model load, `src/llama.cpp`, `params.load_mtp`): aux is the flat default
  `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` = **3,584 MiB**. At that moment
  free = 8,905.6 MiB, so avail = 8,905.6 − 1,024 − 3,584 = **4,297.6 MiB < 4,428.0** —
  declines by **130.4 MiB** and latches `g_enabled = false`. The 3,584 MiB figure
  double-counts the draft model: its weights (2,562 MiB) are already resident and already
  netted out of `vram_free`.
- **Call #2** (~60 ms later, `common/common.cpp`): aux is the *derived* draft reserve =
  **1,017 MiB** (KV 57 + compute 768 + slack 192; log: "slab draft reserve derived …
  draft CONTEXT 1017 MiB"). On the same free figure: avail = 8,905.6 − 1,024 − 1,017 =
  **6,864.6 MiB ≥ 4,428.0** — the floor passes with 2,436.6 MiB to spare. The latch/floor
  section's own comment says a decline taken with the flat reserve "must not survive the
  real number". It survived anyway, because of **two stacked defects**:

  1. **The head early return (proximate blocker).** `moe_cache_preflight` returns `false`
     on `!g_enabled` immediately after `ensure_env()` — before the latch section. After
     call #1's decline, call #2 exits in two lines; the overturn logic is unreachable.
  2. **The missing restore.** Even if reached, the floor-pass path only returned `true`;
     nothing set `g_enabled = true` again (the only other assignment is in env parse).
     The backend wrapper acts on the return value and re-arms the slab, but every cache
     consumer keys on `g_enabled`.

**Conclusion: no floor-constant or arena-sizing change is needed.** The floor is correct;
the two-call protocol was broken. The repair is the two-part latch fix, isolated in its
own commits:

- `228d17dd5` — on the floor-pass path, if this call overturns an earlier decline, restore
  `g_enabled = true` and log the overturn at WARN.
- `82075c24e` — the head early return now stops only when preflight has never completed
  (`!g_enabled && !g_preflight_done`); `g_preflight_done` is set only inside the latch
  section, so operator disables and the shared-pool refusal still stop at the head.

Proof, in order: with only `228d17dd5` built, a stock run (no env) still declined and
never overturned (t09-stock run 2 — the negative evidence that exposed defect 1). With
`82075c24e` added, the same stock run logs the overturn, sizes a 3,891.8 MiB arena and
serves turn 1 at 378.4 prompt t/s (t09-stock run 3) vs 82.9 t/s cache-off. Forcing
`MOE_EXPERT_CACHE_AUX_RESERVE_MIB=1017` makes even call #1 pass, which is how the
baseline in §2 was measured on unmodified code.

## 2. Cache-engaged baseline (acceptance b reference)

Measured in this session block, 10-turn 131K smoke (`scripts/smoke-t09.ps1`), heat prior
restored from the same snapshot before every run:

| run | code | env | turns 2–5 hit rate | turns 2–10 |
|---|---|---|---|---|
| t09-base | main `c203e8e6f` | aux forced 1017 | **0.7219** | 0.7212 |
| t09-base2 | S2-core binary `1a3160922` | stock (no env) | **0.7060** | — |

base2 is the (e) configuration: final code lineage, no env — S2 inert, cache engaged via
the preflight repair. Hit rate = hits / (hits + colds + estimated fills) from the
GGML_CUDA_PROFILE=2 deltas; fills are estimated as fill bytes ÷ mean slice bytes
(349,866.67 B) because the profiler exports fill bytes, not a fill count. The (b)
reference used for the gate is the same-block **0.7060** (the 0.7219 on main code and
0.7060 differ because the heat prior file evolves between runs; the two measurements
bracket the baseline).

## 3. Implementation

All changes are in `ggml/src/ggml-cuda/moe-expert-cache.cu` unless noted. Nothing changes
when `GGML_MOE_STATIC_ARENA` is unset: every S2 path is gated on `g_static_arena`, and the
two preflight commits only alter the decline-overturn path (a stock run on main code with
the cache declined is the bug being fixed, not a behavior to preserve).

**The lock** (`1a3160922`, engagement reworked in `9ba1ad930`). Env `GGML_MOE_STATIC_ARENA=1`
(+ `MOE_EXPERT_SEED_HEAT_PCT`, default 70 in static mode). `g_arena_locked` engages from
`static_try_lock_locked()`, called at the first `moe_cache_pass_end` / `moe_cache_get_stats`
after sizing has latched — *not* at the end of the sizing pass, because turn 1's
prefill→decode drop and its re-arm cycle run after sizing and the seed must see the layout
they leave behind. Once locked:

- `moe_cache_evict_slab_range` refuses at its first statement (count + WARN + return 0).
  This single choke point covers all five `ggml-cuda-slab.cu` callers and the internal
  fault-injection caller; `ggml-cuda-slab.cu` needed no edit.
- `moe_cache_shrink_step` / `moe_cache_release_arena` return `false` at entry, which also
  neuters the `ggml-cuda.cu` OOM loop that calls them (no edit needed there; the loop is
  additionally unreachable under the slab).
- Demand fills stop in `access_locked`: a non-resident expert is served cold, never filled.
- Pass-end adaptation (`moe_cache_pass_end` → `adapt_pass_end_locked`) is skipped, and
  `adapt_commit_locked` drops any pre-lock queued swaps. `heat_observe` is statistics
  only and is deliberately not gated.

**Unified residency** (Step 2 salvage `101ce548a`, ported with the per-table → unified-layer
correction). During the seed, gate/up/down of a layer place the *same* experts into the
*same* slots: the ranking is summed over the sibling tables (`layer_seed_rank_locked`),
the slot cap is the layer minimum (`layer_min_slots_locked`), and the 70/30 blend runs at
that granularity — heat prior takes 70% of the layer's slots, the tally leg tops up the
remaining 30% into the slots after the heat prefix (serial fills with explicit
destinations; the batched placement queue always targets slots [0, k) and cannot express
the top-up). The invariant is *checked*, not assumed: `triplet_mismatch_locked()` walks
the slot map at lock time and on every `moe_cache_get_stats` call, and the per-turn WARN
line logs hash + triplet count + evictions + refused-operation counters.

Three seed defects were found and fixed on the way:

1. **Inline seeding cannot be layer-uniform** (`9ba1ad930`). Sibling tables reach their
   sizing-time seed calls with different geometry/data readiness, so per-table decisions
   diverge: the first static acceptance run froze **triplet_mismatch = 56** (layer 40's
   down table seeded 56 experts its gate/up siblings never got). Fix: in static mode the
   seed functions never run inline; they run once, in `static_seed_sweep_locked()`, when
   the lock engages, over the final layout. A multi-table layer whose unified rank is
   unavailable (a sibling lacks the prior, or the layer total is zero) **abstains as a
   whole** in both legs, and the layer-uniform seed-floor predicate
   (`layer_seed_floor_ok_locked`, `1034971d2`) makes a layer whose siblings straddle the
   slab seed floor abstain together.
2. **The tally leg was a silent no-op on this configuration** (`d6e130786`). Under the
   default staged prefill the tally hook in `moe_cache_update_host` never runs, so
   `t.prefill_count` is never allocated, and the seed's size guard returned before doing
   anything — in dynamic mode too (zero `prefill-seeded` lines in every log ever taken).
   In static mode an unallocated tally is now treated as an all-zero tally and the leg
   degrades to the heat rank's continuation (`1034971d2`); with a live tally it is used
   verbatim.
3. **Residency ceiling (a finding, not a defect).** The slab seed floor leaves 39 of 144
   tables unseedable: 13 layers × 3 roles (layers 0, 8, 9, 10, 17, 25, 28, 40, 41, 43, 45,
   46, 47) sit at/below the floor or straddle it. Under the freeze they stay cold for the
   whole run. The other 35 layers seed fully: 56 heat + 25 top-up = 81/81 slots
   (105 heat-seeded + 105 prefill-seeded lines in the verbose diag log, identical across
   the three roles of every seeded layer). This is the measured static-mode decode cost:
   tg ≈ 8.1–8.3 tok/s frozen vs ≈ 11.5–12.3 dynamic on the same smoke — the freeze is
   *correct* but at 15.8% residency (3,891.8 of 24,600.0 MiB) it pays for determinism with
   cold-path traffic. Not an M1 gate criterion; stated here so M2/M3 planning sees it.

**Known boundary.** `moe_cache_rearm` is not gated: the spec names evict/shrink/release
and adaptation, and refusing the turn-1 stand-down/re-arm risks OOM at the first 131K
decode (the KILL criterion). The lock therefore engages after that one cycle; the
turn-1 hash snapshot in §4 is taken after it, and turns 1–10 are then provably frozen.
A second boundary turned out to matter more: because sizing latches at the startup
probe, the lock engages *before the first prompt*, so the prompt itself is processed
under the freeze — the leading suspect for the (d) defect.

## 4. Acceptance (all with the expert cache ENGAGED)

**(a) 10-turn 131K smoke, `GGML_MOE_STATIC_ARENA=1` (t09-static4, `d6e130786`) — PASS.**
Turn-1 prompt 443.3 t/s (cache on). LOCKED line: 144 tables, 3,891.8 MiB,
triplet_mismatch = 0. Slot-map hash `9acf8d5aa64f59fa` identical at turns 1–10 (in-server
per-turn log and the harness's own hash agree); evictions = 0 on every turn;
triplet_mismatch = 0 on every turn. Refused operations by turn 10: 1,577,661 demand
fills, 4 slab evictions (the real reclaim path tried and was refused), 223,575
adaptation actions. Method for the triplet check: in-server validation pass over the
slot map (`triplet_mismatch_locked`), logged at lock time and per turn — not a
post-hoc reconstruction. **Caveat:** the residency invariants are exactly as specified,
but the generations served during this smoke are the degenerate ones characterized in
(d) — (a) proves the freeze, not the frozen model's output quality.

**(b) Hit rate — PASS.** Static turns 2–5 = **0.7164** ≥ same-block cache-engaged
baseline **0.7060** (t09-base2). Kill line (baseline −5%) was 0.6707. (For reference,
the earlier S2-core static run scored 0.7231 with a non-uniform seed; uniformity costs
nothing measurable here.) Hit counting is access counting and is not affected by the
(d) defect.

**(c) test-backend-ops MUL_MAT_ID — PASS.** `1085/1085 tests passed`, exit 0
(`t09-tbo.out`; device name on this HIP build is `ROCm0`).

**(d) S9a paired restarts (`GGML_MOE_STATIC_ARENA=1`) — FAIL (analyzer verdict
CONTROL-UNSTABLE), with a characterized defect.** The paired restarts are byte-identical
on all 3 turns and in the same (fast) regime — the determinism S9a exists to measure is
perfect, and better than the dynamic control, which diverges at token 11 (4307 vs 3349,
margins 0.39–0.57, itself CONTROL-UNSTABLE). The static verdict is driven solely by
`logits_finite = false` on every turn of both sessions: every sampled position's logprobs
are null (NaN) in the server response, and the generations degenerate (first token 14,
then the same token repeated; in the 10-turn smoke every turn's response hash is
identical, `c2aee277…`, where the dynamic run's hashes all differ). Isolation runs, all
on the final binary unless noted:

| experiment | result |
|---|---|
| static, staged cold ring off (`MOE_COLD_STAGE=0`) | still NaN |
| static, no blend top-up (`MOE_EXPERT_SEED_HEAT_PCT=100`) | still NaN |
| static, sweep pool re-rank removed (`885e74c81`) | still NaN |
| dynamic control (stock env) | finite; unstable by divergence instead |
| dynamic, seed-only residents via touch policy (`MOE_EXPERT_CACHE_TOUCH=1000000`) | finite (but converges toward full residency — a weaker control) |

Timeline evidence: sizing latches at the startup probe (0:09) and the lock engages at
0:26.6 — *before* turn 1's task starts (0:31.0) — so the entire prompt runs under the
freeze. Two suspects survive the isolation: (i) the prefill band's landing admissions
are blocked by the demand freeze for the whole prompt, corrupting the prompt's KV that
every later turn reuses; (ii) the sweep's seed fills (serial, at pass-end) vs sizing's
batched fills. Recommended direction for the follow-up: engage the freeze at steady
state (after the first full turn, the point Step 2's freeze used) and reconcile that
with the unified seed — or exempt prefill-band landing admissions from the freeze —
then re-run this acceptance. Until then the static arena must not be used for
generation, and M2/M3 work must not build on the frozen path.

**(e) Stock config — PASS by construction + measurement.** t09-base2 is the S2 binary
with no env set: S2 machinery is inert, the cache engages via the preflight repair, and
the run is indistinguishable from main-code behavior (turns 2–5 = 0.7060, inside the
0.7060–0.7219 bracket of the two cache-engaged measurements; startup logs differ only
by the overturn WARN, which *is* the repair working).

## 5. Mechanics notes

- Two gate requests early in the session reported verdict RAN with elapsed 0: a relative
  `script` path (the wrapper requires an absolute path; the script's own output lands in
  `gate-results\<WO>-<step>-<ts>.log.out/.err`, not the main log) and a diag script
  pointing at a non-existent `llama.cpp\build\bin`. Both runs were void and re-run.
- The smoke harness appends to its turns/profiler JSONL; reusing a tag mixes runs. Every
  run here used a fresh tag (the one accidental re-run of t09-static3 is noted in its
  gate results; its rows were not used).
- The heat-prior snapshot used for run-to-run comparability is banked next to the model
  as `Signal-2-Flash-Next-Gyro-S-TQ1_0.moe-heatmap.t09snap`; it was restored before every
  controlled run.
