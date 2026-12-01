# Route-#2 Step 5 (G3 small-op fusions) — gate record

Date: 2026-12-01 (campaign Phase 3). Branch `review/step5-small-op-fusions`,
code commit `5379b1b91bba595c3aa29f8a0a77943678156fff`
(`perf(qwen4exp): eliminate ple_conv1d per-tap layout copies behind GGML_MOE_NO_PLE_LAYOUT_COPY`;
fusion 1 `063aae208`, fusion 2 `2de52d8e9`),
based on main `f529654743f1b3c0c17c6e017b593e6c279e201b` (Step 1 state).
All gate result JSONs below were verified: `git_sha == 5379b1b91bba595c3aa29f8a0a77943678156fff`.

**VERDICT: DO NOT LAND. Banked on this branch.** All three fusions fail on
measurement: fusion 2 crashes the server at startup with its knob on
(reproduced alone, twice, same assert); fusions 1 and 3 each save < 1.0 ms of
OTHER_GPU in isolation (0.38 / 0.57 ms) and the combined arm saves 0.66 ms
against a bar that needed ~9 ms; wall is identical to the same-gate control
(−0.01 ms). Gate A passed and the off-knob code is clean, but there is no
measured benefit to land.

## Driver audit verdict (first-hand, Dec 1 ~4:15 PM CT)

CLEAR WITH NOTES. (1) Verify-band row concat (GGML_MOE_BATCH_TINY_MULMAT,
default off) — the new ksplit dispatch branch cannot collide with the GDN
epilogue: GDN launches carry gdn_gate_seg >= 0 and are dispatched by the
explicit early branch before the new branch is evaluated; partner-op guards
are conservative. (2) SCALE+MUL fuse (GGML_MOE_FUSE_SCALE_MUL, default off,
tried last in try_fuse) — both orders handled; broadcast logic declines
unless the designated full operand is dst-shaped; overlap rules conservative.
(3) ple_conv1d layout-copy elimination (GGML_MOE_NO_PLE_LAYOUT_COPY, default
off) — the transposed layout is arithmetically equivalent to the per-tap path;
n_seqs>1 still materializes. All three knobs default off; off-knob paths are
the original code. NOTES: (a) cat_stride_col_dst also changes GDN verify
segment writes — semantically the correct per-tensor stride; the corrected
token instrument arbitrates. (b) SCALE+MUL may differ from the two-kernel
path in the last FP bit (compiler contraction) — if the token instrument
shows a consistent-position cross-arm divergence, attribute per-fusion.

Binary freshness was verified by the coordinator before gating: all three
knob strings are present in the 4:13 PM build (`GGML_MOE_FUSE_SCALE_MUL` and
`GGML_MOE_BATCH_TINY_MULMAT` in `ggml-hip.dll`; `GGML_MOE_NO_PLE_LAYOUT_COPY`
in `llama.dll`); builder build exits BENCH/TBO/SERVER all 0.

## Gate A (knobs off) — PASS

Result `R2S5-gateA-20261201-162551.json` (121 s, pre_vram 2266 MiB):
test-backend-ops parity **1085/1085**; bench-moe-tq vs `bench-moe-ref-v2.bin`
bit-exact — check-ref **0.000000 on all four shapes, worst_linf 0.000000**.

## Token identity (corrected instrument, temp 0, seed 42) — FUSION 2 KILLED BY CRASH; F1/F3 DIVERGE, DRIVER RULING OWED

Runs are 3 turns each, 128 tokens, graceful stops, 0 degenerate lines.
Full per-turn completion texts saved under `aplus-s5-id-*-turn*.txt` on the
coordinator's machine (hashes below are SHA1(content)[0:10]).

| run | knobs | turn hashes | outcome |
|---|---|---|---|
| id-off1 | all unset | 0ABBBDC886 / CBE55D64D8 / 0ABBBDC886 | control session 1 |
| id-off2 | all unset | 0ABBBDC886 / 1FA12AAE3C / 0ABBBDC886 | control session 2 |
| id-on1 | all =1 | NOSTART (57 s) | server crash, see below |
| id-f1 | FUSE=1 only | 5B1F689997 / 3AF58C8922 / 95BA513B6A | runs; diverges, see below |
| id-f2 | BATCH=1 only | NOSTART (57 s) | crash reproduced alone |
| id-f3 | NOPLE=1 only | 54820800B2 / 54820800B2 / E543AFA2D8 | runs; diverges, see below |
| id-f13 | FUSE=1, NOPLE=1 | D377C04939 / D377C04939 / D377C04939 | runs; bit-stable in-session |

### Fusion 2 crash (deterministic, twice)

With `GGML_MOE_BATCH_TINY_MULMAT=1` (alone, and with all three knobs on)
llama-server dies during startup graph building, before health:
`ggml/src/ggml-cuda/mmvq.cu:1953: GGML_ASSERT(ids || dst->ne[1] == 1 ||
(fusion->gdn_gate_seg >= 0 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE)) failed`.
Model load itself completes (draft loaded, slab init, threadpool init); the
assert fires in graph building. The new row-concat try_fuse is entered for a
plain MUL_MAT with `ne[1]` in 2..8 and no ids / no GDN segment — a shape the
old path handled without asserting. The audit's no-collision reasoning
covered GDN launches; this is a non-GDN, non-ids MUL_MAT reaching the new
branch. **Fusion 2 is KILLED and must not be landed; any retry must gate the
try_fuse on ids != nullptr (or route the non-ids case to the old path) and
re-prove startup.**

### Fusion 1 and 3 divergence localization (first-divergence chars vs off1-turn1)

Off control: byte-stable across restarts on turns 1 & 3 (hash 0ABBBDC886 in
both sessions); turn 2 flips at **char 520** in both sessions (reproducible
near-tie — restart noise lives at 520, turn 2 only).

- **Fusion 1:** diverges at **char 229** on turns 1 & 2, char 422 on turn 3.
  At 229: OFF "Odd-numbered sections (1, 3, 5, 7, ...): Technical
  explanations about mixture-of-" vs F1 "Odd-numbered sections: Technical
  explanations about mixture-of-experts routing, s". The last-bit
  contraction difference the audit predicted (note b).
- **Fusion 3:** diverges at **char 49 on all three turns**. At 49: OFF
  "wants me to read through this large document and summarize its main
  technical themes in th" vs F3 "wants me to read through this entire
  document and then summarize its main technical themes". The transposed
  layout is NOT bit-identical in practice (summation-order change).
- **Combined f1+f3:** diverges at **char 229 on all three turns**,
  bit-stable within its session — the fusion-1 signature dominates.

Under the corrected instrument a cross-arm divergence is a kill only if (a)
the same-arm restart control is byte-stable AND (b) the divergence is at a
consistent position. Strictly, (a) fails (turn 2 flips), which would read
INSTRUMENT-NOISE — but the f1/f3 divergences sit at 229/49 on turns 1 & 3,
where the control IS byte-stable across restarts, and at different positions
than the restart noise (520, turn 2 only). The coordinator did not call this
unilaterally; **the driver's ruling (kill vs noise, per fusion) is owed and
is recorded here as pending**. It does not change this phase's disposition:
the numeric bars already fail, so nothing lands either way.

## Profiler smokes — Mode 1 OTHER_GPU (bar <= 23.0)

Aggregation (calibrated against `results/2026-11-30-pivot/corrected/`):
mode=1/width=4 rows, drop first 4, pair consecutive rows into verify cycles,
mean per cycle; OTHER_GPU = facets_ms[10] (enum order verified by
value-match against the published table: idx1 MOE_GATE_UP 27.09, idx2
MOE_DOWN 25.62, idx3 ROUTING_PLAN 3.45, idx5 DELTANET 3.81, idx8
SHARED_EXPERT 3.94). Calibration: this method reads OTHER_GPU 28.59 on the
Nov 30 file vs the published 28.30 (+1.0%); all gate comparisons are
same-method, so the offset cancels. (graph_active_ms is 0 in Mode 1 rows —
eager mode — so it is not reported here.)

| run | n | wall | OTHER_GPU | facet sum | saving vs ctl |
|---|---|---|---|---|---|
| m1-ctl-a (all 0) | 124 | 341.82 | **32.06** | 112.99 | — |
| m1-f1 (FUSE=1) | 127 | 321.93 | 31.68 | 110.87 | **0.38 ms — KILL (< 1.0)** |
| m1-f3 (NOPLE=1) | 111 | 316.04 | 31.49 | 111.35 | **0.57 ms — KILL (< 1.0)** |
| m1-on-a (FUSE+NOPLE) | 120 | 324.82 | 31.40 | 109.95 | 0.66 ms combined |

Bar: OTHER_GPU <= 23.0 — **MISS** (31.40). The design expected 4–7 ms from
SCALE 2.29 + MUL 1.07 + MUL_MAT 12.40 + copies ~0.66; the measured combined
saving is 0.66 ms. Note the control itself reads 32.06 today vs the
published 28.30 — the facet level drifts run to run on content (same-gate
control is the honest reference; the required drop from today's control
would have been ~9 ms). The Mode 1 wall also falls in every on-run
(321.93 / 316.04 / 324.82 vs 341.82 control) — an eager-mode artifact of the
changed content, not a serving win (see Mode 2).

The f2 Mode 1 run was not attempted: the fusion crashes the server at
startup in any configuration, so it would NOSTART identically; the two
identity NOSTARTs are the evidence.

## Profiler smokes — Mode 2 wall (bar: improves)

Aggregation: mode=2/width=4 rows, drop first 4, pair consecutive rows into
verify cycles, ratio-of-means (Phase 1 method, calibrated).

| run | n | wall | host_sched | host_update (fill/map) | ids_sync | gpu_active | computes | hit |
|---|---|---|---|---|---|---|---|---|
| ctl-a (all 0) | 130 | 212.97 | 161.83 | 38.73 (37.98/0.34) | 17.86 | 79.38 | 147.1 | 0.741 |
| ctl-b (all 0) | 121 | 202.56 | 155.04 | 34.58 (33.84/0.35) | 17.68 | 77.26 | 147.1 | 0.763 |
| control combined | 251 | **207.95** | 158.56 | 36.73 | 17.77 | 78.36 | 147.1 | 0.752 |
| on-a (FUSE+NOPLE) | 141 | 209.10 | 157.64 | 38.46 (37.66/0.35) | 17.78 | 79.27 | 147.1 | 0.752 |
| on-b (FUSE+NOPLE) | 137 | 206.75 | 152.60 | 41.24 (40.43/0.36) | 17.72 | 78.49 | 147.1 | 0.746 |
| on combined | 278 | **207.94** | 155.16 | 39.83 | 17.75 | 78.89 | 147.1 | 0.749 |

Wall delta on-vs-control: **−0.01 ms — identical**. Nominally below the
official 251.78 baseline, but the same-gate control sits at 207.95 (Phase
2's control was 225.29 — the control level itself drifts ~17 ms gate to
gate on content), so there is no attributable improvement. All other deltas
are inside the control spread (control wall spread 5.1% between ctl-a/b).

## Bars (pre-registered)

- OTHER_GPU <= 23.0: **MISS** — 31.40 (f1+f3), 32.06 control
- Wall improves: **MISS as graded** — 207.94 vs 207.95 same-gate control
  (nominally under the official 251.78 only because the control drifted)
- Per-fusion isolated saving >= 1.0 ms: **MISS both** — f1 0.38, f3 0.57
- Gate A clean: PASS — 1085/1085 + bit-exact 0.000000
- Token instrument: f2 KILLED by crash; f1/f3 divergence ruling owed (above)

## Result files (all git_sha-verified to 5379b1b91)

- Gate A: `R2S5-gateA-20261201-162551.json`
- Identity: `R2S5-idOff1-20261201-162924.json`,
  `R2S5-idOff2-20261201-163353.json`, `R2S5-idOn1-20261201-163826.json`
  (NOSTART), `R2S5-idF1-20261201-164147.json`,
  `R2S5-idF2-20261201-164616.json` (NOSTART),
  `R2S5-idF3-20261201-164849.json`, `R2S5-idF13-20261201-165347.json`
- Mode 1: `R2S5-m1CtlA-20261201-170009.json`,
  `R2S5-m1F1-20261201-170654.json`, `R2S5-m1F3-20261201-171355.json`,
  `R2S5-m1OnA-20261201-173125.json`
- Mode 2: `R2S5-smkCtlA-20261201-172045.json`,
  `R2S5-smkCtlB-20261201-172527.json`, `R2S5-smkOnA-20261201-173808.json`,
  `R2S5-smkOnB-20261201-174350.json`

## Disposition

Banked on `review/step5-small-op-fusions` (this record commit on top of
5379b1b91). Main unchanged at f52965474; end state remains 251.78 ms /
13.78 tok/s. The three fusions are all killed (f2 by crash, f1/f3 by the
< 1.0 ms isolated-saving rule); the branch is retained as the banked record
of the measurement, not as landing material. Follow-ups for the driver, in
order: (1) rule the f1/f3 token-identity question (kill vs noise) for the
record; (2) the OTHER_GPU design model is falsified at this scale — the
326 tiny MUL_MAT launches were expected to cost 12.40 ms, but eliminating
~157 of them (f2, had it run) plus the SCALE/MUL and copy fusions moves
OTHER_GPU by 0.66 ms combined, so the launch-elimination premise is wrong
in the serving configuration (launches overlap the host-bound pipeline and
do not surface in wall or in the facet); any G3 retry starts from a
per-launch attribution in the serving configuration, not from the Mode 1
other_top table; (3) the f2 assert is a one-line-class fix (gate the
try_fuse on ids != nullptr) if the batching idea is ever retried.
