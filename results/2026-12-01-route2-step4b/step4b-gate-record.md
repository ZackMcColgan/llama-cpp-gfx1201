# Route-#2 Step 4B (3B layer-coalesced splits) — gate record

Date: 2026-12-01 (campaign Phase 2). Branch `review/step4b-coalesced-splits`,
code commit `51ec248c8b1400b38622d4e4073dac6527a40b45`
(`perf(sched): opt-in MoE split coalescing, hoisted input sync, pinned ids buffer`),
based on main `f529654743f1b3c0c17c6e017b593e6c279e201b` (Step 1 state).
All gate result JSONs below were verified: `git_sha == 51ec248c8b1400b38622d4e4073dac6527a40b45`.

**VERDICT: DO NOT LAND. Banked on this branch.** The mechanism as implemented
produces no measurable effect: computes, ids_sync and host_sched are unchanged
within noise, so three of the five pre-registered bars miss. The design's
146→49 model is falsified — per-layer coalescing was already on main.

## Driver audit verdict (first-hand, Dec 1 ~1:52 PM CT)

CLEAR. Off-knob identity holds — every behavioral change sits inside the
`GGML_MOE_COALESCE_SPLITS` guards (same_ids is false when the knob is off, the
sync hoist short-circuits to always-sync, the ids path falls back to the
vector); the coalescing guards are conservative (META backends excluded,
CPU-split knob disables, ids shape/stride checks decline to baseline,
staged_here still forces a new split on re-stage); the pinned ids buffer is
consumed synchronously after a synchronize and is freed in sched_free. No
defects found that block gating.

Binary freshness was verified by the coordinator before gating: the string
`GGML_MOE_COALESCE_SPLITS` is present in the freshly built `ggml-base.dll`
(1:45 PM build, same minute as the commit); builder build exits
BENCH/TBO/SERVER all 0.

## Builder scope caveat (from the audit package — confirmed by the gate)

Inspection of main showed `ggml_backend_sched_split_graph` already has
`cur_moe_layer` keeping a layer's up/gate/down `MUL_MAT_ID` ops in one split
(baseline Mode 1 logs: `gpu_moe_gate_up calls=48` fused at verify-4).
Baseline Mode 2 logs show `computes=146` at verify-4 (50 graph + 96 eager).
Because up and gate are already in the same split on main, coalescing
`MUL_MAT_ID` by `ids_root` in addition to `cur_moe_layer` may NOT collapse
those 96 eager splits unless a subset of layers was missing `cur_moe_layer`
matching. The gate below confirms it: computes is 147.1 with the knob on,
identical to off.

## Gate A (knob off) — PASS

Result `R2S4B-gateA-20261201-140206.json` (120 s, pre_vram 2298 MiB):
test-backend-ops parity **1085/1085**; llama-bench vs `bench-moe-ref-v2.bin`
bit-exact — check-ref **0.000000 on all four shapes, worst_linf 0.000000**.

## Token identity (COALESCE unset vs =1, temp 0, seed 42) — INSTRUMENT-NOISE

Four arms, 3 turns each, all 128 tokens, graceful stops, 0 degenerate lines.
Full per-turn completion texts saved under `aplus-s4b-id-*-turn*.txt` on the
coordinator's machine (hashes below are SHA1(content)[0:10]).

| run | knob | turn hashes |
|---|---|---|
| id-off1 | off | E543AFA2D8 / E543AFA2D8 / 6EEDA46829 |
| id-off2 | off | 10CDE736AC / 86AB52010E / 86AB52010E |
| id-on1 | on | 329A442048 / 329A442048 / FCDF903C4C |
| id-on2 | on | 95BA513B6A / 86AB52010E / 7243298E4D |

Under the corrected instrument, a cross-arm divergence is a kill only if (a)
the same-arm restart control is byte-stable across its two sessions AND (b)
the cross-arm divergence is at a consistent position. Neither holds:

- Same-arm control is NOT stable: off1 vs off2 share no hash; first
  divergence at char 49 (off1 "read through this entire document and then…"
  vs off2 "large document and summarize its main technical themes…").
- Within-session flips occur in every arm (turns 1–2 stable, turn 3 flips;
  off1 turn 3 diverges at char 74).
- On-vs-on diverges at char 141; and on2 turn 2 reproduces an off-arm
  completion exactly (hash 86AB52010E = off2 turns 2–3).

The near-tie flips are a property of temp-0 generation on this stack, not of
the knob. Verdict: **no kill, no pass — instrument noise, recorded**. The
phase is graded on its numeric bars. (The Step 3 Gate A+ kill stands on its
own evidence — there the plain arm WAS bit-stable across its three turns.)

## Profiler smokes (Mode 2, 5 turns, corrected-tables aggregation)

Aggregation: mode=2/width=4 rows, drop first 4 rows, pair consecutive rows
into verify cycles, ratio-of-means. Method calibrated against the Phase 1
record: it reproduces Phase 1's ctl-a row exactly (wall 258.23, computes
147.1, hit 0.729, n=152).

| run | n | wall | host_sched | host_update (fill/map) | ids_sync | gpu_active | computes | hit |
|---|---|---|---|---|---|---|---|---|
| ctl-a (N=0) | 122 | 525.48 | 435.73 | 49.75 (48.55/0.37) | 17.83 | 95.78 | 147.1 | 0.748 |
| ctl-a2 (N=0) | 133 | 222.41 | 155.34 | 54.40 (53.58/0.36) | 17.59 | 81.01 | 147.1 | 0.734 |
| ctl-b (N=0) | 154 | 227.78 | 149.40 | 65.93 (65.01/0.36) | 17.76 | 81.32 | 147.1 | 0.741 |
| control combined (a2+b) | 287 | 225.29 | 152.15 | 60.59 (59.71/0.36) | 17.69 | 81.18 | 147.1 | 0.738 |
| on-a (N=1) | 145 | 219.72 | 157.96 | 48.60 (47.63/0.35) | 17.65 | 80.49 | 147.1 | 0.738 |
| on-b (N=1) | 129 | 229.38 | 155.04 | 61.49 (60.61/0.35) | 17.53 | 81.34 | 147.1 | 0.734 |
| on combined (a+b) | 274 | 224.27 | 156.59 | 54.66 (53.74/0.35) | 17.59 | 80.89 | 147.1 | 0.736 |

### ctl-a exclusion (transient host stall, documented)

ctl-a is excluded from the grade. Its turn 1 decoded at 0.86 tok/s (turns
2–5 normal, 12.7–14.1); eight turn-1 cycles stalled 1.6–10.0 s each in
`host_sched` (worst row: sched 9879 ms with gpu_active 88 ms, fill 126 ms,
cache-serve 125 ms — a pure host-side stall, not cache churn). The rerun
ctl-a2 (same shape, same tag family) is clean (turn 1 tg 10.66, wall 222.41),
so the stall was a one-off environmental event, not the code (the knob was
off in ctl-a). Control spread on the clean pair is 2.4% on wall.

### Bars (pre-registered)

- computes <= 55: **MISS** — 147.1 on, 147.1 off (unchanged)
- ids_sync <= 2.0: **MISS** — 17.59 on, 17.69 off (unchanged)
- host_sched <= 60: **MISS** — 156.59 on, 152.15 off (+2.9%, noise)
- gpu_active <= 85: PASS — 80.89 on, 81.18 off
- wall <= 231.6: PASS — 224.27 on vs 225.29 control (−0.45%, noise)

On-vs-control deltas: wall −1.02 ms, sched +4.44 ms, update −5.93 ms,
ids −0.10 ms, gpu −0.29 ms, computes 0.0, hit −0.002. Every delta is inside
the control spread. Tok/s equivalent: on 224.27 ms vs Step 1 baseline 251.78
implies ~15.5 tok/s, but the same arithmetic on the same-gate control (225.29)
implies ~15.4 tok/s — the knob's contribution is ~0%. Program speed remains
the Step 1 state: **251.78 ms / 13.78 tok/s** is the last landed number; the
gate's own control sits at ~225 ms by the same method (Phase 1 control was
238.83 by the same method — control levels drift run to run).

## Split-cause diagnostic (GGML_SCHED_DEBUG=1, knob on, 1 turn)

Result `R2S4B-dg-20261201-152156.json` (181 s, git_sha-verified). Turn 1:
128 tokens, tg 11.94, graceful stop.

**The diagnostic produced no split-decision log.** `GGML_SCHED_DEBUG=1`
emits no observable split lines in this build: 0 occurrences of "split" in
the server stdout, 1 unrelated occurrence in stderr (the h2d staging
fallback note). The split-cause taxonomy therefore remains unproven by direct
log, and the mechanism-level explanation below is the record's answer instead.

**Why `same_ids` can never fire in this graph (read from the diff + the
unchanged computes):** each layer's router produces its own top-k ids tensor,
so `ids_root` (the view-root of `node->src[2]`) is a distinct tensor object
per layer. The coalescing predicate `same_ids = coalesce_op &&
cur_moe_ids != NULL && ids_root == cur_moe_ids` therefore only ever
compares equal for nodes sharing one layer's ids tensor — exactly the
gate/up/down of one layer, which `cur_moe_layer` already keeps in one split
on main. The 96 eager splits per verify cycle (profiler rows: chunks 146 =
50 graph + 96 eager, identical in both arms) are per-layer eager chunks of
the verify cycle, not layer-boundary splits, so there is nothing for the
ids-based coalescing to merge. The design's premise — that the 96 eager
splits were layer-boundary splits awaiting an ids key — was wrong.

## Knob-engagement confirmation (driver-requested read)

- **Was the knob set in the on-smokes?** Yes, by the deployed script chain,
  verified by reading the scripts as they sit on the PC: `s4b-smk-on-a.ps1`
  / `s4b-smk-on-b.ps1` pass `-Coalesce 1` to `s4b-inner.ps1`, which sets
  `$env:GGML_MOE_COALESCE_SPLITS = '1'` in its own process before launching
  `llama-server.exe`; the child inherits the environment. The binary
  contains the knob (string present in `ggml-base.dll`, 1:45 PM build), and
  `sched_moe_coalesce_splits()` reads it via `GGML_ENV_STR` on first call.
- **Does any census/count line exist?** No. The coalescing code contains no
  logging and no counter (confirmed from the diff), and no coalescing line
  appears in any on-run server log. There is no runtime observable that
  distinguishes "knob set, predicate never fired" from "knob unset" — the
  only evidence is the script chain above plus the unchanged profiler
  structure.
- **Conclusion:** the knob was set and the mechanism did not engage in the
  serving configuration — the same failure family as the Step 4 prototype
  (in-graph remap: zero preps/remaps). The difference is the reason is
  identified here (per-layer ids tensors are distinct objects) rather than
  an unisolated predicate.

## Driver first-hand aggregation (independent of the coordinator chain)

The driver pulled the profiler JSONLs from the PC and aggregated them
independently. Computes in big windows are IDENTICAL across arms — CTL mean
166.5, ON mean 166.2, same value set {146, 150, 151, 193}. Host_sched share
of wall unchanged (89.6% both arms); ids_sync share 1.74% → 2.18% (no win);
cache hit ~0.74 both. The coordinator's independent reproduction confirms
the substance: all-rows computes value set {1, 20, 64, 146, 150, 151, 193}
identical in both arms; sched share 0.892 CTL / 0.897 ON; ids share 0.0217
CTL / 0.0218 ON. Against the pre-registered bars (computes <= 55 headline)
Phase 2 is a MISS.

## Result files (all git_sha-verified to 51ec248c)

- Gate A: `R2S4B-gateA-20261201-140206.json`
- Identity: `R2S4B-idOff1-20261201-142506.json`,
  `R2S4B-idOff2-20261201-143013.json`, `R2S4B-idOn1-20261201-143513.json`,
  `R2S4B-idOn2-20261201-144009.json`
- Smokes: `R2S4B-smkCtlA-20261201-144516.json` (excluded — stall),
  `R2S4B-smkCtlA2-20261201-145703.json`, `R2S4B-smkCtlB-20261201-150307.json`,
  `R2S4B-smkOnA-20261201-150912.json`, `R2S4B-smkOnB-20261201-151544.json`
- Diagnostic: `R2S4B-dg-20261201-152156.json` (no split log produced —
  see diagnostic section)

## Disposition

Banked on `review/step4b-coalesced-splits` (this record commit on top of
51ec248c). Main unchanged at f52965474; end state remains 251.78 ms /
13.78 tok/s. Follow-ups for the driver, in order: (1) the 146→49 model is
falsified — any 3B retry starts from the split-cause taxonomy in the
diagnostic section, not from the ids-coalescing premise; (2) the
ids_sync ≤ 2.0 bar assumed the ids readback was the ids_sync cost — the
unchanged 17.6 ms shows the cost lives elsewhere (host-side sync/wait in the
serve path), so a retry must first profile what `host_ids_sync_ms` actually
measures; (3) the hoisted-sync and pinned-ids items are harmless no-ops as
implemented and can stay in the code or be dropped with the branch — they
change nothing measurable either way.
