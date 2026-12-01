# Route-#2 Step 4 (3A in-graph remap) prototype — gate record

Date: 2026-12-01 (campaign Phase 1). Branch `review/step4-ingraph-remap-proto`,
code commit `6ae36323363c107beab54d073df17172a12b655a`, based on main
`f529654743f1b3c0c17c6e017b593e6c279e201b` (Step 1 state; main did not move during
the campaign — Step 3 was banked, not landed). All gate result JSONs below were
verified: `git_sha == 6ae36323363c107beab54d073df17172a12b655a`.

**VERDICT: DO NOT LAND. Banked on this branch.** Two independent reasons:
(1) the pre-registered token-identity check failed as written; (2) the in-graph
remap mechanism never engaged in the gate configuration (zero preps/remaps in
every knob-on run), so there is no measured benefit to land — and the knob has
harmful side effects at N>=16 (below).

## Gate A (knob off) — PASS

Result `R2S4-gateA-20261201-121326.json` (110 s, pre_vram 2319 MiB):
test-backend-ops parity **1085/1085**; llama-bench vs `bench-moe-ref-v2.bin`
bit-exact — check-ref **0.000000 on all four shapes, worst_linf 0.000000**.
The deterministic instruments clear the code completely.

## Token identity (INGRAPH unset vs =4, temp 0, seed 42) — FAIL as written, instrument confounded

Turn-1 completion hashes (SHA1(content)[0:10]) across today's server runs:

| run | knob | turn hashes |
|---|---|---|
| idA | off | 5A90FCC1B1 / 601B177629 / 5A90FCC1B1 |
| idB | 4 | 7C2DA2011C / 7D04E1CA94 / 281D1F7E67 |
| dgA | off | 917C0F980B (1 turn, content saved) |
| dgB | 4 | D93C7DE76E (1 turn, content saved) |
| dgA2 | off | invalid — empty completion (pred_n=1) |
| ctl-a | off | 917C0F980B / 0CF4B9B63E / 08A9361575 / 0CF4B9B63E / 529CD966A5 |
| ctl-b | off | 0EF19C1F72 / 37F7E433C0 / 37F7E433C0 / DAC512D7D2 / 153445621B |

Off-vs-off across restarts diverges (5A90FCC1B1 vs 917C0F980B vs 0EF19C1F72);
on-vs-on across restarts also diverges (7C2DA2011C vs D93C7DE76E). Temp-0
generation on this stack is **not bit-deterministic across server restarts in
either arm**; runs are mostly self-consistent within one server. The Step 3
record shows the same pattern on the unmodified path (baseline-arm hashes
4CAA9AE9C2 vs 6E486BB00F across runs).

Divergence localization (saved contents, dg-off vs dg-n4): identical prefix is
exactly `"\n\n<think>\n"` (10 chars); **first divergent character index 10** —
the first content token after the think tag opens. OFF continues with reasoning
("The user wants me to read through this large document..."); N=4 closes the
think block immediately ("\n</think>") and answers directly. Both continuations
are coherent and on-topic. This is a single near-tie token flip at the first
generated token, amplified by greedy decoding — the same failure shape as the
Step 3 Gate A+ divergence (one flipped token at char 236). Per the
pre-registered rule the check FAILED, so the prototype does not land; the
confound is recorded here for the driver to re-rule the instrument (Gate A —
the bit-exact instrument — passed; see also the engagement finding: with the
remap path inert, the flip cannot be attributed to the remap arithmetic).

## Engagement finding — the in-graph path never ran (census-proven)

`report_locked` prints an `in-graph remap (layers < N, lag=1): X preps, Y
direct/capture remaps, Z lag updates` line at exit iff `g_ingraph_layers > 0`
and (preps > 0 or remaps > 0) (moe-expert-cache.cu:15709). The census block ran
in every knob-on server (its host-pool/sink lines are in every .err), and **the
in-graph line is absent from every one**: id-n4, dg-n4, n4-a, n4-b, n16-a.
Therefore **preps == 0 and remaps == 0 in all knob-on runs**. The `device
remap` census line is likewise absent everywhere (devremap offers/calls == 0).

So in the gate's serving configuration (llama-server, production flags,
-ncmoe 48), one of the engagement predicates fails for every table, every call:
`moe_cache_ingraph_ok` / `moe_cache_ingraph_prep_graph` require the weight in
the devremap registry `g_dr_key_to_id`, layer in [0,N), and
`devremap_ok_locked` — `g_sized && !dr_failed && !fill_failed &&
(table_cold_ok || dr_pool_ok) && n_slices == 0 && !identity && arena != nullptr
&& slots > 0 && n_used < n_experts && remap_dev != nullptr && n_used*n_tok <=
remap_cap` (moe-expert-cache.cu:14246). GGML_MOE_CPU_SPLIT is unset in these
runs, so the cpu-split gate is not the blocker. The precise failing predicate
was not isolated inside this phase's timebox; the follow-up needs a
decline-reason counter (first-fail reason per predicate, counted in
ingraph_ok/prep) — until engagement is demonstrated, all N>=4 performance
deltas are unattributable to the mechanism.

## Knob side effects — dose-response harm at N>=16 (remap still inert)

Other `g_ingraph_layers` consumers exist beyond ok/prep/remap: forced pinned
coverage at sizing (moe-expert-cache.cu:3262/3274/3278, 3628), a per-pass
condition at :8091, a stream-path condition at :15151, and table-lookup
fallbacks at :15227/:15257/:15279. Observed:

- **N=4**: generation normal in 2 of 3 servers (idB, dgB, n4-b full 128-token
  turns); n4-a produced empty completions on all 5 turns (pred_n=1). The same
  empty-completion failure occurred once with the knob OFF (dgA2), so at N=4
  the failure cannot be attributed to the knob on this evidence.
- **N=16**: server starts, prompt eval completes, but **every turn generates
  exactly 2 tokens** then stops (pred_n=2, identical hash 71853C6197 x5,
  53 profiler lines). Deterministic within the server.
- **N=20**: **server never becomes healthy** — model load stalls after the
  first large allocation (`hipMalloc[0] #1: 4216.324 MiB` is the last log line;
  health never 200 inside the 120 s window; inner status NOSTART). Consistent
  with the forced-coverage pinning cost at sizing (20 layers x ~512 MiB).

Slab evictions of arena tables (`moe_cache_evict_slab_range`, 990/135.5/80.5/
55 MiB, 51 tables re-armed after a compute-buffer drop) occur in ALL runs,
knob on and off — the driver's fix-forward condition (exempt in-graph tables
from slab eviction + host-pointer guard) remains owed but is moot until the
path demonstrably engages.

## Profiler smokes (Mode 2, 5 turns, corrected-tables aggregation)

Aggregation: mode=2/width=4 rows, drop first 4 rows, pair consecutive rows into
verify cycles, ratio-of-means. Calibration: this reproduces the Step 1 record's
n, hits, colds, map, fill, update and ids exactly on the Step 1 files; wall
reads +~0.9 ms and computes +1.0 vs the official Step 1 aggregation — all
comparisons below are same-method. n4-a is excluded (empty completions).
**Control spread warning:** the two same-config control runs differ by 19% in
wall (258.23 vs 216.67) — generated content differs across restarts (near-tie
flips), content drives expert traffic, so wall has a large content-driven
variance at n=2; a +/-2% wall bar is below this instrument's noise floor today.

| run | n | wall | host_sched | host_update (fill/map) | ids_sync | gpu_active | computes | hit |
|---|---|---|---|---|---|---|---|---|
| ctl-a (N=0) | 152 | 258.23 | 167.40 | 77.60 (76.68/0.37) | 20.22 | 83.50 | 147.1 | 0.729 |
| ctl-b (N=0) | 133 | 216.67 | 151.72 | 51.84 (50.99/0.35) | 17.65 | 78.62 | 147.1 | 0.749 |
| ctl combined | 285 | 238.83 | 160.08 | 65.58 (64.69/0.36) | 19.02 | 81.22 | 147.1 | 0.738 |
| n4-b (N=4) | 128 | 248.39 | 141.53 | 93.74 (92.97/0.34) | 16.43 | 81.42 | 143.1 | 0.758 |
| n16-a (N=16) | — | invalid: 2-token completions, no decode cycles | | | | | | |
| n20-a (N=20) | — | invalid: server NOSTART | | | | | | |

N=4 bars (pre-registered): computes <= 135 **MISS** (143.1); ids_sync <= 17.5
nominal pass (16.43); wall <= control +2% **MISS** vs combined control
(+4.0%) and ungradeable given the control spread. All N=4 deltas are
unattributable: the mechanism never engaged (above), so these numbers are
content/variance, not mechanism effect.

## Result files (all git_sha-verified to 6ae36323)

- Gate A: `R2S4-gateA-20261201-121326.json`
- Identity: `R2S4-idA-20261201-121628.json`, `R2S4-idB-20261201-122105.json`
- Diagnostics: `R2S4-dgA-20261201-122627.json`, `R2S4-dgB-20261201-123129.json`,
  `R2S4-dgA2-20261201-123606.json`
- Smokes: `R2S4-smkCtlA-20261201-124028.json`, `R2S4-smkCtlB-20261201-124535.json`,
  `R2S4-smkN4A-20261201-125044.json`, `R2S4-smkN4B-20261201-125542.json`,
  `R2S4-smkN20A-20261201-130124.json`, `R2S4-smkN16A-20261201-130508.json`

## Disposition

Banked on `review/step4-ingraph-remap-proto` (this record commit on top of
6ae36323). Main unchanged at f52965474; end state remains 251.78 ms / 13.78
tok/s. The idle prototype builder session was killed at phase end. Follow-ups
for the driver, in order: (1) re-rule the token-identity instrument (restart
nondeterminism at near-tie tokens is now demonstrated on the unmodified path);
(2) instrument ingraph decline reasons and find a configuration where
devremap_ok passes before any further 3A work; (3) treat N>=16 knob side
effects (2-token collapse, load stall) as defects in the sizing/pass consumers
of g_ingraph_layers, independent of the remap itself.
