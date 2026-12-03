# Task 09b — Final Record: S2 Static-Arena NaN Defect Bisection

Branch: `feature/m1-substrate`
Scope: bisection of the Task 09 leg-(d) defect — under `GGML_MOE_STATIC_ARENA=1`,
generation produced non-finite logits (NaN) and degenerate output while every
structural invariant of the static arena held.

## Bisection matrix

| Step | Change | Commit | Result |
|------|--------|--------|--------|
| 1 | Freeze engages after the first full turn, not at the startup probe | `e5ac9e4c1` | FAIL — defect not cleared. Turn 1 (unlocked) generates cleanly; corruption begins with the first locked decode turn. |
| 1b | Restore empty-table preconditions at S2 lock engagement | `ada5679f3` | FAIL — defect not cleared; same failure pattern as step 1. |
| 3 | Disable the S2 seed sweep fills | `cded3f671` | FAIL — worse. Turn 1 itself became degenerate (1 token, empty-string output hash, evidence `t09b-static3-*`). The run in fact continued past turn 1 (turns 2–4, all limit-stopped at 128 tokens) and was still in progress when this closing bank stopped the leftover smoke server; the turns log is banked complete through turn 4. The sweep fills ARE the seeding mechanism; removing them removes the seed. Step 3 was a bisection probe only and has been reverted (`f43799814`); the branch tip's code is the step 1+1b state. |

## Decisive diagnostic

Source: `results/2026-12-02-m1/t09b-static2-server.err` (step 1+1b build,
10-turn static smoke). The per-turn `moe_cache_get_stats` lines:

```
2.59.622.580 W moe_cache_get_stats: static arena turn 1: slot-map hash ad2c593744008bf8, triplet_mismatch=0, evictions=14888, lock blocks: fills=0 evict=0 yield=0 adapt=0, locked=1
3.34.035.641 W moe_cache_get_stats: static arena turn 2: slot-map hash ad2c593744008bf8, triplet_mismatch=0, evictions=14888, lock blocks: fills=311886 evict=0 yield=0 adapt=22007, locked=1
3.40.083.852 W moe_cache_get_stats: static arena turn 7: slot-map hash ad2c593744008bf8, triplet_mismatch=0, evictions=14888, lock blocks: fills=330681 evict=0 yield=0 adapt=22762, locked=1
3.41.267.429 W moe_cache_get_stats: static arena turn 10: slot-map hash ad2c593744008bf8, triplet_mismatch=0, evictions=14888, lock blocks: fills=341958 evict=0 yield=0 adapt=23215, locked=1
```

Readings:

- Demand fills blocked by the lock: ~3,759 per turn in steady state
  (cumulative 330,681 at turn 7 rising to 341,958 at turn 10; each turn from
  turn 3 onward adds exactly 3,759). The first locked turn (turn 2) accounts
  for the large initial jump.
- Adaptation blocks: ~151 per turn (22,762 at turn 7 to 23,215 at turn 10).
- Eviction blocks: 0 on every turn.
- Slot-map hash `ad2c593744008bf8` identical on all 10 turns;
  `triplet_mismatch=0` on all 10 turns.
- Corruption begins with the first locked decode turn. Turn 1, which runs
  unlocked under the step-1 engagement change, is clean (128 tokens, EOS,
  cache engaged).

## Mechanism conclusion

The freeze refuses the demand fills that decode needs at ~16% residency.
Decode constantly routes to non-resident experts; with fills blocked and no
cold-serve path on the decode path, those routed experts read unfilled slots,
producing non-finite logits from the first locked turn onward. The static
arena's structural invariants PASS (stable slot map, zero triplet mismatches,
zero evictions under lock, hit rate at baseline). Its generation leg cannot
pass at M1 because the cold path it assumes is M2's ring (Tasks 11/13), which
does not exist yet.

## Status

- Task 09 gate: NOT PASSED on leg (d) only (S9a generation correctness under
  the static arena). Legs (a) invariants, (b) hit rate, (c) backend-ops
  1085/1085, and (e) stock inertness stand as recorded in the Task 09 record.
- The static arena must not be used for generation, and M2/M3 must not build
  on the frozen path, until the freeze-semantics ruling below is made and its
  chosen fix is implemented and re-gated.

## Freeze-semantics ruling — options on record (decision: driver/owner)

- A — Fill-window freeze v2: pin the seeded set against eviction/adaptation,
  but leave a live fill window so decode-time demand fills for non-resident
  experts still land somewhere.
- B — Re-scope leg (d): move the generation-correctness acceptance to the M2
  exit gate, where the frozen arena is graded together with the cold ring
  that serves its non-resident experts.
- C — Host-serve fallback: serve blocked fills from host memory on the decode
  path so generation stays correct under the freeze.

No recommendation is recorded here; the ruling belongs to the driver/owner.

## Closing bank notes

- The static3 smoke server was still running (and its client still taking
  turns) when this closing bank began; the first evidence commit therefore
  captured a 0-byte `t09b-static3-server.err` and a partial
  `t09b-static3-prof.jsonl` because both files were locked open. The server
  was stopped during the bank, and the complete final logs were committed in
  the two follow-up evidence commits on top of this record's commit.

## Evidence banked with this record

- `results/2026-12-02-m1/t09b-static3-prof.jsonl`
- `results/2026-12-02-m1/t09b-static3-server.err`
- `results/2026-12-02-m1/t09b-static3-server.err.out`
- `results/2026-12-02-m1/t09b-static3-session.json`
- `results/2026-12-02-m1/t09b-static3-turns.jsonl`
- Prior partial record: `results/2026-12-02-m1/` (commit `1f0bf5a27`).

