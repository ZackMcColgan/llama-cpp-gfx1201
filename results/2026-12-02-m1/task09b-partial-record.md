# M1 Task 09b — partial record (banked by the continuation session)

Branch `feature/m1-substrate`. The first 09b session ended without a report; this
record banks its state from the artifacts it left behind. Steps 1 and 1b sit on top of
`c0600d556` as local commits `e5ac9e4c1` and `ada5679f3`; this record and the session's
untracked evidence files are committed and pushed together with them.

**Status: GATE STILL NOT PASSED — steps 1+1b did NOT clear the Task 09 (d) defect.**
No KILL criterion triggered: no VRAM OOM in any run, and no acceptance hit-rate leg was
completed under steps 1/1b, so the >5% regression line was never approached on evidence.

## What step 1 changed (`e5ac9e4c1`, moe-expert-cache.cu, +30/−7)

Task 09's lock engaged at the first `moe_cache_pass_end` / `moe_cache_get_stats` after
sizing latched at the startup probe — server timeline 0:26.6, before turn 1's task
started (0:31.0) — so the entire prompt ran under the freeze. Step 1 defers freeze
engagement until after the first full turn completes: turn 1 runs fully dynamic
(prefill, decode, adaptation), and `static_try_lock_locked()` engages the lock only from
the following pass end.

## What step 1b changed (`ada5679f3`, moe-expert-cache.cu, +31)

With turn 1 dynamic, the tables at engagement hold turn 1's demand-filled layout, but
the unified seed sweep's legs are preconditioned on empty tables: the heat leg refuses
any table with a resident, and the tally top-up keys on the resident count being the
heat prefix length. Over the turn-1 layout the sweep placed almost nothing and froze a
non-uniform state (triplet_mismatch = 635; frozen hit rate 0.173 vs the 0.7164 seed
layout measured in Task 09). Step 1b restores the empty-table preconditions at
engagement: drain any in-flight adaptation copy, drop pending swaps unpublished, and
clear the residency bookkeeping (the same fields the stand-down reset clears), so the
sweep re-places the unified seed set over empty tables exactly as at Task 09
engagement. Arena geometry, pool layout and sizing untouched; no behavior change when
`GGML_MOE_STATIC_ARENA` is unset.

## Runs taken by the first session (all `GGML_MOE_STATIC_ARENA=1`, gate work order M1T9B)

| run | build | artifacts | outcome |
|---|---|---|---|
| t09b-static — 10-turn smoke | `e5ac9e4c1` (step 1) | `t09b-static-session.json`, `t09b-static-turns.jsonl`, `t09b-static-prof.jsonl`, `t09b-static-server.err` | All 10 turns predicted_n = 128, stop_type = limit (no EOS). Turn 1 prompt 375.4 t/s (cache engaged), tg 9.00. Turns 2–10 cycle through only 3 distinct response hashes — degenerate looping generations. |
| s9a-t09b — S9a pair, 3 turns | `e5ac9e4c1` (step 1) | `s9a-t09b/s9a-raw.jsonl`, `s9a-t09b/s9a-analysis.json`, `s9a-t09b/srv-s9a-off1.err`, `s9a-t09b/srv-s9a-off2.err` | Verdict CONTROL-UNSTABLE. The paired restarts diverge from each other at token 0 of every turn (off1 picks 271, off2 picks 248046; margins 0.87–4.11, not in-margin tie swaps); off2 shows pred_n == 1 anomalies on all 3 turns; logits_finite = false on turn 3 (off1). |
| t09b-static2 — 10-turn smoke | `ada5679f3` (steps 1+1b) | `t09b-static2-session.json`, `t09b-static2-turns.jsonl`, `t09b-static2-prof.jsonl`, `t09b-static2-server.err` | Turn 1 CLEAN: 128 tokens, stop_type = eos, prompt 372.3 t/s, tg 7.64. Turn 2: 128 tokens, limit-stopped. Turns 3–10: predicted_n = 1 each, response hash `e3b0c44298fc…` = SHA-256 of the empty string — empty generations. |
| s9a-t09b2 — S9a pair, 3 turns | `ada5679f3` (steps 1+1b) | `s9a-t09b2/s9a-raw.jsonl`, `s9a-t09b2/s9a-analysis.json`, `s9a-t09b2/srv-s9a-off1.err`, `s9a-t09b2/srv-s9a-off2.err` | Verdict CONTROL-UNSTABLE, driven by logits_finite = false on turns 2 and 3 in BOTH sessions. Turns 2–3 byte-identical within the pair; turn 1 diverges at token 11 (3349 vs 4307). |

## Failure pattern (the continuation's starting point)

Prefill is exonerated. In t09b-static2, turn 1's prefill and decode ran entirely before
lock engagement and produced a clean EOS-terminated generation; the prompt KV was
computed unlocked, yet turn 2 — the first fully locked turn, a decode-only turn against
the cached prompt — already serves NaN logits, and by turn 3 generation collapses to a
single token / empty output. The corruption therefore begins inside the locked steady
state, not in the prompt pass. Two suspects remain:

- (ii) the unified seed sweep's serial pass-end seed fills — the only step of the
  original bisection not yet run;
- a lock-engagement-time state corruption, which the decisive diagnostic (demand-fill
  refusal counters + routed-expert residency on the first non-finite turn, against the
  lock-engagement timestamp) is designed to separate from decode-time fill refusal.

Continuation plan, in order: step 3 (disable the sweep's serial pass-end seed fills),
rebuild, one 10-turn static smoke + one S9a pair; the decisive diagnostic on whichever
build is current; the full Task 09 acceptance only if the NaN clears; otherwise a final
09b record with the complete bisection matrix and the freeze-semantics question handed
back to the driver. Banked incrementally, per the continuation brief.
