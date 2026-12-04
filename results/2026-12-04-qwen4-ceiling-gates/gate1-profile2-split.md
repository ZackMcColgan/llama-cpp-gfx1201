# Ceiling Gate 1 — GGML_CUDA_PROFILE=2 gpu/host split, Qwen4 winner config

Dec 4, 2026, ~05:27–05:32 CT. Gate wrapper run QWEN4CEIL-gate1-prof2-20261204-052745:
verdict RAN, git_sha 98f5c62c5db8c3a9fea1045fa98276d43a3f6232 (matches code under test),
pre_vram 2337 MiB (quiet), elapsed 288 s, Strata restarted healthy by the wrapper.

Operational note: the first attempt (052558) failed INFRA_FAIL_PROCS_REMAIN — the
wrapper's Stop-Process did not terminate the production llama-server (PID 18916,
started 04:42 by the tuning pass relaunch). taskkill /F from SSH killed it instantly;
the re-fire ran clean. Future gates: pre-kill the production server with taskkill
before firing the wrapper.

## Setup

- Harness: tune-qwen4.ps1 v2 (fixed parser, hard-gates n_prob_entries > 0), Tag
  prof2win, Mode full, ArenaMib 9216, env GGML_CUDA_PROFILE=2 (via gate-request env).
- Server: fork llama-server (feature/qwen4-arch-port @ 98f5c62c5), winner config —
  Q4_K_M + MTP draft, --spec-draft-n-max 2, p-min 0.70, kv-window 16384, -ncmoe 48,
  -lme auto, ctx 131072, KV q8_0/q4_0, -fa on, port 8099.
- Turns: std bench-xl x3 (warm-up) then ONE fresh turn (fresh-01.txt, 67,473 tokens).
  All turns logits-finite with n_prob_entries > 0.

| turn | prompt tok | prompt t/s | decode t/s | acceptance | finite |
|---|---|---|---|---|---|
| std1 | 50,384 | 1053.2 | 17.81 | 0.9444 | yes |
| std2 | 4 (cached) | 37.9 | 25.67 | 0.9100 | yes |
| std3 | 4 (cached) | 46.2 | 21.82 | 1.0000 | yes |
| fresh1 | 67,473 | 551.1 | 12.77 (profiled) | 0.8931 | yes |

Fresh-turn arena: steady 7206.1 MiB, pool 150/256 slots (58.6% coverage), arena hit
rate 0.9318 (893,207 / 958,560 reaches) — warm state confirmed. Evictions 3,489.3 MiB
in 9 events (load + turn-boundary, zero during decode, same shape as the tuning pass).

## Profile split — fresh turn (task 285, PROFILE_CYCLE blocks parsed from the server log)

Prompt phase (34 blocks): wall 118,685 ms (server prompt eval 122,427 ms);
gpu_graph_active 25,450 ms; span 50,936 ms (starved 25,486); host_sched_overhead
116,755 ms. Prompt processing is not the subject of this gate.

Decode phase: 993 PROFILE_CYCLE blocks = 278 trunk verify computes (computes>=41)
+ 715 small computes (draft/sampling). Step count is exact by identity:
tokens 512 = steps + accepted drafts 234 → **278 speculative steps, E[L] = 1.842**.
Draft proposals were only 262 (0.94/step): p-min 0.70 prunes the second draft token
on most steps. Verify width histogram: w1 x64, w2 x120, w3 x93, w4 x1 (avg 2.11).

The first decode block is the turn-boundary re-arm as its own block: wall 2,824.1 ms,
host_sched 2,658.1, ids_sync 172.1, cache_serve 148.7, gpu_active 62.3 — the
+2.57 GiB / 38-table re-arm tax the tuning pass localized, confirmed in-profile.

Decode aggregates excluding the re-arm block (per speculative step / per token):

| counter | total ms | per step | per token |
|---|---|---|---|
| wall (in-block) | 31,100.8 | 111.87 | 60.74 |
| gpu_graph_active | 12,728.7 | 45.79 | 24.86 |
| gpu_graph_span | 30,274.0 | 108.90 | 59.13 |
| — of which starved | 17,545.3 | 63.11 | 34.27 |
| host_sched_overhead | 27,188.3 | 97.80 | 53.10 |
| — host_ids_sync (subset) | 18,972.2 | 68.25 | 37.06 |
| host_cache_serve | 1,704.8 | 6.13 | 3.33 |
| — host_cache_update (inside serve) | 1,702.0 | 6.12 | 3.32 |
| host_graph_build | 689.0 | 2.48 | 1.35 |
| gpu_expert_staging | 11.6 | 0.04 | 0.02 |
| prof_harvest (profiler's own cost) | 2,825.2 | 10.16 | 5.52 |
| residual_unaccounted | −11,213.3 | −40.34 | −21.90 |

Identity check: span = active + starved (108.90 = 45.79 + 63.11) closes exactly.
Server-reported eval wall for the turn is 40,004 ms (78.13 ms/token); in-block wall
sums to 33,925 ms — ~6.08 s (15%) of the turn sits between profiled blocks.
Staging: 496,953 hits / 26,418 colds = 5.05% of reaches served cold; cold transfer
time is 0.04 ms/step — PCIe cold feed is NOT the bottleneck (Neon consult #2's
arithmetic confirmed in-profile).

Cycles/sec: profiled 278 steps / 40.0 s = 6.95 steps/s (tg 12.77). Unprofiled winner
config: 28.4 tg / 1.842 E[L] = 15.4 steps/s → 64.9 ms/step.

## E[L] accounting correction (material to the tuning record)

The tuning record's E[L] ~2.68–2.8 came from the formula 1 + n_max·acc, which assumes
every step proposes the full n-max=2 draft tokens. Measured here: ~0.94 proposals/step
(p-min pruning), true E[L] = 1.842, so the winner's true cycle is ~65 ms/step, not
~96–98 ms. The tuning pass's tg figures are unaffected (tg is measured directly);
only its per-cycle decomposition shifts. Any ceiling math must use E[L] = 1.84 at
p-min 0.70 — or change the draft width itself.

## Verdict

**gpu_active ≈ 45.8 ms/step — not the ~30 ms host-bound pole.** GPU busy is ~71% of
the unprofiled ~64.9 ms step. But the host-feed wall is real and is the largest host
component: ids_sync 68.3 ms/step (profiled) with 63.1 ms/step of GPU starved time
inside the span. Under unprofiled pipelining most sched time overlaps the span
(residual −40.3/step), so the recoverable mass is the starved slice, not the full
sched figure. Bounds at current draft width: perfect feed-wall elimination caps
decode near ~40 tok/s (1000/45.8 × 1.842). The 60–80 band additionally requires
wider effective drafting (E[L] back toward 2.7+). Cold PCIe transfer is exonerated.

Comparison, Signal 2-era corrected table (verify-4, PROFILE=2, ratio-of-means):
wall 251.78 ms/cycle, gpu_active 79.90 (32% of wall), starved 169.90, ids_sync 18.97,
sched (non-ids) 146.77. Qwen4 profiled: gpu_active is 41% of in-block wall and
ids_sync per step is 3.6× Signal 2's — the host-feed signature is stronger here,
at narrower verify width. Cross-era absolutes are not comparable (different width,
model, and profiler overhead share); the split shape is the comparable part.

## Production restore

serve-qwen4-v5.bat relaunched detached (WMI) after the gate; /health ok; proof turn
completed (16 tokens, coherent, draft 7/7 accepted). Sandbox left UP on the winner
config.

Artifacts: turns-prof2win.jsonl + tune-prof2win.summary.json in this directory;
full server log on the PC at C:\Users\zackm\qwen4-tune\server-prof2win.err.log.

