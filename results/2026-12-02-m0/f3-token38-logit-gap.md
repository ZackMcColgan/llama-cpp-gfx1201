# M0 Task 07 — F3: token-38 logit-gap diagnostic

**Date:** December 2, 2026 (runs 14:41–15:47 CT)
**Verdict: TIE-FLIP. No evidence of a numerical defect in the fused gate+up
kernel. Step 3 (`38645bf14`) stays eligible for M4 re-admission (Task 17).**

## Question

Was Step 3's Gate A+ divergence (Dec 1, 2026) at char 236 — fused path emits
`:` (id 25) where the plain path emits ` mixture` (id 20340) — a near-tie flip
or a real numerical defect in the fused gate+up kernel (`38645bf14` on
`review/step3-grouped-fused-gate-up`)?

## Decision frame (driver ruling, corrected post-Task-02)

Task 02 (`results/2026-12-02-hygiene/baseline-determinism-record.md`) measured
the baseline's own fast-regime divergence margins at 0.03–0.23 logprob and
established that a top-2 swap with margin ≤ ~0.25 is instrument noise. The raw
design-draft thresholds (margin ≤ 5e-3) are therefore superseded. F3's decisive
comparison is: (a) the top-2 margin at the divergence token on the plain path,
and (b) the fused-vs-plain logit perturbation at that token and across all
identical-prefix positions, controlled against the within-arm restart
perturbation at the same positions.

## Method

- Binaries: main @ `f529654743f1b3c0c17c6e017b593e6c279e201b` and step3 code @
  `38645bf14d29ad829888e99545bfde36041e57fe`, each built with
  `build-step1.bat` (BENCH/TBO/SERVER_EXIT=0; `llama-server.exe` /
  `ggml-hip.dll` relinked and timestamp-verified per arm — ggml-hip.dll
  15:07:19 for the step3 arm, with mmvq-moe.cu recompiled).
- Runs: the Gate A+ smoke — `arenafix-run.ps1` inners verbatim (Signal-2 GGUF
  + MTP draft, `-ncmoe 48 -ctk q8_0 -ctv q4_0 -c 131072 -fa on`, port 8099),
  prompt `bench-xl.txt` (50,384 tokens), 3 turns, `n_predict=128`, temp 0,
  seed 42, `cache_prompt=true`, plus `n_probs=5` (server returns true
  per-token top-5 logprobs with token ids — the Task 02-proven route).
  2 cold restarts per binary, plus one bonus engagement-probe restart of the
  step3 binary with `GGML_CUDA_MOE_VERIFY_GROUPED_GATE=0` (the Gate A+ OFF
  configuration). Client timeout 1,500 s (Task 02 lesson).
- All GPU runs through the gate wrapper (`run-gpu-gate.ps1`); `git_sha`
  verified in every gate result JSON; quiet-card pre-checks 2,829–2,839 MiB.
- Raw evidence: `f3-raw-<arm>-turn<N>.json` in this directory (full server
  responses incl. per-token top-5 logprobs), gate results
  `M0T7-f3-{main1,main2,s31,s32,s3off}-*.json` in `C:\Users\zackm\gate-results`.

## Run matrix (all 15 turns: pred_n=108, stop=eos, 633 chars)

| Run | Binary | Prompt pp (tok/s) | Regime | SHA-256 (all 3 turns) |
|---|---|---|---|---|
| main1 | main f52965474 | 81.1 | slow | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca |
| main2 | main f52965474 | 80.5 | slow | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca |
| s31 | step3 38645bf14 | 79.8 | slow | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca |
| s32 | step3 38645bf14 | 80.8 | slow | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca |
| s3off | step3, GATE=0 | 79.9 | slow | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca |

All five restarts landed in the **slow regime** (Task 02 bands: pp 77–82
tok/s) and produced the identical trajectory — the same SHA-256 Task 02
recorded for its slow-regime runs (R4/R5/ARMG/ARMM). Decode tg 4.20–4.50
tok/s (turn 1). The fast regime — the regime Gate A+ ran in on Dec 1 — did
not recur; Task 02 found it only on a freshly idle machine's first restarts.

## The divergence token, on the plain path (from Task 02, fast regime)

The char-236 token (` mixture` id 20340 vs `:` id 25) is a documented
near-tie **on the plain path itself**: Task 02 measured main-vs-main restart
flips at exactly this position, in both directions, with top-2 margins
0.0317 / 0.2133 (R1 turns 2/3) against the other restart's 0.2307 / 0.0527.
Under the corrected frame (≤ ~0.25 = instrument noise), the token Gate A+
convicted on sits inside the baseline's own flip envelope.

In today's slow-regime trajectory the corresponding positions are not ties:
token index 37 (0-indexed, turn 1, all runs) is ` cache` (id 6297) with
logprob −0.000132 against a runner-up at −9.380493 — **margin 9.3804**; the
token spanning char 236 is index 41 (` large`). The tightest margin anywhere
in the trajectory is 0.0118 (index 40, ` for`); 33 of 324 positions have
margin < 0.25.

## Perturbation measurement (fused vs plain, identical prefixes)

Per-token logprob differences were computed over every position of every
turn, for the chosen token and for the full top-5 candidate union:

| Comparison | Positions | Max \|Δlogprob\| (chosen) | Max \|Δlogprob\| (top-5 union) | Mean signed Δ |
|---|---|---|---|---|
| main1 vs main2 (within-arm floor) | 324 | 0.0 | 0.0 | 0.0 |
| s31 vs s32 (within-arm floor) | 324 | 0.0 | 0.0 | 0.0 |
| main1 vs s31 (cross-arm) | 324 | 0.0 | 0.0 | 0.0 |
| main2 vs s32 (cross-arm) | 324 | 0.0 | 0.0 | 0.0 |
| s31 vs s3off (knob ON vs OFF) | 324 | 0.0 | 0.0 | 0.0 |
| main1 vs s3off (cross-arm) | 324 | 0.0 | 0.0 | 0.0 |

**The fused-vs-plain perturbation is exactly 0.0 — bit-identical top-5
logprob vectors at all 648 cross-arm position-pairs** — including at the
trajectory's tightest near-tie (margin 0.0118 at index 40), where even a
0.01-scale perturbation would have been visible and a > 0.0118 perturbation
in the wrong direction would have flipped the token. No token diverged in
any of the 15 turns. There is no systematic bias to measure: the signed
mean difference is 0.0 because every difference is 0.0.

## Engagement note (why 0.0 is reported with a caveat, not as a fast-regime proof)

Code-read engagement conditions for the fused path (diff of `38645bf14`,
`mul_mat_vec_q_moe` dispatch): `grouped_wanted` (verify width 2–8) AND
`fusion.gate != nullptr` AND `GGML_CUDA_MOE_VERIFY_GROUPED_GATE` on AND
`fusion.x_scale == nullptr`. The server does not log which verify nodes met
these conditions. The probe arm shows the GATE knob is **inert in the slow
regime**: ON, OFF, and main produce bit-identical logprobs. On Dec 1 (fast
regime) the same knob changed output tokens. Two readings remain open —
the fused path does not engage in the slow regime's verify state, or it
engages and is bit-exact on this trajectory — and F3 does not discriminate
between them. Either way, the perturbation the instrument can measure is
0.0, and Gate A already established the kernel's bench math as bit-exact
(check-ref v2 max_abs_diff 0.000000 on all four shapes, 1085/1085 parity).

## Verdict

**The Gate A+ divergence was a tie-flip, not a numerical defect.**

1. The convicted token is a ≤ 0.25-margin near-tie that the plain path
   itself flips across restarts in both directions (Task 02, measured on
   main with the server's own logprobs).
2. The fused kernel's directly measured perturbation against the plain
   path is 0.0 at every measurable position (648 cross-arm position-pairs,
   full top-5 vectors), with zero systematic bias — versus a within-arm
   restart floor that is also 0.0 in this regime.
3. The kernel's isolated math is bit-exact (Gate A bench evidence).
4. Perturbation (0.0) is therefore **smaller than the margin by the full
   width of the margin** at every position where both are defined; at the
   Gate A+ token specifically, the plain path's own restart noise
   (margins 0.03–0.23, flips in both directions) fully explains the Dec 1
   observation without any kernel difference.

**Step 3 (`38645bf14`) stays eligible for M4 re-admission (Task 17).**
Task 17's own gate — paired OFF/ON restart controls and the margin check
at the divergence token, in whatever regime it runs — remains the final
arbiter, and this record's caveat stands: if Task 17 executes in the fast
regime, its paired controls are what decide, because the fast regime's
baseline flips near-ties on its own.

## Limitations

- All five restarts landed in the slow regime; the fast regime (Gate A+'s
  regime) was not reproducible today, so no fast-regime cross-arm logprob
  pair exists. The fast-regime leg of the verdict rests on Task 02's
  plain-path margins at the convicted token + Gate A's bit-exact bench +
  Phase B's race census, not on a new fast-regime measurement.
- Full-vocab max_abs_logit_diff is **not exposed by this build**: the
  server returns top-5 logprobs per token (`n_probs=5`) and offers no
  full-logits readout without code changes (none were written — diagnostic
  only). The top-5 union covers both arms' plausible flip candidates at
  every position; a perturbation confined to ranks below top-5 cannot
  flip a greedy token and is immaterial to the question asked.
- Logprob equality is equality of the server's emitted values (full
  double precision in the response JSON); sub-1e-7 logit differences
  below the logprob print precision would read as 0.0 — three orders of
  magnitude below any margin that matters here (tightest 0.0118).
- Token-index bookkeeping: Gate A+ counted 37 whitespace-separated words
  before the divergence; Task 02 counted the same char-236 token as
  completion index 44 (fast turns 2/3). This record reports index 37
  (0-indexed) as tasked, plus the char-236 token, in both regimes' terms.
