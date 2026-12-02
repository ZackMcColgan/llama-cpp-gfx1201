# M0 Task 07 — F3: token-38 logit-gap diagnostic

**Status: IN PROGRESS — skeleton banked before the arm builds; numbers land below as runs complete.**

## Question

Was Step 3's Gate A+ divergence (Dec 1, 2026) at char 236 — fused path emits `:`
(id 25) where the plain path emits ` mixture` (id 20340), after 37
whitespace-separated tokens of identical text — a near-tie flip or a real
numerical defect in the fused gate+up kernel (`38645bf14` on
`review/step3-grouped-fused-gate-up`)?

## Decision frame (driver ruling, corrected post-Task-02)

Task 02 (`results/2026-12-02-hygiene/baseline-determinism-record.md`) measured
the baseline's own fast-regime divergence margins at 0.03–0.23 logprob and
established that a top-2 swap with margin ≤ ~0.25 is instrument noise. The raw
design-draft thresholds (margin ≤ 5e-3) are therefore superseded. F3's decisive
comparison is:

- (a) the top-2 logit margin at the divergence token on the plain path, and
- (b) the fused-vs-plain logit perturbation at that token (per-token logprob
  differences on the top candidates; max over the exposed top-5 union), plus
  the perturbation distribution across all identical-prefix positions,
  controlled against the within-arm restart perturbation (main restart 1 vs
  restart 2) at the same positions.

Verdicts: perturbation small relative to the margin (and within the within-arm
noise floor) → tie-flip; Step 3 stays eligible for M4 re-admission (Task 17).
Perturbation comparable to / larger than the margin, or a systematic
same-direction multi-token bias → real numerical difference, recorded as such
for the Carbon red-team / Task 17 gate. Both numbers and their ratio are
reported regardless.

## Method

- Binaries: main @ `f52965474` and step3 code @ `38645bf14`, each built with
  `build-step1.bat` (BENCH/TBO/SERVER markers + exe timestamps verified).
- Runs: the Gate A+ smoke — `arenafix-run.ps1` inners verbatim (Signal-2 GGUF +
  MTP draft, `-ncmoe 48 -ctk q8_0 -ctv q4_0 -c 131072 -fa on`, port 8099),
  prompt `bench-xl.txt`, 3 turns, `n_predict=128`, temp 0, seed 42,
  `cache_prompt=true`, plus `n_probs=5` (server returns true per-token top-5
  logprobs with token ids — the Task 02-proven route). 2 cold restarts per
  binary. Full raw responses saved per turn (`f3-raw-<arm><restart>-turn<N>.json`).
- Client timeout 1,500 s (Task 02 lesson: the slow regime's prompt pass is
  ~650 s; the 600 s arenafix default lost a turn there).
- Regime label per restart from prompt-pass throughput (Task 02 bands: fast
  ≈ 115 s / ~436 tok/s; slow ≈ 613–652 s / ~77–82 tok/s). Cross-arm comparison
  is valid within a regime; logit margins on identical prefixes remain
  comparable across regimes but are flagged as such.
- All GPU runs through the gate wrapper (`run-gpu-gate.ps1`); `git_sha`
  verified per gate result JSON.
- Full-vocab max_abs_logit_diff: PENDING — the server exposes top-5 per token
  via `n_probs`; whether a wider/full-vocab readout is available without code
  changes is recorded in the analysis section. No production code was written
  for this diagnostic.

## Run matrix

TBD

## Token-38 / divergence-token numbers

TBD

## Perturbation analysis (identical-prefix positions, cross-arm vs within-arm)

TBD

## Verdict

TBD

## Limitations

TBD
