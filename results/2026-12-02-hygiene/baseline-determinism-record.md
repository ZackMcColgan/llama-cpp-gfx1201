# Baseline non-determinism characterization — Stage 0, Task 02

**Date:** December 2, 2026 (runs 10:40–12:22 CT)
**Code under test:** main @ `f529654743f1b3c0c17c6e017b593e6c279e201b`, verified in every gate
result JSON (`git_sha` field, HYG02 detA/detB1/detB2/detC1/detC2). Binaries rebuilt from that
checkout on Dec 2 (build-step1.bat, 10:37–10:38 CT; BENCH_EXIT=0, TBO_EXIT=0, SERVER_EXIT=0;
`llama-server-impl.dll` relinked 10:38).
**Raw data:** `det-raw.jsonl` in this directory (full server responses incl. per-token
logprobs), per-run server logs `srv-<run>.err`.

## Method

- Server invocation identical to `arenafix-run.ps1`'s inner call: `llama-server.exe` with the
  Signal-2 GGUF + MTP draft GGUF, `--spec-draft-n-max 3 --spec-draft-p-min 0.70
  --spec-draft-kv-window 16384 -ngl 99 -ncmoe 48 -lme auto -c 131072 -ctk q8_0 -ctv q4_0
  -fa on --fit off --port 8099`.
- Prompt: `bench-xl.txt` (50,384 tokens as processed). Per turn: `n_predict=128`,
  `temperature=0.0`, `seed=42`, `cache_prompt=true`, plus `n_probs=5` — the server returns
  OpenAI-style `completion_probabilities` with true per-token logprobs and token ids, so all
  margins below are the server's own logprobs at the divergence token, not a derived probe.
- 5 cold restarts of the server process (R1–R5), 3 turns each, plus two isolation arms,
  1 restart × 3 turns each: **ARMG** = `GGML_CUDA_DISABLE_GRAPHS=1`,
  **ARMM** = `GGML_CUDA_MOE_VERIFY_GROUPED=0`.
- All GPU runs went through the gate wrapper (`run-gpu-gate.ps1`); quiet-card pre-checks
  passed at 2,311–2,835 MiB on every executed job.
- Harness note: the first job used a 600 s client timeout, which cost R3 its first turn
  (below). Later jobs used a 1,500 s timeout with no retry on timeout. Server invocation and
  request bodies were otherwise identical across all jobs.

## Results matrix (SHA-256 of generated text)

| Run | Turn | SHA-256 | Chars | Pred_n | tg (tok/s) | Prompt_ms (turn 1) | Stop |
|---|---|---|---|---|---|---|---|
| R1 | 1 | 10ef2dfdb31da7b51d093291ef5eb3199c66884857f8b9c9f099460a85f2d38a | 662 | 128 | 10.51 | 115,515 | limit |
| R1 | 2 | 2da3c945b8b88f0a27f6a5a8c0e8dfe9a8e1516d015646df01a89a3658b5df04 | 665 | 128 | 13.17 | — | limit |
| R1 | 3 | b89402161b14a32dbc1e6abc2b6261ff682181e1cb79b153e094c9d96c89258c | 632 | 128 | 12.03 | — | limit |
| R2 | 1 | 0924d98202dee9b7f330851f2ac596b0a2cc1a59446fa062ca96f503173143aa | 665 | 128 | 9.95 | 115,460 | limit |
| R2 | 2 | b89402161b14a32dbc1e6abc2b6261ff682181e1cb79b153e094c9d96c89258c | 632 | 128 | 11.04 | — | limit |
| R2 | 3 | d0b1f4eb4cbb3f579a7c3ae7b18230012897127076a4b75a2001ee747c2f3e9b | 665 | 128 | 12.51 | — | limit |
| R3 | 1 | — (lost, see incident note) | — | — | — | ~570,000 (79–82 tok/s, cancelled) | — |
| R3 | 2 | 7c22c7386156abed08f35c3a4932769f5403e095ee8d3f9f835bd38fe17f3070 | 621 | 104 | 3.68 | (4,096-token reprocess) | eos |
| R3 | 3 | 16713332c1d6db905307c7d27f82fd1736eee8b127ac62feba8ceb612a62f33c | 600 | 107 | 5.13 | — | eos |
| R4 | 1–3 | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca (all 3 turns) | 633 | 108 | 4.80 / 8.77 / 9.59 | 613,644 | eos |
| R5 | 1–3 | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca (all 3 turns) | 633 | 108 | 4.84 / 8.71 / 9.56 | 613,099 | eos |
| ARMG | 1–3 | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca (all 3 turns) | 633 | 108 | 4.71 / 8.14 / 9.54 | 635,605 | eos |
| ARM
...[truncated 5263 chars]M | 1–3 | fc9e9cbbb51380d9a432c89c34449fded94cc778f82fd5f5cf6509286800e4ca (all 3 turns) | 633 | 108 | 4.73 / 8.39 / 9.72 | 651,915 | eos |

Stop reason is the server's own `stop_type` field per turn. Turns 2–3 of each restart reuse
the cached prompt (prompt_n = 4), as in the standard smoke.

**Incident note (R3 turn 1):** R3's prompt processing ran at 79–82 tok/s (server log
progress lines). The 600 s client timeout fired; the server cancelled the task at 46,288 of
50,384 tokens on client disconnect. Turn 2 then reprocessed a 4,096-token remainder. R3's
session is therefore a disrupted sample and is excluded from the equality claims below.

## The two serving regimes

The five main restarts split into two regimes by prompt-processing throughput, with nothing
in the request, binary, or flags to distinguish them:

- **Fast regime (R1, R2):** prompt pass 115,515 / 115,460 ms (~436 tok/s); decode 9.95–13.17
  tok/s; all turns end at the 128-token limit.
- **Slow regime (R3, R4, R5, and both arms):** prompt pass 613,099–651,915 ms (~77–82 tok/s);
  decode 3.68–9.72 tok/s; turns end on EOS at 104–108 tokens. The slow prompt times cluster
  tightly (R4 613,644 vs R5 613,099 ms), i.e. the slow regime is a stable operating point,
  not random degradation.

R1/R2 ran back-to-back in one gate job on a freshly idle machine; every later restart —
including restarts preceded by a full Strata stop/start cycle — landed in the slow regime.
The regime tracks how the 50K-token prompt pass is fed (experts resident / page-cache-fed
vs disk-streamed), which is a machine-state property at server start, not a code path
selected by the request.

## Divergence analysis (first divergence per pair, server logprobs)

Fast regime, cross-restart (R2 vs R1):

| Turn | Char | Token | R1 chose | R2 chose | R1 top-2 logprob margin | R2 top-2 margin |
|---|---|---|---|---|---|---|
| 1 | 342 | 63 | `\n` (id 198) | ` ` (id 318) | 0.0387 (−0.7381 / −0.7768) | 0.1890 |
| 2 | 236 | 44 | ` mixture` (id 20340) | `:` (id 25) | 0.0317 (−1.1904 / −1.2221) | 0.2307 |
| 3 | 236 | 44 | `:` (id 25) | ` mixture` (id 20340) | 0.2133 (−1.0806 / −1.2939) | 0.0527 |

Every fast-regime divergence is a swap of the top-2 candidates at a margin ≤ 0.24 logprob,
in both directions across restarts (turn 3 flips the opposite way from turn 2 at the same
token). Trajectories fall into a small set and re-converge: R2 turn 2 is byte-identical to
R1 turn 3. The char-236 position is the same spot the Dec 1 campaign's token-identity gate
convicted on.

Cross-regime (slow runs vs R1, all turns): first divergence at **char 10, token 2** — the
fast runs choose `\n` (id 198) with the runner-up `\n\n` (id 271) at logprob −2.80 / −3.06
(**margin 2.73–3.02**); the slow runs choose `\n\n` (empty think block) with their own
margin 0.4485. A 2.7+ logprob gap is not a tie flip: the slow regime's prompt pass produces
a materially different numeric state from the first generated token.

## Classification

1. **The char-208/236-class drift is FP near-tie flipping.** In the fast regime, identical
   restarts diverge only where the top-2 logprobs are within ~0.03–0.24, the flip is always
   between the top-2 candidates, and outputs re-converge into a small trajectory set. That
   signature is reduction-order-level numeric noise flipping near-ties. It is **not a race
   and not uninitialized memory**: a race or uninitialized read would not respect top-2
   ordering at sub-0.25 margins on every observed flip, produce garbage or out-of-set
   tokens, or leave the slow regime bit-reproducible across four independent processes
   (R4, R5, ARMG, ARMM — twelve turns, one hash).
2. **The slow regime is a second, distinct phenomenon: a different effective compute path
   during the prompt pass**, selected by machine/feed state, whose output trajectory is
   deterministic and reproducible bit-for-bit across restarts. It diverges from the fast
   trajectory at token 2 against a 2.7–3.0 logprob margin, so it is not explainable by the
   near-tie mechanism.
3. **Graph-order is exonerated for the slow trajectory**: ARMG (CUDA graphs disabled)
   reproduces it exactly. **The grouped verify path is likewise exonerated**: ARMM
   (grouped verify off) reproduces it exactly. Neither arm isolates the fast regime's noise
   source — both arms landed in the slow regime, so graph-order vs grouped-reduction-order
   for the fast-regime flips remains formally unresolved; the flips are bounded near-tie
   events under either explanation.
4. **R3** belongs to the slow family (empty-think divergence at token 2) but is not
   bit-equal to the clean slow trajectory — consistent with its disrupted cache state
   (cancelled prompt pass, partial reprocess). Excluded from equality claims.
5. **Empty 1-token completions: none.** 20 completed turns, zero with pred_n ≤ 2; the
   Dec 1 empty-completion anomaly did not recur in this sample. All stop reasons are
   recorded above from the server's `stop_type` field (the response carries no separate
   stopped_eos/stopped_limit fields in this build).

## Limitations

- Regime assignment is not controllable with the flags tried; the arms ran once each and
  both landed in the slow regime, so arm evidence discriminates the slow trajectory's
  dependencies only.
- n = 5 main restarts (2 fast, 2 clean slow, 1 disrupted slow). The near-tie margins are
  the server's own top-5 logprobs at temperature 0 — direct measurement, no probe gap.
- Cross-regime comparisons (fast vs slow hashes) are not token-identity failures; future
  gates must compare within a regime and keep the same-arm restart control this record
  establishes: in the slow regime the control is bit-stable; in the fast regime the control
  itself flips near-ties, so a cross-arm divergence at a ≤ ~0.25-margin top-2 swap is
  instrument noise, not a kernel verdict.
