# Task 04 Record — S9a Determinism / Stop-Reason Harness

Date: 2026-12-02. Branch: `feature/stage0-instrumentation`. Code commit:
`3443f7fcb` (feat(server): S9a turn metadata - finish_reason, first_token_id,
logits_finite, graph_aborts, paired-restart harness). The acceptance run went
through the gate wrapper; its result JSON carries `git_sha` = `7311068aa`,
the pre-amend form of the same commit (see Acceptance for the amend note).

## What changed (6 files, +324)

- `tools/server/server-task.h` / `server-task.cpp`: `server_task_result_cmpl_final`
  gains `first_token_id` (llama_token, −1 default), `logits_finite` (bool,
  true default), `graph_aborts` (int64, 0 default); `to_json_non_oaicompat()`
  emits them plus a derived `finish_reason` ("stop" for EOS/word stops,
  "length" otherwise — same rule as the OpenAI-compat converter) alongside the
  existing `stop_type`. Additive keys only; no existing key changed.
- `tools/server/server-context.cpp`:
  - `server_slot` tracks `first_token_id` / `logits_finite` per task, reset in
    `reset()` next to `generated_tokens.clear()`.
  - `process_token()` records the first token of the task (single funnel for
    plain and speculative paths).
  - `server_logits_all_finite()` scans the full target distribution
    (llama_get_logits_ith over the whole vocabulary) immediately before
    sampling: on the plain path for the sampled index, and on the speculative
    path for every index in `spec_i_batch` in the two branches that actually
    sample target logits (rejection and plain accept). Synth/replay branches
    do not consume target logits and are not scanned. Any NaN/Inf flips the
    slot's `logits_finite` to false for the turn. Target model only.
  - `send_final_response()` copies the three fields into the result and reads
    the abort count from the backend getter.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: `ggml_cuda_graph_abort_count()` returns a
  static atomic counter that nothing increments yet — it reads 0 until the S5
  safe-wait kernel wires the 1,200 ms latch. Read-only getter, as specced.
- `scripts/smoke-s9a.ps1` + `scripts/smoke-s9a-analyze.py`: the versioned
  harness. Two cold restarts (off1, off2) × 3 turns on the standard bench-xl
  smoke (temp 0, seed 42, n_probs 5, profiler off). Per turn it banks the five
  fields + SHA-256 + the full response to `s9a-raw.jsonl`. The analyzer
  labels each session's regime from turn-1 prompt speed (fast ≥ 200 tok/s,
  slow ≤ 150, else indeterminate), refuses cross-regime identity claims, and
  classifies a same-regime first divergence as INSTRUMENT-NOISE only when it
  is a top-2 swap with margin ≤ 0.25 in both sessions (margins from the
  server's own per-token logprobs); anything else is CONTROL-UNSTABLE. It also
  cross-checks `first_token_id` against the first sampled id in
  `completion_probabilities` on every turn.

## Deviations from the design's file list (both forced, both minimal)

1. **`tools/server/server-task.h` was touched** although the design named only
   server-task.cpp / server-context.cpp / ggml-cuda.cu + the harness. The
   result fields must live on `server_task_result_cmpl_final`, whose
   definition is in the header; there is no other channel from slot to JSON.
2. The getter is declared locally in server-context.cpp (plain C++ declaration
   matching the exported definition) instead of via ggml-cuda.h, to avoid
   adding a backend header include to the server target.

## Harness bring-up (two failed gate attempts, both harness bugs, banked)

- Attempt 1 (git_sha 735284946, elapsed 0 s): the harness read the prompt from
  a repo path that does not exist on this machine; the standard smoke prompt
  lives at `C:\Users\zackm\bench-xl.txt`. Fixed via a `-PromptFile` parameter.
- Attempt 2 (git_sha 0ce8a2d8b, elapsed 0 s): the harness addressed the server
  binary under a guessed in-repo build tree; the real binary is
  `C:\AI\rdna-spike\build\bin\llama-server.exe`. Fixed via a `-ServerExe`
  parameter defaulting to that path. Both fixes were folded into the Task 04
  commit by amend (the commit was unpublished), so the task still lands as one
  commit; the failed attempts' gate JSONs are in `C:\Users\zackm\gate-results`
  (S0T4-s9a-20261202-132945 and -133423).

## Acceptance (paired OFF-vs-OFF, gate run S0T4/s9a) — PASS

Gate result `gate-S0T4-s9a.json`: git_sha `7311068aa3b258a6e7a5ba1a16ff7561103d29c8`,
elapsed 1630 s, verdict RAN, Strata restarted healthy. (The commit was amended
once after this run to fold in a one-line analyzer fix — it now reads the raw
JSONL as utf-8-sig because PowerShell's Add-Content writes a BOM; scripts
only, no server code changed. Final Task 04 commit: see git log; the gate
JSON's SHA names the otherwise-identical pre-amend commit.)

| session | regime (turn-1 prompt) | turns | SHA-256 (all turns) |
|---|---|---|---|
| off1 | slow (58.95 tok/s) | 3 | `fc9e9cbb…` |
| off2 | slow (80.39 tok/s) | 3 | `fc9e9cbb…` |

- All five fields populated on all 6 turns: finish_reason `stop`,
  stop_type `eos`, first_token_id 271, logits_finite `true`, graph_aborts 0.
  first_token_id cross-checked against `completion_probabilities[0].id` by
  the analyzer on every turn — consistent.
- Analyzer verdict (`s9a-analysis.json`): **IDENTICAL** — all 3 turn pairs
  byte-identical within the same (slow) regime, so no divergence
  classification was needed; the margin rule stands exercised in code for
  future runs. The shared SHA is the Task 02 slow-regime trajectory — the S9a
  metadata did not perturb outputs.
- off1's prompt pass stalled for ~4 minutes mid-run (pass average dragged to
  59 tok/s while C: free dipped to ~10.9 GiB — machine-level paging pressure,
  not the build: the stall was in prompt processing, which none of this
  task's code touches; off2's pass ran clean at ~85 tok/s). Noted for the
  record; the run still completed inside the gate timeout.

## Banked raw evidence (this directory)

`s9a-raw.jsonl` (full responses), `s9a-analysis.json`, `srv-s9a-off1.err`,
`srv-s9a-off2.err`, gate result JSONs `gate-S0T4-s9a.json` (acceptance run)
plus `gate-S0T4-s9a-attempt1.json` / `gate-S0T4-s9a-attempt2.json` (the two
harness bring-up failures described above).
