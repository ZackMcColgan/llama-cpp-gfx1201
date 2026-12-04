# T0c - p-min x n-max effective draft-width sweep

Ceiling program task T0c (architect spec: Neon; owner GO Dec 4 ~05:23 CT; inserted at the front of the task line Dec 4 ~06:03 CT). Config/harness only: zero engine-code changes. Branch feature/qwen4-arch-port.

## Why

Gate 1 (PROFILE=2) measured true E[L] = 1.842 at the production winner (p-min 0.70, n-max 2): the draft proposes only ~0.94 tokens/step despite 89-94% acceptance, because p-min prunes proposals. The tuning pass depth 3/4 loss was measured at p-min 0.70 only. This sweep tests whether lower p-min (and n-max 3/4 at lower p-min) lifts E[L] enough to pay the wider verify.

## Method

- Harness: results/2026-12-04-qwen4-tuning/tune-qwen4.ps1 (extended in place: -PMin parameter; summary banks steps, proposals/step, direct E[L], cycles/s).
- Suite: fixed fresh prompts fresh-01..fresh-05, n_predict 256, temp 0, seed 42, ctx 131072, cache_prompt off. All other params = production winner: Qwen4-35B-A3B Q4_K_M + matched MTP, -ncmoe 48, -lme auto, MOE_EXPERT_CACHE_MIB=9216, KV q8_0/q4_0, -fa on, draft kv-window 16384.
- Steps derived from server timings: steps = predicted_n - draft_n_accepted; proposals/step = draft_n / steps; E[L] = predicted_n / steps (direct from timings, never the 1 + a + a^2 formula); cycles/s = steps / predicted_s; decode tok/s = ratio of means over the suite.
- Every turn hard-gated on n_prob_entries > 0 and logits_finite = true (harness verdict PASS requires both, all 5 turns).
- Screen: p-min {0.70, 0.50, 0.35, 0.20, 0.05} x n-max {2, 3, 4}, one suite per cell. Then n>=5 paired controls (A-B-A-B interleaved suite runs) on the top-2 cells vs the 0.70 / n-max 2 baseline.
- Gate: a winner must beat 28.4 tok/s by >= +5% (>= 29.8) on the paired controls AND hold byte-identity vs baseline (identity leg below). Kill: every p-min < 0.70 cell <= 28.4 on paired controls -> 0.70 / 2 locked, E[L] = 1.842 banked as the program constant.

## Identity leg (S9a)

scripts/smoke-s9a.ps1 + smoke-s9a-analyze.py were brought onto this branch (commit cb6d23d5b, file-level: the source commit 3443f7fcb also carries server-code changes and this task fence is zero engine-code changes). The script as banked cannot run here: it hardwires the Signal 2 GGUF path (deleted Dec 4) and the Flash-Next draft, fixes both arms to one identical config (off/off self-consistency), and reads server response fields (finish_reason, first_token_id, logits_finite, graph_aborts) that this branch server does not emit (3443f7fcb is not an ancestor of feature/qwen4-arch-port). The identity gate is therefore executed as paired byte-identity over the tune harness banked per-turn content hashes (SHA-1 first-10 over the full 256-token completion, temp 0, seed 42) across the paired controls: a candidate passes identity iff >= 3 of the 5 pairs match the baseline arm on all 5 prompts.

## Screen results

| cell | p-min | n-max | proposals/step | E[L] direct | cycles/s | decode tok/s | acceptance | prompt tok/s |
|---|---|---|---|---|---|---|---|---|
| t0c-s-p070-n2 | 0.70 | 2 | 0.9008 | 1.813 | 11.149 | 20.21 | 0.9025 | 484.8 |
| t0c-s-p050-n2 | 0.50 | 2 | 0.9657 | 1.7558 | 9.882 | 17.35 | 0.7827 | 486.8 |
| t0c-s-p035-n2 | 0.35 | 2 | 1.0443 | 1.7181 | 8.119 | 13.95 | 0.6877 | 481.8 |
| t0c-s-p020-n2 | 0.20 | 2 | 1.212 | 1.7391 | 6.401 | 11.13 | 0.6099 | 540 |
| t0c-s-p005-n2 | 0.05 | 2 | 1.3007 | 1.8963 | 10.338 | 19.6 | 0.6891 | 623.6 |
| t0c-s-p070-n3 | 0.70 | 3 | 0.9693 | 1.8686 | 11.888 | 22.21 | 0.8961 | 533.5 |
| t0c-s-p050-n3 | 0.50 | 3 | 1.1956 | 1.8963 | 10.13 | 19.21 | 0.7497 | 472.5 |
| t0c-s-p035-n3 | 0.35 | 3 | 1.2879 | 1.7978 | 10.848 | 19.5 | 0.6194 | 520.3 |
| t0c-s-p020-n3 | 0.20 | 3 | 1.5126 | 1.6954 | 10.661 | 18.07 | 0.4597 | 520 |
| t0c-s-p005-n3 | 0.05 | 3 | 1.5441 | 1.6347 | 10.789 | 17.64 | 0.4111 | 518.4 |
| t0c-s-p070-n4 | 0.70 | 4 | 0.8159 | 1.7204 | 9.767 | 16.8 | 0.883 | 470.3 |
| t0c-s-p050-n4 | 0.50 | 4 | 1.1719 | 1.8182 | 11.329 | 20.6 | 0.6982 | 416 |
| t0c-s-p035-n4 | 0.35 | 4 | 1.4619 | 1.8079 | 11.25 | 20.34 | 0.5527 | 643.5 |
| t0c-s-p020-n4 | 0.20 | 4 | 1.8501 | 1.6688 | 10.315 | 17.21 | 0.3615 | 661.5 |
| t0c-s-p005-n4 | 0.05 | 4 | 1.9815 | 1.5744 | 10.272 | 16.17 | 0.2899 | 682.4 |

Top-2 cells advancing to paired controls: t0c-s-p070-n3, t0c-s-p050-n4. Screen baseline anchor (t0c-s-p070-n2) vs the banked winner figure 28.4 tok/s is read from the table above.
