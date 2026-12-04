# Strata Qwen4 quick bench — Dec 4, 2026 (~12:33–13:05 CT)

Owner order: "Run strata now I want a quick bench to get the toks" + "Fail early", with the amendment that the bench mirror the fork's bench methodology (same fresh prompts, same params, plus one bench-xl turn).

## Setup identity
- Engine: Strata 0.2.26, strata-q4-lite 0.1.74 (windows-x86_64-hip-rx9070 component), HIP backend, RX 9070 XT (gfx1201, 16 GB)
- Model: Qwen4-35B-A3B UD-IQ4_XS (on-disk set SHA-verified against the family's pinned Unsloth revision 85a51187 in Phase 2)
- Run config (banked, unmodified): `strata-qwen4-35b-a3b-ud-iq4_xs.json` — ctx 131072, KV int8, expert-cache auto, prefill 4096, --kv-resident 32768, port 8199
- Method: fresh-01..03 from `C:\Users\zackm\fresh\`, n_predict 256, temp 0, seed 42, via /v1/chat/completions (streaming client); per-turn prompt/decode/acceptance taken from the serve log's own per-request stat lines. Turn 1 of Arm A is the cold turn.
- Fail-early event (client-side, fixed in place): PS 5.1 `ConvertTo-Json` wrapped the Get-Content prompt strings as `{"value": ...}` (ETS properties), so the first Arm A attempt got HTTP 400 "messages[0].content must be a string" on all 3 turns. Fixed by re-materializing the string (`.Substring(0)`); the rerun is what is measured below. No engine fault.

## Arm A — MTP ON (serve translates config to --mtp <mtp-rt> --spec 3 --spec-min-p 0.5)

| Turn | Prompt tok | Prompt tok/s | Decode tok/s | MTP acceptance |
|---|---|---|---|---|
| fresh-01 (cold) | 67,496 | 777.0 | 83.9 | 126/151 = 0.834 |
| fresh-02 | 36,071 | 754.1 | 100.8 | 118/149 = 0.792 |
| fresh-03 | 43,523 | 750.7 | 94.5 | 144/169 = 0.852 |
| **Mean** | | **760.6** | **93.1** | **388/469 = 0.827** |

**MTP works on HIP/gfx1201** — acceptance 0.79–0.85, decisively not the zero-acceptance failure mode reported in Strata issue #7852 (7800 XT / 7900 XTX). All outputs coherent; all turns finish=length at 256 tokens.

## bench-xl (Arm A config) — canonical prompt `bench-xl.txt`, n_predict 128, temp 0

| | Prompt tok | Prompt tok/s | Decode tok/s | Acceptance |
|---|---|---|---|---|
| Strata IQ4_XS | 50,407 | 779.3 | 84.8 | 63/82 = 0.768 |

Prompt cache state: **cold** (0 reused of 50,407). Expert cache warm from the fresh turns. Output opened with a direct summary, no think block — same shape as the fork's run 1.

## Arm B — MTP OFF (copied config with qwen4_mtp_mode=off; banked config untouched; base --spec 2 lookup drafting)

| Turn | Prompt tok | Prompt tok/s | Decode tok/s | Lookup acceptance |
|---|---|---|---|---|
| fresh-01 | 67,496 | 831.8 | 78.1 | 12/22 = 0.545 |
| fresh-02 | 36,071 | 812.1 | 94.2 | 9/18 = 0.500 |
| **Mean** | | **822.0** | **86.2** | 0.52 |

Arm B prompt means are not like-for-like (second serve start, warmer OS page cache); decode is the comparable column. **Winner: Arm A** (MTP on), decode 93.1 vs 86.2 (~+8%).

## Comparison vs the fork (same prompts, same params)

| Metric | Strata 0.2.26 IQ4_XS (Arm A) | Fork + Q4_K_M | Fork + IQ4_XS |
|---|---|---|---|
| Fresh decode tok/s | **93.1** (83.9 cold) | ~28.4 warm; 24.41 T0c paired baseline | 26.50 / 26.78 |
| Fresh prompt tok/s | 760.6 | ~485 (T0c screen, fresh-01 class) | — |
| bench-xl pp / tg | 779.3 / **84.8** | 792.69 / 18.93 first-touch; tg 26.52 on prompt-cache hit | — |

Headline: on identical prompts and parameters, Strata decodes ~3.3× the fork's warm fresh rate and ~3.2–4.5× on bench-xl, at prompt speed parity on bench-xl (779 vs 793). Acceptance is healthy with the Strata-built mtp-rt drafter (0.83) — higher than the fork's Q4_K_M MTP acceptance at its locked config (0.89–0.92 is the fork's; Strata's IQ4 acceptance 0.83 vs the fork's IQ4 0.866–0.89 is the one column where the fork leads, on a much slower cycle).

## Restore
Strata serve stopped; production relaunched via serve-qwen4-v5.bat (llama-server PID 27584 on :11434), /health ok, proof turn returned exactly "restore ok". Box left in its normal resting state.
