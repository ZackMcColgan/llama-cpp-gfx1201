# PROGRAM PARKED — Custom Engine Program Closed, Serving Moved to Strata

Dec 4, 2026. Owner decision (Zack, Dec 4 ~1:13 PM CT, confirmed again Dec 4 8:48 PM CT:
"Get it going — the wire up"): **the custom fork engine program is PARKED and the sandbox's
production serving moved to Strata** (0.2.26 / q4-lite engine 0.1.74). No ceiling-program rung
resumes without a new owner order. The Carbon red-team reservation for ~Dec 8 is RELEASED.

## Headline

| | Decode (warm fresh turns) | Notes |
|---|---|---|
| Fork (Qwen4 Q4_K_M, production until today) | ~28.4 tok/s | bench-xl tg 18.9–26.5; ~5.7 tok/s effective in the UI tool-turn shape |
| Strata, banked config (quick bench) | 93.1 tok/s | prompt 760.6, acceptance 0.827 |
| **Strata, tuned winner (production)** | **106.2 tok/s** | prompt 916.1, acceptance 0.828; bench-xl pp 853.8 / tg 85.4 |

## Winning configuration (production)

- Winner cell **L3a-k8v4** from the tuning sweep (`tuning-sweep-record.md`): banked config with
  `qwen4_mtp_spec` 3 → 2 and `--kv` int8 → k8v4. Everything else as banked (kv-resident 32768,
  prefill 4096, expert-cache auto, max-context 131072, min-p 0.5 fixed by the serve layer).
- Production variant adds `--vram-reserve-mib 3584` (start reliability: forces expert-cache
  headroom so the verify capture never starves) and an `allowed_hosts` entry — pods reach the
  serve as `llm-service:11434` and Strata's DNS-rebinding protection rejects unknown Hosts
  (found live during the cutover; the allowlist lives only in the copied production config).
- Serve: `C:\Users\zackm\serve-strata-11434.bat` (WMI-detached, persistent) →
  config `C:\Users\zackm\strata-tune\PROD11434-config.json`, port **11434**.
  Winner cell config preserved at `C:\Users\zackm\strata-tune\WINNER-config.json`.
  The banked Phase 2 config was never edited.
- Web-ui env: LLM_ENGINE=strata, MODEL_NAME = PLANNER_MODEL = SUBAGENT_MODEL =
  qwen4-35b-a3b-ud-iq4_xs; URLs unchanged (http://llm-service:11434). Manifest
  `deploy/k8s/web-ui.yaml` updated to the same values, left **uncommitted** for owner review.
- /api/engine verified truthful: engine "strata", model qwen4-35b-a3b-ud-iq4_xs,
  max_context 131072, status running.
- Proof thread (real UI thread via the gateway): workspace_run_command executed
  (`echo STRATA_CUTOVER_PROOF & hostname` → SUCCESS, exit 0), model recorded as
  qwen4-35b-a3b-ud-iq4_xs, whole turn 8.5 s wall vs the fork's ~24.6 s comparable shape.
- reasoning_effort: 'medium' probed directly against the Strata API — HTTP 200, coherent
  answer, reasoning channel present. Accepted and mapped sanely; nothing to flag.

## Soak gate (Phase S) — PASS

Dec 4, 19:40 CT, on the winner production variant (arena-resident serving):
24-turn session with the sandbox's real tool schemas — 31 valid tool calls across two segments,
0 malformed, 0 hangs; context grown 580 → 110,645 tokens (32,768 KV-resident boundary crossed
cleanly); prompt-cache reuse ~99.9% on follow-ups at depth (110,621 of 110,645 reused);
decode on every round above 64K context: 78.2–102.6 tok/s (bar: 70).

Post-reboot confirmation (owner restarted the PC at 19:53 CT): the serve reloads first-attempt;
the first post-reboot starts landed in the engine's mmap-experts mode because the freshly booted
machine left it only ~14.4–15.5 GiB of the 16.25 GiB its expert arena needs (decode at 67K
context 31.7 vs 101.3 arena-resident). Once the fork's memory was released, the production
serve on :11434 started **arena-resident** — the gated configuration is what is live.
Operational note: the arena needs ≳19.4 GiB free RAM at serve start; if a future boot starts
the serve while memory is tight it will log `experts via mmap` — restart the serve when RAM
affords and it returns to the arena with no config change.

## The fork — verified fallback

- Fork at commit 7ef7afbc2 (branch feature/qwen4-arch-port) is the rollback. Its serve bat
  `C:\Users\zackm\serve-qwen4-v5.bat` is untouched on disk; it was re-verified live during the
  cutover evening (health ok, proof turn "restore ok" at 20:44 CT).
- **1-command rollback:** stop the Strata serve on :11434, run serve-qwen4-v5.bat, and
  `kubectl -n local-agentic-sandbox set env deployment/web-ui LLM_ENGINE=llamacpp
  MODEL_NAME=qwen4-35b-a3b-q4_k_m PLANNER_MODEL=qwen4-35b-a3b-q4_k_m
  SUBAGENT_MODEL=qwen4-35b-a3b-q4_k_m`. Full sheet banked under [STRATA-SHIFT] in
  `C:\AI\rdna-spike\route2-progress.md`.

## Parked program state

- Ceiling program (T-rungs): HALTED Dec 4 ~1:13 PM CT and now PARKED. Locked results stand:
  T0c draft sweep closed (p-min 0.70 / depth 2 on the fork), honest fork ceiling ~41–44 tok/s —
  a fork-scoped result, never a physics verdict (Strata's 93–106 on the same card is the proof).
- Qwen4 model switch on the fork: complete (Signal 2 deleted on the owner's order; Q4_K_M
  resident model + IQ4_XS set kept on C:).
- Watch items handed to the record: Windows commit limit shrank 90.3 → 63.4 GiB across Dec 4
  (pagefile sizing is the owner's call); the pinned-page pool depletes across many engine
  starts and resets on reboot; Docker vhdx holds ~50 GiB of guest-freed space that cannot be
  compacted on this box (sparse file, no Hyper-V module).

*Sweep detail: `tuning-sweep-record.md` in this folder. Per-cell banks: [STRATA-TUNE] and
[STRATA-SHIFT] in `C:\AI\rdna-spike\route2-progress.md`. Drivers and probes preserved in
`C:\Users\zackm\strata-tune\`.*
