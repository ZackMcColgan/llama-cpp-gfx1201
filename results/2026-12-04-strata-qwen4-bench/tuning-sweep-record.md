# Strata Qwen4 Tuning Sweep Record

Dec 4, 2026 — Strata 0.2.26 / q4-lite engine 0.1.74 (windows-x86_64-hip-rx9070, RX 9070 XT / gfx1201),
model Qwen4-35B-A3B UD-IQ4_XS, ctx 131,072. Method: copied configs only (the banked Phase 2 config
`strata-qwen4-35b-a3b-ud-iq4_xs.json` was never edited), fresh-01..03 prompts, n_predict 256, temp 0,
seed 42, /v1/chat/completions, per-turn prompt/decode tok/s + draft acceptance from the serve log's own
stat lines. Per-cell banks: [STRATA-TUNE] in `C:\AI\rdna-spike\route2-progress.md`.

## Winner

**L3a-k8v4** — the banked config with exactly two changes:

- `qwen4_mtp_spec` 3 → **2** (spec depth; the Leg 1 win)
- `--kv` int8 → **k8v4** (the Leg 3 win)

Everything else identical to the banked config: --kv-resident 32768, --prefill 4096, --expert-cache auto,
--vram-reserve-mib 512, --max-context 131072, min-p 0.5 (fixed, see below).

- Decode mean **106.2 tok/s** vs the 93.1 baseline = **+14.0%** (cross-regime; see regimes note).
- Same-regime (pin-capped) vs the capped control: 106.2 vs 105.2 = +0.9%. The dominant effect is the
  spec-depth change: uncapped spec 2 measured 100.1 (+7.5% over baseline) in Leg 1.
- Saved at `C:\Users\zackm\strata-tune\WINNER-config.json` (copy of the L3a-k8v4 cell config).
- Tie note: L3c (--kv-grow + k8v4) posted the identical decode mean (106.2). L3a takes the win on
  prompt speed (916.1 vs 904.3 tok/s); L3c had the better acceptance (0.889 vs 0.828) and is the
  recorded alternate.

## Results — uncapped regime (no STRATA_ARENA_PIN_GIB)

| Cell | Change vs banked | Decode mean | Prompt mean | Acceptance |
|---|---|---|---|---|
| Baseline (quick bench) | spec 3, int8, kv-res 32768 | 93.1 (83.9 cold / 100.8 / 94.5) | 760.6 | 0.827 |
| L1-spec3 (cell 1) | rerun of baseline | SERVE FAILED (health gate) | — | — |
| L1-spec2 | spec 3 → 2 | **100.1** | 832.0 | 0.889 |
| L1-spec3-drift | spec 3 (drift control) | 97.3 | 836.1 | 0.769 |
| L1-spec4 | spec 3 → 4 | 92.0 | 831.2 | 0.731 |
| L2-kv20480 | spec 2 + --kv-resident 20480 | NEVER SERVED | — | — |
| L2-kv65536 | spec 2 + --kv-resident 65536 | NEVER SERVED | — | — |

bench-xl on the baseline (quick bench): pp 779.3, tg 84.8, acceptance 0.768.

**Drift control:** the spec-3 config measured 93.1 in the quick bench (~12:50 CT) and 97.3 in its
in-grid rerun (~13:20 CT) — +4.5% session drift. Same-session, spec 2 beats spec 3 by +2.9%
(100.1 vs 97.3); against the original 93.1 baseline the spec-2 gain is +7.5%.

**Leg 1 verdict:** spec depth 2 is the winner (100.1). Depth 4 over-drafts (acceptance 0.731) and
depth 3 sits between. **Leg 2 verdict:** neither --kv-resident variant ever produced a serving
process (see start-fragility appendix) — 32768 stands, recorded as a build limitation of this
engine build on this machine, not as a tuning loss.

## Results — pin-capped regime (STRATA_ARENA_PIN_GIB=10)

After the pinned-memory exhaustion made uncapped starts unreliable (appendix), the remaining cells
ran with the engine-prescribed pin cap, and the control was re-run in-regime. A capped probe of the
banked config (single fresh-01) posted prompt 886.7 / decode 90.8 vs ~92.8–93.1 uncapped on the same
config (~2% on that turn); the capped control cell then measured *above* its uncapped run, so the
cap is treated as performance-neutral within session variance.

| Cell | Change vs banked | Decode mean | Prompt mean | Acceptance |
|---|---|---|---|---|
| CTRL-spec2 (control) | spec 2 | 105.2 | 880.7 | 0.892 |
| L3a-k8v4 | spec 2 + --kv k8v4 | **106.2** | 916.1 | 0.828 |
| L3b-pcie080 | spec 2 + --pcie-frac 0.80 | FAILED TO SERVE (capture stall ×2) | — | — |
| L3b-pcie100 | spec 2 + --pcie-frac 1.00 | 94.4 | 838.3 | 0.904 |
| L3c-kvgrow | spec 2 + --kv-grow + k8v4 | 106.2 | 904.3 | 0.889 |
| L3d-prefill8192 | spec 2 + --prefill 8192 (prompt check) | FAILED TO SERVE (HIP 719 ×2) | — | — |

**bench-xl on the winner** (production variant, see below; warm cache): **pp 853.8, tg 85.4,
acceptance 0.833** vs the baseline's pp 779.3 / tg 84.8 (+9.6% prompt, +0.7% tg).

**Leg 3 verdicts:** k8v4 helps (+0.9% decode, +4.0% prompt over the capped control — Neon's
top-ranked addition was right, at the low end of its +3–8% estimate on prompt, ~+1% on decode).
--kv-grow + k8v4 ties k8v4-with-resident on decode. --pcie-frac 1.00 *hurts* (−10.3% vs control);
0.80 produced no measurement (two capture-stalled starts). --prefill 8192 produced no measurement
(two HIP 719 starts).

## Not run / inexpressible

- **spec-min-p axis (Leg 1's second axis): not expressible.** The serve layer strips
  `--spec`/`--spec-min-p` from config args (serve/qwen4_kind.py) and
  `strata_control/qwen4_family.py` hardcodes GGUF_SPEC_MIN_P = 0.5. The depth axis ran via the
  `qwen4_mtp_spec` config key at fixed min-p 0.5. Documented, not forced — no installed code edited.
- **Explicit --expert-cache sizing (original Leg 2b): dropped per the Neon amendment** — source
  verification showed `auto` already claims every free MiB after KV + reserve; an explicit number
  can only under-claim or OOM.
- Hard rules honored throughout: STRATA_MTP_PREFILL_SYNC never touched (HIP sync default),
  no --spec-split, no --deterministic, --vram-reserve-mib 512 in all measured cells.

## Production variant (start reliability)

In the machine's current state (appendix), the production serve uses the winner config with
**--vram-reserve-mib 3584** and the **STRATA_ARENA_PIN_GIB=10** environment variable. The raised
reserve forces the expert-cache auto-sizer to leave ~3 GiB more VRAM headroom, which eliminated the
verify-capture stall: the variant loaded first-attempt in ~19 s (fresh-01 cold: prompt 883.5 /
decode 85.7) where the reserve-512 winner config had just stalled three starts in a row. Both
crutches are start-reliability measures for a depleted OS resource pool, not performance settings;
on a fresh boot they can be dropped (the measured winner above is the reserve-512 config).

## Appendix — start fragility (why this sweep took nine driver versions)

Serve starts degraded across the day in three distinct failure modes, all traced in the engine log:

1. **HIP error 719 / pinned-memory exhaustion.** The engine page-locks ~12.9 GiB of expert-arena
   ranges per start. After ~15 starts the OS began refusing further page-locked allocations:
   `verify: mapped staging allocation failed [pinned-memory-exhausted] the OS gave no more
   page-locked memory`, followed by `strata serve: verify: stream create failed` and HIP 719
   `unspecified launch failure`. A process census found no zombie holder (the only Strata process
   is the app's own Dec 2 serve on :8080) — the OS locked-page pool itself depletes across starts
   and recovers slowly. The Windows commit limit shrank in step across the day (90.3 → 74.9 →
   63.4 GiB per the engine's own serve lines). Remedy (engine-prescribed in its log):
   STRATA_ARENA_PIN_GIB=10 — pinned ranges fell to ~6.15 GiB and starts recovered immediately.
2. **Verify-capture stall.** Starts that survived mode 1 could stall silently after
   `captured the 1-token window`: in stalled starts the expert-cache sizer kept ~5,190 slots,
   leaving only ~645 MiB VRAM free (healthy starts: ~4,602 MiB), and the 2-token capture never
   completed. Remedy: --vram-reserve-mib 3584 (forces headroom) and retry-on-stall (a fresh start
   re-rolls the sizer). A 90 s log-silence detector in the health gate replaced 300–600 s timeouts.
3. **RAM/commit pressure on chained starts.** A killed engine's 16.25 GiB locked arena returns to
   available RAM slowly (`the expert arena needs 16.25 GiB of RAM and 15.54 GiB is available;
   waiting up to 20 s for it (another engine still exiting?)`); starts launched into <22 GiB free
   RAM fell back to mmap experts or failed. A RAM-settle gate (≥22.5 GiB free) fixed the chaining.

Long GPU-quiet idles (780–900 s) cleared mode 1 exactly once (the 15:57 CT probe: loaded in ~35 s,
baseline reproduced at 93.1) but did not hold. **A reboot is the clean reset for the locked-page
pool** and is recommended before any future bench session; all production serving until then should
keep the pin cap + raised reserve above.

Drivers v1–v9 and the probes are preserved in `C:\Users\zackm\strata-tune\` on the PC; every cell
result above is banked under [STRATA-TUNE] in `C:\AI\rdna-spike\route2-progress.md`.

## Addendum — soak gate and cutover (Dec 4, evening)

**Phase S soak: PASS** (Dec 4, 19:40 CT, winner production variant, arena-resident): 24-turn
session with the sandbox's real tool schemas, 31 valid tool calls, 0 malformed, 0 hangs; context
grown to 110,645 tokens; reuse ~99.9% on follow-ups at depth; decode above 64K context
78.2–102.6 tok/s (bar 70).

**Cutover: COMPLETE** (Dec 4, ~21:10 CT): the winner production variant serves persistently on
:11434 (`serve-strata-11434.bat`, config `PROD11434-config.json` — the banked config untouched),
web-ui env flipped to LLM_ENGINE=strata with model qwen4-35b-a3b-ud-iq4_xs, /api/engine verified
truthful, and a real UI proof thread executed workspace_run_command successfully in 8.5 s wall.
One wiring find: pods reach the serve as Host `llm-service:11434`, which Strata's DNS-rebinding
protection rejects until `allowed_hosts` names it — added to the copied production config only.
reasoning_effort 'medium' probed: HTTP 200, coherent. After the owner's 19:53 CT reboot, early
serve starts landed in the engine's mmap-experts mode (fresh-boot RAM profile left it <16.25 GiB
for the expert arena; 31.7 tok/s at 67K context); the final production start is arena-resident.
Full close-out: `PROGRAM-PARKED.md` in this folder.
