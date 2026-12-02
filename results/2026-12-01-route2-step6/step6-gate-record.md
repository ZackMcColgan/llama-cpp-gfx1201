# Route-#2 Step 6 Gate Record — K=5 verify-6 + suffix/n-gram drafting

**Branch:** `review/step6-verify-k5` (from main `f52965474`)
**Commits under test:**
- `617213fc1` — `perf(spec): add opt-in GGML_MOE_VERIFY_K5 knob for K=5 verify-6 drafting`
- `a5017e71c` — `perf(spec): add opt-in GGML_MOE_SUFFIX_DRAFT knob with hybrid MTP DraftPolicy`
- Head gated: `a5017e71c81bc80d95d2375bb9d4b4520c897bca` (verified in every gate result JSON)
**Audit:** driver first-hand, CLEAR WITH CONDITIONS (Dec 1, ~6:27 PM CT). Conditions met below (engagement proof first).
**Gate run:** Dec 1, 2026, 6:31–7:35 PM CT. All runs through the gate wrapper; stack down between jobs; `:8080/health` refuses after each job.
**Verdict: MISS on all three configurations. DO NOT LAND. Branch banked; main unchanged at `f52965474`.**

## Bars (from the driver authorization)

- tok/s ≥ 1.08× the Phase 3 end state = 1.08 × 13.78 = **≥ 14.89 tok/s**, at acceptance **p ≥ 0.87**.
- Reference is main `f52965474` (13.78 tok/s official); same-gate control is graded alongside and named.
- Gate A clean + no token-instrument kill + engagement proven, per configuration.

## Gate A — PASS

`R2S6-gateA-20261201-183144.json`, 124 s, pre_vram 2264 MiB, git_sha verified `a5017e71c`.
- test-backend-ops MUL_MAT_ID: **1085/1085 tests passed** (2/2 backends).
- bench-moe-tq `--check-ref v2`: batch-1 / shared-10 / disjoint-40 / verify-4 all **max_abs_diff = 0.000000**, worst_linf 0.000000 (both drafting knobs unset).

## Engagement proof — PROVEN for all three on-arms (first-hand from server logs)

The audit's conditions required the override log lines before any number is graded. All present:

- K5 arm: `common_speculative_apply_env_overrides: GGML_MOE_VERIFY_K5=1 raised draft.n_max 3 -> 5 (draft kv_window=16384)`
- Suffix arm: `common_speculative_apply_env_overrides: GGML_MOE_SUFFIX_DRAFT=1 enabled suffix drafter (types=draft-mtp,suffix)`
- Both arm: both lines fired in the same session (`...VERIFY_K5=1 raised draft.n_max 3 -> 5...` + `...SUFFIX_DRAFT=1 enabled suffix drafter (types=draft-mtp,suffix)`).

No arm is inert. The numbers below are gradeable.

## Token identity — INSTRUMENT-NOISE (no kill declarable)

3 turns × 128 tokens each, knob-off control in TWO separate server sessions (corrected instrument). Full texts saved under `aplus/` alongside this record's sources.

| arm | turn 1 | turn 2 | turn 3 |
|-----|--------|--------|--------|
| off1 | 9669C2CBA2 | B72B609C69 | 9669C2CBA2 |
| off2 | 0ABBBDC886 | 95BA513B6A | 7243298E4D |
| k5 | 5A90FCC1B1 | F218D397FB | 5A90FCC1B1 |
| sfx | 05C6FC7488 | 05C6FC7488 | 05C6FC7488 |
| both | 0ABBBDC886 | 0ABBBDC886 | 0ABBBDC886 |

First-divergence positions (char index; `None` = byte-identical):

- off1 vs off2, same turn: **208 on all 3 turns** — the control diverges from *itself* across restarts at char 208 on every turn.
- off1 t1 vs t3: identical. off2 t1 vs t3: diverge at 520.
- k5 vs off1: 236 all turns; vs off2: 208 all turns. k5 t1 vs t3 identical.
- sfx vs off1: 236 all turns; vs off2: 208 all turns. sfx t1 vs t3 identical.
- both vs off1: 208 all turns; vs off2-t1: identical; vs off2-t2: 422; vs off2-t3: 520. both t1 vs t3 identical.

**Ruling:** condition (a) of the corrected instrument fails outright — the same-arm restart control is byte-stable on *no* turn this gate (off1 and off2 share no hash on any turn). No cross-arm divergence can therefore be a kill. Moreover every on-arm text sits inside the control's own variation envelope: the cross-arm divergence positions (208, 236, 422, 520) are exactly the positions where the control diverges from itself. Recorded as INSTRUMENT-NOISE with all hashes. Note the on-arms are *more* stable within session than the control (sfx 3/3 identical, both 3/3 identical, k5 2/3 identical vs off2 1/3 identical) — the drafting paths do not add nondeterminism beyond the baseline near-tie flips.

## Mode 2 smokes — server tok/s (tg, primary instrument)

5 turns × 128 tokens, 131K, MTP on, temp 0, seed 42. Turn 1 is the warmup turn (pp ≈ 450); graded on turns 2–5.

| run | t1 | t2 | t3 | t4 | t5 | turns 2–5 mean |
|-----|----|----|----|----|----|----------------|
| ctl-a | 10.90 | 13.40 | 14.08 | 13.88 | 14.21 | 13.89 |
| ctl-b | 10.93 | 13.87 | 12.39 | 12.91 | 13.73 | 13.22 |
| **control combined** | | | | | | **13.56** |
| k5-a | 10.52 | 12.54 | 12.80 | 12.66 | 13.38 | **12.85** |
| sfx-a | 8.90 | 10.30 | 10.07 | 10.68 | 11.56 | **10.65** * |
| both-a | 10.33 | 12.09 | 10.99 | 10.39 | 12.05 | **11.38** |
| both-b | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** † |

\* sfx-a turns 1–4 produced only 108/105/109/108 tokens (turn 5: 128). See anomaly below.
† both-b produced exactly 1 token per turn (empty completions, hash DA39A3EE5E). See failure below.

## Mode 2 profiler wall (same-method comparison; tg governs)

`aggregate.py` (mode=2/width=4 rows, drop first 4, pair consecutive rows), `accept.py` (E[L] = mean verify width 2..8 after the same warmup cut; p inverted from E[L] = (1 − p^(K+1))/(1 − p)).

| run | n pairs | wall ms | sched | update | fill | gpu_active | hit | E[L] | p (model) |
|-----|---------|---------|-------|--------|------|-----------|-----|------|-----------|
| ctl-a | 125 | 207.89 | 161.56 | 33.66 | 32.90 | 78.15 | 0.752 | 3.55 | 0.920 |
| ctl-b | 131 | 213.46 | 157.93 | 42.28 | 41.34 | 80.41 | 0.743 | 3.50 | 0.912 |
| **control combined** | 256 | **210.74** | 159.71 | 38.08 | 37.22 | 79.30 | 0.747 | **3.53** | **0.916** |
| k5-a | 33 | 206.12 | 149.01 | 42.59 | 41.78 | 77.90 | 0.746 | 4.62 | **0.894** |
| sfx-a | 66 | 233.53 | 144.04 | 74.87 | 74.08 | 78.75 | 0.761 | 2.99 | **0.808** |
| both-a | 32 | 220.71 | 148.03 | 58.32 | 57.36 | 79.00 | 0.737 | 4.14 | **0.849** |
| both-b | 3 | 90.32 | 78.37 | 1.77 | 0.98 | 52.90 | 1.000 | — | — (degenerate) |

Method notes: (1) the acceptance method reads E[L] 3.62 at K=3 vs the design's observed 3.47 (+4%) on the Phase 2 control — treat p as same-method approximate; the tok/s bar is decided by tg, not by p. (2) The wall method pairs width-4 rows only; at K=5 verify widths spread 2..6, so k5/both-a have few width-4 pairs (n=33/32 vs control 256) and their wall numbers are less comparable — tg is the primary instrument for the tok/s bar. (3) sfx-a's update/fill roughly doubles vs control (74.87/74.08 vs ~38/~37) — the suffix harvest/fill path is expensive per cycle.

## Anomalies (suffix path)

1. **sfx-a early termination:** turns 1–4 stopped at 108/105/109/108 of 128 tokens. Slot-release lines show normal release (`truncated = 0`, n_tokens ≈ 50,491–50,511); the smoke inner does not capture the stop reason, so this is recorded as an unexplained early-termination anomaly, not a graded kill. Consistent with the suffix draft proposing an EOS/stop sequence the target accepts at a near-tie position — but the stop reason was not captured, so the mechanism is unproven. The identity runs with the same knob produced full 128-token completions in all 3 turns.
2. **both-b total failure:** all 5 turns produced exactly 1 token (empty content). Server log shows both knobs engaged and no error; slot releases show n_tokens = 50,384 (prompt + 1 token) on every turn — generation ended at the first token in every turn of this session, while the identical both-a session produced full 128-token turns. The hybrid is run-to-run unstable: it works in one session and returns empty generations in the next. This is a real failure of the hybrid configuration (not a measurement artifact), and it fails the configuration on reliability alone even before the tok/s bar.

## Grading vs bars (tok/s ≥ 14.89 at p ≥ 0.87)

| config | tok/s (tg) | vs bar | vs same-gate control 13.56 | p | vs bar | verdict |
|--------|-----------|--------|---------------------------|---|--------|---------|
| K5 only | 12.85 | −13.7% | −5.2% | 0.894 | PASS | **MISS** |
| Suffix only | ~10.65 | −28.5% | −21.5% | 0.808 | MISS | **MISS** |
| Both | 11.38 | −23.6% | −16.1% | 0.849 | MISS | **MISS** (both-b failure) |

No configuration passes both bars. **Nothing lands.**

## Diagnosis

- **K5:** raises E[L] +31% (4.62 vs 3.53) almost exactly as modeled (4.69 @ p=0.90), and p holds at 0.894 — the draft quality is there. But the wider verify costs more wall per cycle than the extra accepted tokens return: tg falls 5.2% vs the same-gate control. The verify-6 width-6 rows dominate the cycle; the host feed (sched ~149 + update ~43) does not shrink with K. Wider verify is a dead end on this host-feed-bound stack.
- **Suffix:** drafts are mostly rejected (E[L] *falls* to 2.99, p 0.808) and the harvest/fill path doubles host update cost (74.87 vs ~38). The n-gram drafts do not match the bench prompt's continuation distribution, and the mechanism carries the EOS-poisoning failure mode (early termination in sfx-a, total failure in both-b).
- **Hybrid:** inherits both costs; p 0.849, tg 11.38, and one session in two returns empty generations.

## Audit scope item (driver verdict, recorded per instructions)

The `common.h` change (verify-width reservation floor of 7 when SUFFIX is among the types) is NOT env-gated — it affects any suffix-enabled run, including plain CLI suffix users. It does not affect MTP-only runs (production and the off-knob arms), so off-knob identity holds for this program. Any future landing of the suffix commit must carry this as a known scope item.

## Cross-reference: Step 5 token ruling (driver, Dec 1 ~6:27 PM CT)

Fusion 1 and Fusion 3 divergences in Phase 3 are REAL mechanism effects, NOT instrument noise: the off control was byte-stable across restarts on turns 1 and 3, the turn-2 flip at char 520 is reproducible restart noise, and F1 (char 229) / F3 (char 49) diverge on turns where the control IS stable, at consistent positions distinct from the noise position. Per-turn refinement of the instrument: a consistent-position divergence on control-stable turns is a kill even when another turn carries restart noise. (Both fusions already died on measurement, so the ruling is moot for disposition; it is recorded here for the campaign final table.)

## Phase 5 decision

SKIPPED. Phase 4 concluded ~7:40 PM CT; the Step 2 arena-freeze retry needs a fresh builder + first-hand audit + full gate (~2.5 h), which cannot conclude today, and Zack's Dec 1 order is that the ladder finishes today with no babysitting tomorrow. Launching a builder now would strand a live, ungated builder overnight with no coordinator. The retry spec is fully banked in the campaign record (one-line fix: scope the `!cold_ok` decline at `moe-expert-cache.cu:5455` to the layer instead of the whole layer; gate at FREEZE_AFTER_TURNS=0 under the corrected instrument + smokes at FREEZE_AFTER_TURNS=2 / SEED_HEAT_PCT=70 / MOE_ADAPT_ASYNC=0; bars host_sched < 200 ms frozen, hit ≥ 0.65, wall improves).

## Sources

- Gate result JSONs: `R2S6-gateA-20261201-183144`, `R2S6-idOff1-20261201-183513`, `R2S6-idOff2-20261201-183946`, `R2S6-idK5-20261201-184418`, `R2S6-idSfx-20261201-184855`, `R2S6-idBoth-20261201-185332`, `R2S6-smkCtlA-20261201-185816`, `R2S6-smkCtlB-20261201-190819`, `R2S6-smkK5A-20261201-191356`, `R2S6-smkSfxA-20261201-191930`, `R2S6-smkBothA-20261201-192505`, `R2S6-smkBothB-20261201-193152` (VM scratch `results/`).
- Profiler JSONLs: `prof-s6-ctl-a/b`, `prof-s6-k5-a`, `prof-s6-sfx-a`, `prof-s6-both-a/b` (VM scratch).
- Completion texts: `aplus/aplus-s6-id-*.txt` (VM scratch).
- Gate scripts: `s6-*.ps1`, `accept.py`, `aggregate.py` (VM scratch).
