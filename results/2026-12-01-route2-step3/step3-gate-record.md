# Route-#2 Step 3 gate record — grouped fused gate+up+GLU (G2)

Date: 2026-12-01. Branch review/step3-grouped-fused-gate-up @
c4fb3e31e5dcf9de7604fb6f0894bb85d2fc8fd3 (code
38645bf14d29ad829888e99545bfde36041e57fe, from main
f529654743f1b3c0c17c6e017b593e6c279e201b). Driver verdict before the gate:
CLEAR WITH CONDITIONS (first-hand diff review, Dec 1 ~07:40 CT; conditions:
metadata pre-gate live kill-bar; Gate A+ kill-switch A/B; Mode 1 GATE_UP
bar <= 20.0, Mode 2 gpu_active <= 75, kill on Mode 1 saving < 5.0).

Build: build-step1.bat BENCH/TBO/SERVER all exit 0 (rebuilt 2026-12-01
11:43, binaries verified fresh by timestamp against this commit).

## Metadata pre-gate — PASS under the RE-GRADED bar

Morning run (2026-12-01 ~10:57 build) stopped here under the old
scratch==0 bar. A Neon consult (AI Engine Work thread, Dec 1 ~11:20 CT),
verified first-hand by the driver the same morning, re-graded the bar:
for mul_mat_vec_q_moe_grouped (rows_per_block=2, has_gate=true, TQK6
type 41): .vgpr_count <= 64 AND .vgpr_spill_count == 0 (if emitted) AND
.private_segment_fixed_size <= 128 (or delta <= +64 B vs the
has_gate=false incumbent). Neon's evidence: the +32 B is the static
`float tmp_gate[4][2]` array in the non-trellis fallback block, not a
VGPR spill (type 2 at 24→27 VGPR shows the identical +32 B jump); 41 vs
45 VGPR sit in the same allocation bucket; worst-case traffic ~2.2 KB/wave
is noise against the modeled 8–10 ms GATE_UP saving.

Method (re-run on the fresh 11:43 build): carved the embedded device ELFs
from ggml-hip.dll (.hip_fat section, 341,088,592 B); exactly one ELF
contains mul_mat_vec_q_moe_grouped + amdhsa.kernels (6,189,056 B, same
size as the morning carve); llvm-objdump --full-contents -j .note; AMDHSA
MessagePack parsed with the Lever-2 pipeline (meta-dump-s3.py, which also
prints .vgpr_spill_count when emitted). Values are .vgpr_count and
.private_segment_fixed_size for the mul_mat_vec_q_moe_grouped
instantiations, rows_per_block = 2 (has_gate read from the mangled name:
Lb1E = true, Lb0E = false):

| type | has_gate | VGPR | scratch (B) | spill |
|---|---|---|---|---|
| 41 (TQK6) | true | 45 | 68 | 0 |
| 41 (TQK6) | false | 41 | 36 | 0 |
| 42 | true | 46 | 68 | 0 |
| 42 | false | 42 | 36 | 0 |
| 2 | true | 27 | 68 | 0 |
| 2 | false | 24 | 36 | 0 |

Re-graded bars: VGPR <= 64 (45 — PASS), spill == 0 (0 — PASS, emitted),
scratch <= 128 (68 — PASS), delta <= +64 B (68-36 = +32 — PASS).
Identical to the morning measurement on the 10:57 build — the fresh build
reproduces it exactly. Pre-gate PASSES; the gate proceeds.

## Gate A — PASS

Result R2S3-gateA-20261201-114637.json, git_sha verified
c4fb3e31e5dcf9de7604fb6f0894bb85d2fc8fd3, pre_vram 2319 MiB, verdict RAN,
elapsed 288 s (wrapper exit_code field null — systematic wrapper quirk;
the script's own S3_GATEA_DONE marker + TURNS_DONE are the completion
evidence; strata_restarted_healthy true).
- MUL_MAT_ID parity 1085/1085 (ROCm0 OK).
- bench check-ref v2 bit-exact: max_abs_diff 0.000000 on batch-1 / shared-10 / disjoint-40 / verify-4; worst_linf 0.000000.
- PROFILE=0 smoke (s3-m0, 3 turns @131K MTP-on): PROFILE_CYCLE lines 0; degenerate lines 0; all 3 turns hash 4CAA9AE9C2 (deterministic); graceful stop. Off-knob identity confirmed empirically.

## Gate A+ — kill-switch token A/B — DIVERGENT, KILL

Arenafix smokes, temp 0 seed 42, 3 turns @131K MTP-on; full completion text
saved per turn (results/2026-12-01-route2-step3/aplus/aplus-s3-aplus-on|off-turnN.txt).
- Arm ON (switch unset, fused gate+up+GLU): turn hashes 1FB6B2DA1A / 1FB6B2DA1A / 63DFEA5773. TURNS_DONE, 0 degenerate.
  Result R2S3-gateAplusOn-20261201-115421.json, git_sha verified c4fb3e31e, pre_vram 2319 MiB, RAN, 176 s.
- Arm OFF (GGML_CUDA_MOE_VERIFY_GROUPED_GATE=0, plain grouped kernel): turn hashes 6E486BB00F / 6E486BB00F / 6E486BB00F. TURNS_DONE, 0 degenerate.
  Result R2S3-gateAplusOff-20261201-115904.json, git_sha verified c4fb3e31e, pre_vram 2319 MiB, RAN, 178 s.
- Comparison (exact text, all 3 turns): DIVERGENT at the SAME position in
  every turn — first divergent character 236 of the completion, after 37
  whitespace-separated tokens of identical text ("...1. Technical
  explanations about"). At that token the fused path emits ":" ("about:
  mixture-of-experts routing, speculative...") where the plain path emits
  " mixture-of-experts (MoE) language models, speculative...". The
  divergence then cascades through the remaining ~90 tokens (greedy
  decoding amplifies one flipped token).
- Reading: the divergence starts LATE (char 236, not char 0), so this is
  NOT a wholesale gate/up argument swap (that would diverge at the first
  generated token). It is a small numerical difference in the fused kernel
  (most plausibly accumulation/reduction order) that flips one near-tied
  token — but the gate's bar is identical tokens, and it failed on all
  three turns at the identical position. Secondary finding: the fused path
  is also not bit-stable run-to-run — ON turn 3 diverges from ON turns 1–2
  at char 445, and Gate A's fused smoke hashed differently again
  (4CAA9AE9C2 vs 1FB6B2DA1A), while the plain path (OFF) reproduced
  bit-identically across all three of its turns. The fused kernel's
  numerics vary run to run; the plain kernel's do not.
- Verdict: KILL per the pre-registered Gate A+ rule (any divergence).
  Gate B was NOT run — the step is dead at A+ and no further GPU time is
  spent on it.

## Gate B — NOT RUN (step killed at Gate A+)

No Mode 1 / Mode 2 smokes were run and no Step 3 bench number exists or
is claimed. The bench-moe-tq micro-benchmark (Gate A, section B) did show
fused_gu_48L=8.22 vs up+gate+glu unfused 16.33 (up_48L 7.21 + gate_48L 6.52
+ glu_48L 2.60) — total_fused_48L=16.01 vs total_unfused_48L=24.11 — but a
faster kernel that changes tokens is not a shippable replacement, and the
gate does not grade speed on a killed step.

## Verdict — KILL at Gate A+, DO NOT LAND

- Metadata pre-gate: PASS under the Neon re-graded bar (VGPR 45, spill 0, scratch 68 B / +32 B).
- Gate A: PASS (1085/1085, bit-exact, PROFILE=0 clean).
- Gate A+: DIVERGENT — fused and plain paths produce different tokens from
  the same prompt at the same position on all three turns. The step is
  killed by its own pre-registered rule.
- The code is unchanged and remains on review/step3-grouped-fused-gate-up
  for the record. What is rejected is the fused kernel's numerics as
  built: not bit-identical to the plain path, and not run-to-run stable.
  Any retry is a new design decision (e.g. a diagnostic pass on the
  fused kernel's accumulation order, or a Neon consult on the divergence
  point) — not a gate fix-forward.
- Program state unchanged: main stays f52965474 (Step 1), 13.78 tok/s @131K.
  Step 4 proceeds on Step 1 only.
