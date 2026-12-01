# Route-#2 Step 3 gate record — grouped fused gate+up+GLU (G2)

Date: 2026-12-01. Branch review/step3-grouped-fused-gate-up @
38645bf14d29ad829888e99545bfde36041e57fe (from main
f529654743f1b3c0c17c6e017b593e6c279e201b). Build: build-step1.bat
BENCH/TBO/SERVER all exit 0; binaries rebuilt 2026-12-01 10:57
(ggml-hip.dll, llama-server.exe, test-backend-ops.exe timestamps
verified against the branch switch).

## Metadata pre-gate — KILL TRIPPED (scratch), Step 3 stopped here

Method: carved the embedded device ELFs from the freshly built
ggml-hip.dll; exactly one contains mul_mat_vec_q_moe_grouped +
amdhsa.kernels (6,189,056 B); llvm-objdump --full-contents -j .note;
AMDHSA MessagePack metadata parsed with the Lever-2 pipeline
(meta-dump). Values are .vgpr_count and
.private_segment_fixed_size (per-workitem scratch bytes) for the
mul_mat_vec_q_moe_grouped instantiations, rows_per_block = 2:

| type | has_gate | VGPR | scratch (B) |
|---|---|---|---|
| 41 (TQK6) | true | 45 | 68 |
| 41 (TQK6) | false | 41 | 36 |
| 42 | true | 46 | 68 |
| 42 | false | 42 | 36 |
| 2 | true | 27 | 68 |
| 2 | false | 24 | 36 |

Pre-gate bars: VGPR <= 64 AND scratch == 0 for the has_gate
instantiation. VGPR passes everywhere (45 for the Signal TQK6 shape,
worst grouped 46). Scratch FAILS: 68 bytes on every has_gate=true
instantiation, against the required 0. Per the gate protocol
(VGPR > 64 or scratch > 0 = kill), Step 3 stops at the pre-gate:
Gate A, Gate A+ and Gate B were NOT run, and no bench number for
this step exists or is claimed.

Context for the driver's ruling: the has_gate=false grouped kernel
(the shape already on main) also carries nonzero scratch (36 B) —
the grouped kernel family uses a small private segment, and the
gate variant adds +32 B on top of it. The register side of the
doubled-accumulator risk did not materialize (VGPR 45 vs 41).
Whether the scratch bar should be re-ruled (e.g. graded as a delta
over the false variant, or waived given the VGPR headroom) is a
driver/owner decision; this record applies the bar as written.

## Ruling

Step 3 NOT landed; banked at the pre-gate on the branch. The code
(commit 38645bf14, driver verdict CLEAR WITH CONDITIONS) is
unchanged and remains available on review/step3-grouped-fused-gate-up
if the bar is re-ruled and the gate is re-run (Gate A, Gate A+,
Gate B in that order).
