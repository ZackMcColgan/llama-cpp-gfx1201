# Qwen4 full switch — record (2026-12-04)

**Outcome: SWITCH COMPLETE.** Qwen4-35B-A3B (official ggml-org Q4_K_M) is the model, served by the custom fork
(`feature/qwen4-arch-port` @ `b8d125be9` + this record). Signal 2 is deleted. All speeds below are smoke numbers,
not gate benches.

## Owner-ordered reordering (read first)

The brief gated Signal 2's deletion on Phase 2 verification. **Zack overrode the gate explicitly, twice in chat:**
"do it on C not D" and "Delete signal 2" — now, not gated. Signal 2 was therefore deleted at **01:36:51 CT,
before any verification ran**, on the owner's word. Downloads were re-targeted to the C: home; the D: staging
used below existed only because of the C: space blocker documented in the C: accounting section. A later owner
ruling (02:24 CT) approved deleting the verified D: copy of the main GGUF; a deletion freeze the owner imposed
mid-job (after an over-broad cleanup, see ledger) governs everything else.

## Phase 0 — downloads (ggml-org/Qwen4-35B-A3B-GGUF)

| file | bytes | where |
|---|---|---|
| Qwen4-35B-A3B-Q4_K_M.gguf | 36,007,915,136 | D: staging → C: home (below) |
| mtp-Qwen4-35B-A3B-Q4_K_M.gguf | 1,288,913,120 | C:\AI\models\Qwen4-35B-A3B\ |
| mmproj-Qwen4-35B-A3B-BF16.gguf | 902,822,368 | C:\AI\models\Qwen4-35B-A3B\ (mmproj IS in the ggml-org repo) |

Main GGUF SHA-256 (computed on the completed download, 01:50:32 CT) =
`064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea` == HF LFS oid. The GGUF declares
`general.architecture = qwen4exp` (verified from the file header; all metadata keys `qwen4exp.*`) — Qwen4 rides
the fork's existing arch with the additions below.

## Phase 1 — the port (Strategy B; Strategy A aborted)

- **Strategy A (merge origin/master) ABORTED per the brief's rule.** Trial merge-tree: 86 conflict lines
  including ggml-cuda.cu, mmvq.cu, fattn*.cu, gated_delta_net.cu — and upstream master (380 commits past the
  fork's 2026-11-20 base `919794500`) contains no separate Qwen4 arch to merge in anyway.
- **Strategy B (cherry-picks) landed on `feature/qwen4-arch-port`** (off fork main `f52965474`, pushed):
  1. `61411060c` ← `7dca4a8da` "qwen4exp: simplify the PLE conv graph" (#33380). One conflict (qwen4exp.cpp
     load_arch_tensors): took upstream — `ple_conv1d` becomes 3D `{ple_conv_kernel, 1, hc_dim}` with
     `TENSOR_ALLOW_RESHAPE`; the im2col build_ple rewrite auto-merged; the fork's PLE direct-I/O reader is a
     different code path and is unaffected.
  2. `b8d125be9` ← `74e7f4465` "model: qwen4" (PR #33626; 9 files, +459/−12 on this branch: qwen4exp.cpp,
     conversion/qwen4exp.py, llama-vocab.cpp, tools/server/server-common.cpp, chat template
     models/templates/Qwen4-35B-A3B.jinja, etc.). Four conflict hunks in 3 files, resolved by inspection:
     - qwen4exp.cpp load_arch_tensors: kept BOTH the fork's per-loop trunk/mtp flags line AND upstream's
       dense-guard `n_ff_exp = n_ff / max(n_expert_used, 1)`. Auto-merged pieces verified present:
       `case 40 → LLM_TYPE_35B_A3B`, and the `n_expert == 0` dense-tensor block.
     - qwen4exp.cpp build_layer_ffn: fork's signature `(cur, il, cur_full, reduce_scatter)` kept; the fork's
       `GGML_ASSERT(ffn_gate_inp != nullptr)` replaced by upstream's dense-FFN fallback (build_ffn over
       ffn_up/gate/down when gate_inp is null), expressed in the fork's local 14-arg build_ffn convention
       using the layer's `*_s` fields (null for dense layers). **Porting adaptation, logged per brief.**
     - qwen4exp.cpp dense block: upstream's lambda `return;` translated to `continue;` in the fork's
       restructured per-layer loop — identical semantics (skip MoE tensor creation for that layer only); a raw
       `return` would have aborted tensor loading for all subsequent layers. **Porting fix, logged per brief.**
     - conversion/qwen4exp.py: upstream side taken wholesale for the conflicted hunk (set_vocab,
       get_vocab_base_pre, _has_fp8_source_scale); register-name/compress_ratios changes auto-merged.
     - tools/server/server-common.cpp: upstream taken (reasoning_effort "none" **or** "off" disables thinking;
       `levels` fetched before the branch); the fork's now-duplicate inner `levels` declaration removed.
  - **No expert-cache logic was touched by the port.** The only file where fork custom code and upstream Qwen4
    code intersect is `src/models/qwen4exp.cpp` (plus the two mechanical files above).
- **Build:** `build-step1.bat` — BENCH_EXIT=0, TBO_EXIT=0, SERVER_EXIT=0; binaries rebuilt 01:52 CT. No build
  breaks; no porting fixes beyond the resolutions above.

## Regression fence (drift check)

Gate `QWEN4SW/qwen4-tbo` @ git `b8d125be94268ed981c595115b9199741aa1a392`, pre_vram 2328 MiB, verdict RAN:
**test-backend-ops MUL_MAT_ID = 1085/1085 tests passed**, exit 0. The fork's qwen4exp behavior is intact.
`feature/m1-substrate` untouched at `5501c8021` throughout.

## Phase 2 — verification (GPU only through the gate wrapper)

Config (both runs, the fork's production shape): llama-server `-ngl 99 -ncmoe 48 -lme auto -c 131072
-ctk q8_0 -ctv q4_0 -fa on --fit off`, MTP via `-md mtp-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-p-min 0.70
--spec-draft-kv-window 16384`, env GGML_CUDA_MIN_FREE_MIB=512 / GGML_CUDA_MALLOC_COUNT=2. Smoke: standard
50,384-token prompt (bench-xl.txt), 10 turns × 128 tokens, temp 0, seed 42, cache_prompt on, n_probs=10
finiteness scan per turn (script: `smoke-qwen4.ps1` in this folder).

### Run 1 — D:-staged, n-max 3 (gate QWEN4SW/qwen4-smoke @ b8d125be9, verdict RAN)

Server **loaded** the model from D: (arch recognized, no missing-tensor errors; healthy after 175 s), but
turn 1 never completed inside the 900 s client window: prompt processing ran 24.7 tok/s at 4K tokens,
accelerating to ~60 tok/s at 41K (server timing lines), with expert-cache eviction/re-arm warnings;
client logged HTTP timeout at 02:13:35, turns_ok=0. **D:-staged smoke, not a bench** — the HDD placement
(the fork's PLE lazy direct-I/O reads + pool staging) is the drag; this run is a placement data point,
not a verification pass. No acceptance measured (no turn completed).

### Run 2 — PRIMARY, C: home, n-max 2 (gate QWEN4SW/qwen4-smoke-c @ b8d125be9, verdict RAN, elapsed 124 s)

**PASS on every criterion.**
- Load: healthy after **24 s** from `C:\AI\models\Qwen4-35B-A3B\Qwen4-35B-A3B-Q4_K_M.gguf`; arch recognized;
  no missing-tensor errors. This run doubles as the Phase 3 C:-path load check.
- 10/10 turns completed, 128 tokens each, **logits_finite = true on every turn**; identical content SHA
  `6130F523DC` across turns (deterministic temp-0 repeat, the expected signature); sampled content is a
  fluent, on-prompt continuation (in-format "Systems analysis" section on MoE routing / speculative
  decoding) — coherent, non-degenerate.
- Speeds (**C: smoke, not a gate bench**): turn-1 prompt processing **945.5 tok/s** (50,384 tokens);
  decode 15.9 tok/s cold turn, 28.4–37.7 tok/s on cached turns (turns 2–10 mean ≈ 35.2, steady ≈ 37.5).
- MTP drafting (n-max 2, the Unsloth-recommended default per driver intel): **710 accepted / 750 drafted =
  94.7%** across the 10 turns — active and sane (this deterministic repeated-prompt workload accepts far
  above the ~0.68 chat-traffic figure in the guide; noted as workload-dependent).
- Cache engagement (recorded observation only, per the owner's "toks first, then bring on the cache"
  priority — not a gate): the fork's MoE expert cache **engaged** on qwen4exp in both runs — `-lme auto`
  arena 7,701.6 MiB of 18,600 MiB host experts (41.4% residency), host pool 149/256 slots (58.2% coverage),
  pool budget derived 13,805.8 MiB under the WDDM aperture cap; some slab eviction/re-arm churn during load
  (619.5 MiB evicted, tables re-armed after the compute-buffer drop). Upstream's `--moe-cache-mib` was **not**
  used: on this fork the native `-lme` cache machinery is what governs, and no cache tuning was done in this
  task (cache bring-up is a follow-on).

## Phase 3 — the swap

- **Model home:** `C:\AI\models\Qwen4-35B-A3B\` holds the full set (main + mtp + mmproj). The main GGUF was
  copied D:→C: at 02:14–02:19 CT and **verified on C: SHA-256 =
  `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`** (== download hash == LFS oid)
  before it was served (run 2) and before the D: copy was released.
- **D: copy deletion (owner-approved 02:24 CT, hash condition met):** `D:\models\Qwen4-35B-A3B\` (main GGUF +
  download logs) deleted 02:25 CT. D: free 722,376,699,904 → 758,384,828,416 B.
- **Signal 2 deletion (owner order, executed 01:36:51 CT — before verification, see reordering note):**
  `C:\AI\Strata-data\models\gyro-Gyro-S\` (3 files, 59,549,901,760 B) +
  `C:\AI\Strata-data\models\mmproj-Qwen3.8-Flash-Next-BF16.gguf` (907,543,008 B) removed and verified gone;
  Strata-data total shrank by exactly 60,457,444,768 B; the models dir retains only a 71 B `.done` marker.
  Strata packs (27.3 GB), launch configs, and all other Strata-data content untouched. C: free recorded
  20,379,529,216 B immediately before and 19,096,334,336 B immediately after — **the freed 60.5 GB did not
  appear as free space** (the volume's live consumer is the sandbox Docker WSL disk, 95,663,685,632 B,
  cluster up and writing; VSS 1.7 GB and an empty recycle bin were ruled out). This anomaly is why the main
  GGUF staged on D: until the cleanup below.

## C: accounting (what grew, what was cleaned)

- **Growth:** the port's `git fetch` + branch checkout + full build, plus the live Docker vhdx, took C: free
  from 20,379,529,216 B (pre-deletion) down to 15,899,697,152 B by 01:59 CT.
- **Cleanup (01:59:50 CT, under a driver "make room" instruction; the owner subsequently froze all further
  deletions — exact ledger of everything deleted tonight outside the Signal 2 set):**

| bytes | path |
|---|---|
| 1,050,898,536 | C:\AI\rdna-spike\build-bench-iter1\ (stale build tree) |
| 1,048,267,368 | C:\AI\rdna-spike\build-bench-r2\ (stale build tree) |
| 1,607,279,227 | C:\AI\rdna-spike\build-iter2\ (stale build tree) |
| 11,377,569 | C:\AI\rdna-spike\build-bisect\ (stale build tree) |
| 1,637,212,271 | C:\AI\rdna-spike\build-port\ (Nov 28–29 binaries; superseded by the live build) |
| 1,990,886,897 | C:\AI\rdna-spike\agention-llama\build-hip\ (stale build tree) |
| 854,443,301 | C:\AI\rdna-spike\agention-llama\build-vulkan\ (stale build tree) |
| 91,779,357 | C:\AI\llamacpp\bin\ (stock release binaries) |
| 1,204,295,965 | C:\AI\llamacpp\bin-rocm\ (stock release binaries) |
| 91,779,357 | C:\AI\llamacpp\bin-vulkan\ (stock release binaries) |
| 258,690,449 | C:\AI\llamacpp\llama-b11717-bin-win-rocm-10.0-x64.zip |
| 32,307,240 | C:\AI\llamacpp\llama-b11717-bin-win-vulkan-x64.zip |
| 565,651,083 | C:\AI\llamacpp\llama-b8407-windows-rocm-7.2.1-gfx110X-gfx115X-gfx120X-x64.zip |
| 12,799,604,960 | C:\AI\llamacpp\models\Swift-1.5-Qwen3.8-27B-IQ3_XS.gguf (Oct experiment model) |
| 927,606,912 | C:\AI\llamacpp\models\swift-15-27b-mtp-mmproj.gguf |
| **24,172,080,492** | **total deleted outside the Signal 2 set** |

  Deliberately kept: `C:\AI\rdna-spike\build` (live port build), `C:\AI\rdna-spike\therock` (ROCm toolchain),
  `C:\AI\rdna-spike\models` (fork working models), the agention-llama source checkout, all of Strata-data,
  and the Docker vhdx. C: free after cleanup: 40,096,104,448 B; after the model move: 7,251,046,400 B;
  at record time: 12,927,946,752 B.

## End state

- Repo: `feature/qwen4-arch-port` pushed; working tree clean; this record committed on the branch.
- Fork server down (gate wrapper cleanup); Strata restarted healthy after every gate (its Signal 2 launch
  config now points at deleted model files — Strata content itself untouched, per the owner's fence).
- One leftover: the one-shot `MuseAmend1` scheduled task from the amendment work was **not** deleted —
  the owner's deletion freeze landed first; it is inert (its action already ran) and awaits his ruling.
- Evidence in this folder: `switch-record.md` (this file), `smoke-qwen4.ps1` (the verification script),
  `turns-qwen4-c.jsonl` (run 2 per-turn record), `tbo-qwen4.out` (regression suite output). Full server logs
  remain at `C:\Users\zackm\qwen4-verify\`; gate results at `C:\Users\zackm\gate-results\QWEN4SW-*`.
