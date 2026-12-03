# M1 Task 08 — S1: host storage & pinned ring substrate

Branch `feature/m1-substrate` from `feature/m0-falsifiers` @ `906a71073`.
Commits: `4cf0e201d` (loader fence), `0fc9c8a6a` (ring substrate),
`cdd58bc42` (WARN log-level fix, see below). Final gates ran on HEAD
`cdd58bc42fd6923ec893c2f52c1e2b7d400e8f35`; every gate result JSON's
`git_sha` was verified against the commit under test.

## 1. Loader fence (`src/llama-model-loader.cpp`)

New static helper `llama_moe_host_pool_fenced(const char * func)`: fenced iff
`GGML_MOE_COLD_RING` is set with `atoi != 0`, OR `MOE_HOST_POOL_MIB` is present
with `atoi == 0`. When fenced, the first evaluation logs once and every guarded
call site below becomes a no-op, so total pinned host pool bytes stay 0.

All four call sites of `ggml_backend_dev_moe_cache_set_host_pool(...)` /
`..._set_host_pool_budget(...)` are fenced (line numbers: base tree
`906a71073` → this branch):

| site | base | current | where |
|------|------|---------|-------|
| A | 41 | 76 | `llama_host_experts_mode_apply` (explicit `--host-experts pool`) |
| B | 312 (budget) + 313 (enable) | 352 + 353 | `plan_host_expert_placement`, the Phase B override site |
| C | 386 | 429 | `plan_host_expert_placement`, `-lme N` pinned pick |
| D | 449 | 497 | `plan_host_expert_placement`, presence-keyed `MOE_HOST_POOL_MIB` re-enable |

A tree-wide search over `src/`, `common/`, `tools/` confirms these are the
only callers of the two `ggml_backend_dev_moe_cache_set_host_pool*` entry
points. The fence is a guard on the existing calls; no loader refactor.

## 2. Ring substrate (`ggml/src/ggml-cuda/moe-cold-ring.cuh` / `.cu`)

Substrate init/teardown only (worker and kernels are Tasks 11/12). When
`GGML_MOE_COLD_RING=1`, `moe_cold_ring_init()` — called from `moe_cache_init`
in `moe-expert-cache.cu`, before every early-out — allocates:

- 4 slots × 64 MiB = 256 MiB pinned host buffer via `cudaMallocHost` (the
  in-tree spelling the HIP stack maps to `hipHostMalloc`), default flags:
  the F1-decided DMA staging source for `hipMemcpyAsync` into VRAM
  (zero-copy was falsified at 9.35–12.81 GB/s). Not mapped/coherent.
- one 4096 B pinned header/control page (`moe_cold_ring_header`: magic
  `0x3152434d` 'MCR1', version 1, slot count/bytes, total bytes), zeroed
  and filled at init.

Allocation failure is a hard error: an explicit `GGML_LOG_ERROR` message
stating there is no fallback, then `GGML_ABORT`. Never a silent fallback to
the host pool. Init is idempotent, mutex-guarded, and a complete no-op when
the variable is unset or 0. Teardown is registered with `atexit`.

CMake: this fork's build is GGML_HIP — `ggml/src/ggml-hip/CMakeLists.txt`
globs `../ggml-cuda/*.cu` into `GGML_SOURCES_ROCM`. A configure-time guard
asserting `moe-cold-ring.cu` is in the source list was added to BOTH
`ggml/src/ggml-cuda/CMakeLists.txt` (checks `GGML_SOURCES_CUDA`) and
`ggml/src/ggml-hip/CMakeLists.txt` (checks `GGML_SOURCES_ROCM`); the build
log shows `ggml-hip.dir/__/ggml-cuda/moe-cold-ring.cu.obj` compiling.

## 3. Log-level finding (why `cdd58bc42` exists)

The first cold-ring smoke (on `0fc9c8a6a`, gate
`M1T8-smoke-ring-20261202-160953`, RAN, 1397 s) showed NEITHER expected
startup line, although both format strings were verified present in the
built DLLs and the ring line DID print under test-backend-ops with the same
gate env (gate `M1T8-tbo-20261202-163716`: `ENVCHECK
GGML_MOE_COLD_RING=[1] MOE_HOST_POOL_MIB=[0]`, ring line present, 1085/1085).

Root cause, in-tree: `common/log.cpp:551` maps forwarded llama/ggml
`GGML_LOG_LEVEL_INFO` to `LOG_LEVEL_TRACE` (4), while `common/log.h:25-32`
sets `LOG_DEFAULT_LLAMA = LOG_LEVEL_INFO` (3). llama-server at its default
verbosity 3 therefore drops every llama/ggml INFO line; WARN forwards as
WARN (`common/log.cpp:552`) and prints. The fork's own convention matches:
the pool prints its resolved layout "once, at WARN, when the first table is
built" (loader comment). Evidence from that first server log: WARN lines
from the same translation units (placement report, preflight, hipMalloc
counters) all present; the loader's own INFO line ("the host-expert tier is
PINNED BY NECESSITY…") absent alongside the two new lines.

Fix (`cdd58bc42`, two one-line changes): the fence's once-line and the
ring's allocation line are emitted at WARN. Nothing else changed. With
neither variable set, neither line is emitted at any level (gate (b)).

## 4. Acceptance gates (GPU gate wrapper; Strata restarted healthy after every run)

### (a) Cold-ring smoke — PASS
Gate `M1T8-smoke-ring2-20261202-164839` (HEAD `cdd58bc42`), verdict RAN,
elapsed 1262 s. llama-server, arenafix inners (Signal-2 GGUF + MTP draft,
`--spec-draft-n-max 3 --spec-draft-p-min 0.70 -ngl 99 -ncmoe 48 -lme auto
-c 131072 -ctk q8_0 -ctv q4_0 -fa on --fit off`), env
`MOE_HOST_POOL_MIB=0 GGML_MOE_COLD_RING=1`. Server log
(`smoke-ring-server.err`):

```
W plan_host_expert_placement: host_pool=DISABLED (0.0 MiB): MOE_HOST_POOL_MIB=0 / GGML_MOE_COLD_RING fence active -- the pinned host expert pool stays at zero bytes and every loader pool-enable/budget call is a no-op
W report_host_expert_placement: host experts: pinned 0.0 MiB of 24600.0 MiB (cap 15492.6 MiB), pageable 24600.0 MiB, 144/144 pool sources registered; auto -> a pinned per-EXPERT pool of 15492.6 MiB of 24600.0 MiB: the arena's complement, plus mirrored residents while capacity lasts
W moe_cold_ring_init: cold_ring=256.0 MiB (4 x 64.0 MiB) pinned host staging ring allocated (hipHostMalloc, DMA staging source for hipMemcpyAsync into VRAM) + 4096 B header/control page; total pinned 256.0 MiB
```

Pinned host pool bytes = 0; total pinned (ring + header) = 256.0 MiB
< 512 MiB. Server healthy at 131K and generating: turn 3 completed
(pred_n=97, tg=3.63, hash F0F251D796). Turns 1–2 hit arenafix's 600 s
client timeout during the cold prompt process — see §5; the server
processed continuously and turn 3 completed from the accumulated prompt
cache.

### (b) Stock smoke, neither variable set — PASS
Gate `M1T8-smoke-stock-20261202-171727` (HEAD `cdd58bc42`), verdict RAN,
elapsed 1269 s. No `host_pool=DISABLED` line, no `cold_ring=` line;
placement report identical in form to (a) (`smoke-stock-server.err`).
Turn 3 completed with pred_n=97 and hash **F0F251D796 — byte-identical to
the cold-ring run's turn 3**: the substrate changes no computation.

### (c) test-backend-ops MUL_MAT_ID, cold-ring env — PASS
Gate `M1T8-tbo-20261202-171541` (HEAD `cdd58bc42`), verdict RAN, 84 s.
**1085/1085 tests passed**, Backend ROCm0 OK, `TBO_EXIT=0`; the
`cold_ring=256.0 MiB (4 x 64.0 MiB)` line fired during backend init
(`tbo-mulmatid-coldring.log`).

### (d) S9a paired-restart harness, cold-ring env — PASS, verdict IDENTICAL
`scripts/smoke-s9a.ps1` unmodified, `-OutDir results/2026-12-02-m1/s9a-coldring`.

- Attempt 1 (gate `M1T8-s9a-20261202-174616`, HEAD `cdd58bc42`): wrapper
  TIMEOUT at the 1800 s cap. off1 completed 3/3 turns; off2 was at 92% of
  its cold prompt (46,288 tokens, 1048 s, ~44 t/s) when killed. Both
  servers' logs carry the fence and ring lines (`srv-s9a-off1.err`,
  `srv-s9a-off2.err`).
- Attempt 2 (gate `M1T8-s9a-20261202-181737`, HEAD `cdd58bc42`): RAN,
  elapsed 1418 s. `s9a-analysis.json`: **verdict IDENTICAL**; regimes
  off1 `slow` / off2 `slow`; prompt_tps_turn1 79.24 / 79.12; turns 1–3
  "identical bytes".
- Raw inventory (`s9a-raw.jsonl`, 9 records — the harness appends via
  `Add-Content`, so attempt 1's off1 records precede attempt 2's six):
  every record has sha256 `fc9e9cbbb513…`, first_token_id 271,
  logits_finite true, graph_aborts 0, finish eos/stop. All three
  cold-restart arms produced byte-identical turns, so the verdict is
  pairing-insensitive. Not CONTROL-UNSTABLE, not CROSS-REGIME.

## 5. Environmental note (not caused by this change)

Every server run on 2026-12-02 — cold-ring AND stock, including the stock
run with no env vars — hit the pre-existing `moe_cache_preflight` disable:
free VRAM ≈ 8898–8908 MiB → auto arena ≈ 4290–4300 MiB < floor 4428.0 MiB
(host experts 24600.0 MiB), short by ~128–138 MiB. The MoE expert cache was
therefore off and experts ran on the CPU path: cold prompt processing at
~40–80 t/s instead of ~600 t/s. That is what pushed arenafix turns 1–2 past
the client's 600 s timeout and S9a attempt 1 past the gate cap. The
preflight inputs (free VRAM, reserve/aux constants, host expert bytes) are
untouched by this task, and the disable occurred identically with neither
variable set (gate (b) log, same line).

## 6. Files changed

- `src/llama-model-loader.cpp` — the fence (guard + once-line).
- `ggml/src/ggml-cuda/moe-cold-ring.cuh`, `ggml/src/ggml-cuda/moe-cold-ring.cu` — new substrate.
- `ggml/src/ggml-cuda/moe-expert-cache.cu` — include + `moe_cold_ring_init(device)` call in `moe_cache_init`.
- `ggml/src/ggml-cuda/CMakeLists.txt`, `ggml/src/ggml-hip/CMakeLists.txt` — source-list guards.

Untouched, per spec: default behavior with neither variable set (gate (b)),
VRAM slab/arena allocators, compute kernels, the S0 profiler fields, the
S9a harness.

## 7. Banked evidence (this directory)

- `smoke-ring-server.err`, `smoke-stock-server.err` — full server logs for (a) and (b).
- `tbo-mulmatid-coldring.log` — (c) raw output.
- `s9a-coldring/` — harness outputs for (d): `s9a-raw.jsonl`, `s9a-analysis.json`, both server logs.
- `gate-results/` — gate wrapper result JSONs for all runs cited above (plus the final smokes' `.log.out` files).
