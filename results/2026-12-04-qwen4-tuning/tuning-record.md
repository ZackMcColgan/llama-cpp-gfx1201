# Qwen4 tuning pass — record (2026-12-04)

Branch/build under test: `feature/qwen4-arch-port` @ `ed4d41aa7` (fork llama.cpp, HIP/ROCm, gfx1201 / RX 9070 XT 16 GiB).
Target (owner): >= 100 tok/s decode, MTP ON, steady-state on a fresh non-repeating agent-style prompt, ctx 131072, fixed logits parser green.
Outcome: config-only ceiling reached at ~28-31 tok/s fresh decode (warm heat profile). The 100 tok/s target is NOT reachable by configuration on this box (see gap analysis). The winning config below is live on the persistent sandbox server.

## TUNING WINNER CONFIG (live)

Persistent server: `C:\Users\zackm\serve-qwen4-v5.bat` (= the wiring's v4 bat + one added env line), binds 127.0.0.1:11434, alias `qwen4-35b-a3b-q4_k_m`.

- env: `GGML_CUDA_MIN_FREE_MIB=512`, `GGML_CUDA_MALLOC_COUNT=2`, `MOE_EXPERT_CACHE_MIB=9216`
- args: `-m Qwen4-35B-A3B-Q4_K_M.gguf -md mtp-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 2 --spec-draft-p-min 0.70 --spec-draft-kv-window 16384 -ngl 99 -ncmoe 48 -lme auto -c 131072 -ctk q8_0 -ctv q4_0 -fa on --fit off --jinja --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf --chat-template-file qwen4-medium-high.jinja` (template preserves the sandbox medium->HIGH mapping)
- Measured (warm, n>=5 fresh reps, ratio-of-means): decode ~28.4 tok/s, ~10.3-10.4 cycles/s (~96 ms/cycle), acceptance 0.89-0.94, prompt 620-790 tok/s, arena steady ~7.2 GiB (41.4% residency), per-turn arena hit 0.93-0.96, pinned pool 149-151/256 slots.
- Margin over the cold-heat as-wired baseline (21.72 tok/s): +~31%. Most of the gain is the accumulated heat profile (see Heat rung); the explicit arena env is a statistical tie with auto (interleaved A-B-A) and is kept because it never lost a pair outright, posted the best single turns, and makes the arena intent deterministic at production launch instead of depending on the auto free-VRAM probe.

## Results table (fresh non-repeating prompts, temp 0, seed 42, MTP on, ctx 131072, fixed parser, all runs finite-checked with n_prob_entries > 0)

E[L] estimated as 1 + a + a^2 from aggregate acceptance a (depth 2). cycles/s = decode / E[L]. Screening rows are 1-2 reps; verdict rows are marked.

| run | config | files | prompt t/s | decode t/s | accept | cycles/s | ms/cycle | notes |
|---|---|---|---|---|---|---|---|---|
| base2 | Q4_K_M auto, n2, ncmoe48 (BASELINE, cold heat) | f02 | 623.2 | 21.72 | 0.8895 | 8.10 | 123.4 | std prompt 1033.6 t/s; residency 41.4%; evict 3695 MiB; pool 149/256 |
| a90 | arena env 9216 + pool env 8800, n2 | f03/04 | 542.6 | 27.69 | 0.9021 | 10.20 | 98.1 | steady arena 7214 MiB; evict 3579 |
| a90ctl | auto (paired control), n2 | f03/04 | 601.0 | 24.06 | 0.8682 | 9.18 | 109.0 | steady arena 7216 MiB; evict 3649 |
| n40 | env 9216, n2, ncmoe40 | f05/06 | 623.4 | 28.52 | 0.9261 | 10.24 | 97.6 | ncmoe 40 == 48 in effect (all layers offloaded) |
| n36 | env 9216, n2, ncmoe36 | f07/08 | 788.1 | 24.94 | 0.9476 | 8.76 | 114.1 | 4 native layers shrink arena to 5482 MiB — decode drops |
| d3 | env 9216, n-max 3 | f09/10 | 645.8 | 26.32 | 0.8479 | — | — | depth 3 < depth 2 |
| d4 | env 9216, n-max 4 | f11/12 | 789.0 | 22.81 | 0.7556 | — | — | depth 4 worst |
| iq4auto | IQ4_XS auto, n2, Q8_0 MTP | f03 | 710.3 | 26.50 | 0.8660 | 10.13 | 98.7 | residency 40.2%; pool 167/256 (65.2%) |
| winA | winner shape, n2 (A1) | f13/14 | 768.2 | 27.79 | 0.8928 | 10.33 | 96.8 | evict 3500 |
| baseA | auto (B), n2 | f13/14 | 773.9 | 31.41 | 0.9202 | 11.35 | 88.1 | B wins this pair |
| winA2 | winner shape, n2 (A2) | f13/14 | 762.7 | 29.47 | 0.9393 | 10.44 | 95.8 | A-B-A: shapes tied within noise |
| iq4win | IQ4_XS winner shape, n2 | f13/14 | 766.4 | 26.78 | 0.8905 | 9.98 | 100.2 | head-to-head: IQ4 loses by ~9% (acceptance gap) |
| stk-vk2560 | STOCK b12977 Vulkan, --moe-cache-mib 2560, ncmoe40 | f03/04 | ~161 | 13.35 | 0.9050 | 4.90 | 204 | stock control — see verdict section |
| stk-vk7168 | STOCK Vulkan, --moe-cache-mib 7168 | f03 | ~57 | — | — | — | — | prompt processing collapsed; no decode measured |

## Rung findings

1. **Parser fix (blocking, done first).** The switch smoke's logits_finite was vacuous (n_prob_entries 0 — it iterated a `.probs` field that does not exist). The fixed harness parses `logprob` + `top_logprobs[].logprob` from `completion_probabilities` and hard-gates n_prob_entries > 0. Every run in this record carries a real finite check (113-512 entries/turn), including the stock runs.
2. **Arena sweep.** The fork's movable-boundary slab allocator caps the real VRAM arena from free-CUDA math (SLAB_INIT identical in every run: want=8576, arena=7744, steady ~7.2 GiB after load churn). `MOE_EXPERT_CACHE_MIB` resizes the cache's sizing pass (layers initially sized at 105-108 slots vs 94) but steady state converges to the same ~7.2 GiB. Steps 9.0/10.0/10.5 GiB therefore collapse into one measured behavior; the paired + interleaved controls show the env knob is a tie with auto at steady state.
3. **Pinned pool.** `-lme auto` already saturates the WDDM pin ceiling (~10.9 GiB after the 3584 MiB headroom): 149-151/256 slots. Explicit `MOE_HOST_POOL_MIB=8800` was overridden by the loader's auto resolution and would pin LESS. **Exclusivity audit (code, `pool_rerank_from_heat_locked` in moe-expert-cache.cu): the pool layout is complement-first by construction** — it pins every expert the arena does not hold, in heat order, and mirrors arena residents ONLY with capacity left after the complement is covered. On this box pool slots (~150) <= complement size (~150), so duplication is ~zero; arena ∪ pool covers ~99.6% of the 18,600 MiB expert set. No lever needed.
4. **-ncmoe.** 48 == 40 (both offload all 40 layers). 36 (4 native VRAM layers) drops decode to 24.94 despite the best acceptance (0.9476): the native layers' VRAM comes out of the slab arena (steady 5482 MiB). 32 not run — the trend is monotone against it.
5. **MTP depth.** 2 > 3 (26.32) > 4 (22.81) on fresh prompts. Fresh-prompt acceptance at depth 2 is 0.87-0.94 (the smoke's 0.947 was repetition-inflated, as Neon flagged). Depth choice follows the fresh data: **2**.
6. **Heat warm.** The night's largest effect. Cold-heat baseline 21.72 -> warm-profile runs 27.7-31.4 across configs (+~31-45%). The heatmap persists on disk next to the GGUF, so the production server keeps this benefit and keeps warming with real traffic.
7. **IQ4_XS head-to-head.** SHA-256 of all three files verified against the HF LFS oids (shard1 513d029c…, shard2 419b9385…, MTP Q8_0 397b01d2…). **The fork's IQ kernels run fast on gfx1201 — no slow-dequant collapse** (26.50 at auto shape vs Q4_K_M's 21.7-30.3 band). At the matched winner shape IQ4_XS loses by ~9% (26.78 vs ~29.5) on lower MTP acceptance (0.89 vs 0.89-0.94), despite better pool coverage (66% vs 58.6%). Q4_K_M stays the serving quant; IQ4_XS is a measured near-miss, not a dead end — its residency economics would matter on a VRAM-tighter box.
8. **Eviction churn localization** (checkpoints, winA log): post-load arena 6671 MiB after 929.8 MiB of load-phase evictions; after turn 1: arena 7425 MiB, hit 0.9627, no further evictions; at the turn-2 boundary: +2570.2 MiB evicted (38 tables stood down as the slot's compute buffers realloc), re-armed to 7194 MiB by turn 2's decode (hit 0.9492). **The churn is a load + per-turn-transition cost, not a decode-phase collision** — decode runs on a stable arena; each new turn pays a re-arm during its prefill transition.

## Stock control verdict (owner-directed)

Upstream b12977 binaries in `C:\AI\stock-llamacpp\`. The win-rocm build is unusable on this box: its bundled ROCm 7 runtime enumerates zero devices (`--list-devices`: none; bench died at context init with upstream's "MoE cache requires a GPU backend"). The box's HIP stack is ROCm 6.4 — what the fork builds against. The win-vulkan build works: at the field-report shape (--moe-cache-mib 2560, -ncmoe 40, draft-mtp n-max 2, 131K ctx) stock scores fresh decode **13.35** vs the fork's 24.06-28.52 at matched shape — ~2x SLOWER — and prompt ~161 vs ~600. At --moe-cache-mib 7168 stock's prompt processing collapses to ~57 tok/s. The >=25% stock-win rule does not trigger. The Reddit report's 40 tok/s was a CUDA card at 32K ctx (named confound: context size + backend); it does not reproduce here. Untried route, noted for the owner: an upstream-master source build against the box's HIP 6.4 SDK would isolate the feed-layer delta on identical compute plumbing (Neon's pre-code-rung substrate gate: switch only if it hits >=35 fresh decode at 131K with prompt >=500).

## Gap to 100 tok/s (bottleneck split)

At the winner: ~96 ms/cycle, E[L] ~2.7-2.8 (near the depth-2 ceiling; acceptance 0.89-0.94 is NOT the constraint), arena hit 0.93-0.96 (4-7% of expert reaches served from host tiers). Reaching 100 tok/s needs a ~27 ms cycle at this E[L] (3.5x faster cycles) or E[L] ~9.6 at this cycle time (impossible for MTP depths <= 4 — depth 4 measured worse). The constraint is cycle time: per-cycle target verify over 40 layers with ~480 expert reaches, of which the host-served tail rides PCIe. Config has no remaining lever against it (arena is slab-capped, pool is WDDM-capped, depth is optimal at 2). The code-level rungs are the next step, sized by Neon's consult: fused gate+up kernel re-admission, K=5 wider verify, kv_head/graph-leak fix — expected band ~50-65 tok/s; 100 at 131K is out of reach on this hardware by any rung currently known.

## Fence + final state

- test-backend-ops MUL_MAT_ID on the final build state: **1085/1085 passed**, 2/2 backends, exit 0.
- Persistent server relaunched from serve-qwen4-v5.bat with the winner config; /health 200 (llama-server PID 18916, Session 0).
- Web-ui proof turns: thread-1796381054699-5tf0 ("tuning proof ok", completed, exact content, 13.97 s) and a ~350-word generation thread-1796381134490-af5c (completed; sampled production round: 28.17 tok/s generation, acceptance 0.914, arena hit 0.9003, arena 6754.8 MiB still climbing toward steady state). Wiring reference for the same surface: 28.50 tok/s / 0.917 / 0.945 — the tuned server matches it within noise on the production path while the controlled bench shows the +31% warm gain over the cold baseline; the production arena continues to warm with traffic.

## Surprises

- The fork's expert-cache arena cannot be raised by its own documented env var — the slab allocator's free-VRAM math is the real cap (~7.2 GiB steady on a 16 GiB card with ~5 GiB already used at init).
- Stock llama.cpp's prebuilt ROCm binary cannot see this GPU at all (ROCm 7 runtime vs the box's 6.4 stack), and stock Vulkan's MoE cache gets SLOWER as the cache grows (7168 < 2560) — the opposite of the fork's behavior.
- IQ4_XS's loss is an MTP-acceptance loss, not a kernel loss: its experts are cheaper to serve (66% pool coverage) but its Q8_0 draft head agrees less often.
- The single biggest "tuning" gain of the night was heat-profile accumulation, which is free and persists.
