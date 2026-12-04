# Ceiling Gate 2 — upstream llama.cpp HIP 6.4 substrate build + bench

Dec 4, 2026, ~05:39–06:28 CT. Pre-set verdict rule (not moved): SWITCH substrates
only if fresh decode >= 35 tok/s AND prompt >= 500 tok/s at ctx 131072, Q4_K_M,
draft-mtp n-max 2, --moe-cache-mib 2560 (the completed Vulkan control's shape).

## Build — SUCCESS

- Source: upstream ggml-org/llama.cpp master cloned to C:\AI\stock-llamacpp-src,
  HEAD a4e5552dbbb8128d5a3335b7dafba40a45a24eac. The b12977 release binaries at
  C:\AI\stock-llamacpp and the fork tree were not touched.
- Toolchain mirrors the fork's build-server.bat environment: VS2022 vcvars64,
  ROCM_PATH/HIP_PATH = C:\AI\rdna-spike\therock (the box's ROCm tree the fork builds
  against; the Program Files SDK is 6.4), therock llvm on PATH, CMake 4.4.4 + Ninja.
- Configure: -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGPU_TARGETS=gfx1201
  -DLLAMA_CURL=OFF, Release. CONFIG_EXIT=0. Build: --target llama-server,
  341/341 targets, BUILD_EXIT=0 (~6 min). llama-server.exe + ggml-hip.dll produced.

## Runtime closure (three launch iterations, each banked in the gate logs)

1. Bare build output: server exits instantly, empty logs — the Windows loader cannot
  resolve the ROCm runtime. The fork's build\bin carries the therock runtime DLLs
  alongside its binaries; the fresh upstream bin does not.
2. After copying the fork's runtime set (amdhip64_7, hipblas, libhipblaslt, hiprtc0718,
  hiprtc-builtins0718, rocblas, amd_comgr, libtensilelite-host, origami, rocm_kpack,
  rocsolver): server starts, enumerates the GPU, loads the model, /health ok in ~25 s.
  First turn then died on rocBLAS: "Cannot read ...\rocblas\library\TensileLibrary.dat".
3. After copying the fork bin's rocblas\library data folder (220 files, lazy per-type
  .dat indexes) beside the exe: server loads and serves, but prompt processing runs
  at 38–53 tok/s and the first fresh turn dies ~7 min in — the log's last lines are
  "hipModuleLoad failed: Kernels.so-000-gfx1201-xnack+.hsaco / error: file not found"
  and the process wedges (alive, no progress; cleared with taskkill /F).

A box-wide search (ROCm 6.4 SDK tree, therock share/libexec/lib) finds NO
Kernels.so-000-gfx1201-xnack+.hsaco in file form: this box's TheRock tree ships those
rocBLAS kernels only inside .kpack archives, which the file-based lazy loader in this
launch configuration does not read. That is the named blocker — a packaging gap in
the runtime closure, not a measurement of upstream's compute code.

## Bench — primary arm (--moe-cache-mib 2560, fresh-03/04, fixed parser)

Gate runs QWEN4CEIL-gate2-hip2560 (attempts 054602 / 054731 = loader NOSTARTs;
054910 = rocblas data missing; 055100 = the measured attempt: verdict RAN,
pre_vram 2391 MiB, elapsed 443 s; its git_sha field reads the fork tree's HEAD
97148eb07 per the wrapper's design — the code under test is upstream a4e5552d,
recorded here and in the server log).

- Server healthy after 27 s; model + MoE cache initialize; GPU enumerated (the
  ROCm 7 prebuilt's zero-device failure does NOT occur with this build).
- Prompt processing (fresh-03, ~42K tokens): 6,144 tok at 37.9 t/s → 8,192 at 45.8 →
  10,240 at 52.9 t/s (progress 0.24) — then the turn died on the missing Tensile
  kernel bundle. No decode phase was reached; no completed turn exists.
- The 7168 arm was NOT run: it changes cache size, not the tensile blocker, and the
  primary arm already decides the gate.

## Verdict — NO SWITCH

The rule needs decode >= 35 AND prompt >= 500. Prompt measured ~53 t/s at best
before the fatal kernel-load failure (~10x under the bar) and decode is unmeasurable
in this configuration. **The fork remains the substrate.** This verdict is about the
upstream-HIP-on-this-box packaging (rocBLAS Tensile kernels unavailable in file
form), not evidence that upstream's engine code is slow: with its GEMM kernels
missing, prompt processing ran on a fallback path. Re-running this gate requires a
gfx1201 rocBLAS Tensile data set in file form (Kernels.so-000-gfx1201-xnack+.hsaco
+ matching .dat indexes) placed beside the server — e.g. from a HIP SDK whose
rocBLAS ships loose hsaco files, or a .kpack extraction.

## Production restore

serve-qwen4-v5.bat relaunched detached (WMI) after the gate; /health ok; proof turn
completed (16 tokens, coherent, draft 7/7 accepted). Sandbox left UP on the winner
config. Note: C: free fell to ~15.3 GiB across the night (clone + build tree +
runtime copies); pagefile.sys is unchanged (31.2 GiB, dated Dec 1).

Artifacts: tune-uphip2560.log + server-uphip2560.err.log + tune-uphip2560.summary.json
in this directory; full build log on the PC at C:\Users\zackm\build-upstream.log;
bench harness at C:\Users\zackm\tune-upstream.ps1 (tune-qwen4.ps1 v2 discipline,
upstream flag shape).

