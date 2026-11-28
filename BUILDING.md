# Building this fork

Custom llama.cpp for one machine: **RX 9070 XT (gfx1201)**, Windows, HIP/ROCm.

## What is in here

- `master` — upstream llama.cpp at the fork point (`919794500`, Nov 20 2026).
- `rdna-boosts` — the [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) patch set (19 blocks) applied on top: adaptive MTP draft depth, host-resident MoE expert cache, qwen4exp support, k-quant boosts, WMMA flash attention, TQ1_0/TQ2_0 ternary on GPU. Tip: `20ed444e9` (tag `rdna-boosts-base`).
- `prism-port` — the working branch. Adds the Prism/trellis GGUF support lifted from the Agention llama.cpp fork (MIT): types `PTQ1_0` (143), `TQ2_T` (144), `TQK6` (145), `TQK7` (146), the 15-bit trellis state decoder, Hadamard/FWHT wiring for `qwen4exp`, CUDA/HIP dequant + matmul kernels, and one original fix: bounding the Windows WDDM pinned host pool to the adapter shared-aperture limit (~50% of RAM) so an oversized `-lme auto` declines the pool instead of crashing the HIP runtime. Tip verified end-to-end: `0d21d2640` (tag `signal-port-accepted`).

With `prism-port`, the Signal 2 GGUF (qwen4exp, trellis-quantized experts) loads and generates coherently — upstream llama.cpp cannot open it.

## Toolchain (Windows)

- Visual Studio Build Tools 2022 (`vcvars64.bat`)
- TheRock ROCm Windows gfx120X distribution (10.3.0a20261128), unpacked at `C:\AI\rdna-spike\therock`. The code probes for `amdhip64_7.dll`, which the ROCm 6.4 HIP SDK does not ship — the TheRock runtime is required, not optional.
- CMake + Ninja

## Configure and build

```
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "ROCM_PATH=C:\AI\rdna-spike\therock"
set "HIP_PATH=C:\AI\rdna-spike\therock"
set "HIP_DEVICE_LIB_PATH=C:\AI\rdna-spike\therock\lib\llvm\amdgcn\bitcode"
set "PATH=C:\AI\rdna-spike\therock\lib\llvm\bin;C:\AI\rdna-spike\therock\bin;C:\Program Files\CMake\bin;%PATH%"

cmake -S <repo> -B <build-dir> ^
  -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=C:/AI/rdna-spike/therock/lib/llvm/bin/clang.exe ^
  -DCMAKE_CXX_COMPILER=C:/AI/rdna-spike/therock/lib/llvm/bin/clang++.exe ^
  -DCMAKE_CXX_FLAGS="--rocm-path=C:/AI/rdna-spike/therock --rocm-device-lib-path=C:/AI/rdna-spike/therock/lib/llvm/amdgcn/bitcode -Wno-unused-command-line-argument -Wno-pass-failed" ^
  -DCMAKE_PREFIX_PATH=C:/AI/rdna-spike/therock ^
  -DGGML_HIP=ON ^
  -DGGML_HIP_RCCL=OFF ^
  -DGPU_TARGETS=gfx1201 ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build <build-dir> --target llama-server llama-bench llama-cli
```

Stage the TheRock runtime beside the executables in `<build-dir>\bin`: `amdhip64_7.dll`, `amd_comgr.dll`, `hiprtc0718.dll`, `rocm_kpack.dll`, `rocblas.dll`, `hipblas.dll`, plus the `rocblas/` and `hipblaslt/` library trees. Verify at startup that the HIP runtime loads from the exe's own directory, not System32 — the Adrenalin driver's runtime caps the pinned host-expert tier at ~9.3 GiB; the TheRock runtime pins far more.

## Acceptance test

```
llama-cli.exe -m <Signal-2-GGUF> -ngl 99 -ncmoe 48 -lme auto -c 8192 ^
  -p "The capital of France is" -n 32 --seed 42 --temp 0
```

Must print coherent text ("Paris"). A load without the Hadamard rotation produces garbage — that is a failed port, not a slow one.

## Best-known bench configuration (Nov 28 2026)

Server, Signal 2, `-c 8192 -fa on --fit off`, warm cache (same process, several requests in):

```
set MOE_EXPERT_CACHE_MIB=8192
set GGML_CUDA_SLAB_MIN_ARENA_MIB=1024
set GGML_CUDA_SLAB_RESERVE_MIB=1024
llama-server.exe -m <Signal-2-GGUF> -ngl 99 -ncmoe 48 -lme auto ^
  -ctk q4_0 -ctv q4_0 -fa on -c 8192 --fit off
```

Warm decode **12.7 tok/s**, warm prefill 82–84 tok/s, expert-arena hit rate ~91% and climbing. Notes:

- The expert-cache slab only initializes with the floor lowered (`GGML_CUDA_SLAB_MIN_ARENA_MIB`) and a quantized KV cache; at fp16 KV it refuses and experts stream from host RAM (~8.5 tok/s).
- The separate MTP draft GGUF is a net loss on 16 GiB VRAM: its weights shrink the arena from ~8 GiB to ~1.8 GiB (6.9–7.3 tok/s).
- Asymmetric KV (K q8_0 / V q4_0, Strata's `k8v4`) is **not supported** for qwen4exp here — K and V cache types must match. Matched q4_0 is the low-KV option; it buys ~0.4 GiB of extra arena over q8_0.
- Reference point: Strata (closed engine, same model, same GPU) decodes at ~35 tok/s with a 14 GiB resident-expert budget, a calibrated expert profile, and integrated spec decoding. The gap is engine work (miss-path overlap, profile pinning), not configuration.

## House rules

- No model files in this repo. Source, build recipe, and bench records only.
- Everything is MIT-licensed upstream work (ggml authors; rdna-boosts © stew675; Prism/trellis port sources from the Agention llama.cpp fork) plus the WDDM fix noted above.
