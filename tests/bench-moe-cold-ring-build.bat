@echo off
REM bench-moe-cold-ring-build.bat - standalone build for the M0 Task 05 (F1)
REM ring transport falsifier. Uses hipcc from the same ROCm toolchain as the
REM main build (C:\AI\rdna-spike\therock). Deliberately does NOT go through
REM the llama.cpp CMake tree: the benchmark is a self-contained HIP program
REM and must not perturb engine build files.
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set "ROCM_PATH=C:\AI\rdna-spike\therock"
set "HIP_PATH=C:\AI\rdna-spike\therock"
set "HIP_DEVICE_LIB_PATH=C:\AI\rdna-spike\therock\lib\llvm\amdgcn\bitcode"
set "PATH=C:\AI\rdna-spike\therock\lib\llvm\bin;C:\AI\rdna-spike\therock\bin;%PATH%"

if not exist C:\AI\rdna-spike\build\bin mkdir C:\AI\rdna-spike\build\bin

hipcc -O3 -std=c++17 -msse4.2 --offload-arch=gfx1201 "%~dp0bench-moe-cold-ring.cu" -o C:\AI\rdna-spike\build\bin\bench-moe-cold-ring.exe
exit /b %errorlevel%
