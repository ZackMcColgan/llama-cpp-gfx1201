# M1 Task 09 acceptance (c): test-backend-ops MUL_MAT_ID through the GPU gate.
# Runs the backend test binary on the CUDA backend and banks the raw output.
$ErrorActionPreference = "Continue"
$repo = "C:\AI\rdna-spike\llama.cpp"
$out  = Join-Path $repo "results\2026-12-02-m1\t09-tbo.out"
& "C:\AI\rdna-spike\build\bin\test-backend-ops.exe" test -b ROCm0 -o MUL_MAT_ID 2>&1 |
    Out-File -FilePath $out -Encoding utf8
"exit=$LASTEXITCODE" | Out-File -FilePath $out -Encoding utf8 -Append
