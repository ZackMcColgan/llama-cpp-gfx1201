# gate-m0-f1.ps1 - gate script for M0 Task 05 (F1) ring transport falsifier.
# Invoked by run-gpu-gate.ps1 (single-GPU alternation wrapper) after Strata
# is stopped and the card is verified quiet. Runs the standalone benchmark
# for both arms and tees the raw output into the results directory.
$ErrorActionPreference = 'Continue'
$exe = 'C:\AI\rdna-spike\build\bin\bench-moe-cold-ring.exe'
$out = 'C:\AI\rdna-spike\llama.cpp\results\2026-12-02-m0\f1-raw-log.txt'
if (-not (Test-Path $exe)) { Write-Output "BENCH_EXE_MISSING: $exe"; exit 10 }
& $exe --arm both --wraps 120 | Tee-Object -FilePath $out
exit $LASTEXITCODE
