# gate-m0-f1.ps1 - gate script for M0 Task 05 (F1) ring transport falsifier.
# Invoked by run-gpu-gate.ps1 (single-GPU alternation wrapper) after Strata
# is stopped and the card is verified quiet. Runs the standalone benchmark
# for both arms and tees the raw output into the results directory.
#   Mode 'std'      -> per-slot sync,      log f1-raw-log.txt
#   Mode 'pipeline' -> sync per wraparound, log f1-raw-log-run3.txt
param([string]$Mode = 'std')
$ErrorActionPreference = 'Continue'
$exe = 'C:\AI\rdna-spike\build\bin\bench-moe-cold-ring.exe'
if (-not (Test-Path $exe)) { Write-Output "BENCH_EXE_MISSING: $exe"; exit 10 }
if ($Mode -eq 'pipeline') {
    $out = 'C:\AI\rdna-spike\llama.cpp\results\2026-12-02-m0\f1-raw-log-run3.txt'
    & $exe --arm both --wraps 120 --pipeline | Tee-Object -FilePath $out
} else {
    $out = 'C:\AI\rdna-spike\llama.cpp\results\2026-12-02-m0\f1-raw-log.txt'
    & $exe --arm both --wraps 120 | Tee-Object -FilePath $out
}
exit $LASTEXITCODE
