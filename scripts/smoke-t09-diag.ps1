# M1 Task 09 diagnostic: harness-identical server at full verbosity, one short
# completion to trigger sizing, wait for the static-arena LOCKED line, stop.
# The seed INFO lines for the divergent layer are the target.
param(
    [string]$Tag = 't09-diag'
)
$ErrorActionPreference = 'Stop'
$repo    = 'C:\AI\rdna-spike\llama.cpp'
$results = Join-Path $repo 'results\2026-12-02-m1'
$exe     = 'C:\AI\rdna-spike\build\bin\llama-server.exe'
$model   = 'C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf'
$draft   = 'C:\AI\rdna-spike\models\mtp-Qwen3.8-Flash-Next-draft.gguf'
$prompt  = ([IO.File]::ReadAllText('C:\Users\zackm\bench-xl.txt')).Trim()
$errLog  = Join-Path $results "$Tag-server.err"
$outLog  = Join-Path $results "$Tag-server.err.out"
foreach ($f in @($errLog, $outLog)) { if (Test-Path $f) { Remove-Item $f -Force } }

$args = @(
    '-m', $model, '--model-draft', $draft,
    '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.70', '--spec-draft-kv-window', '16384',
    '-ngl', '99', '-ncmoe', '48', '-lme', 'auto',
    '-c', '131072', '-ctk', 'q8_0', '-ctv', 'q4_0', '-fa', 'on', '--fit', 'off',
    '--port', '8099', '--host', '127.0.0.1', '-lv', '5'
)
$p = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory (Split-Path $exe) `
        -RedirectStandardError $errLog -RedirectStandardOutput $outLog -PassThru -WindowStyle Hidden
try {
    $deadline = (Get-Date).AddSeconds(300)
    $ok = $false
    while ((Get-Date) -lt $deadline) {
        if ($p.HasExited) { throw "server exited early" }
        try {
            $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/health' -TimeoutSec 5
            if ($h.status -eq 'ok') { $ok = $true; break }
        } catch { Start-Sleep -Seconds 5 }
    }
    if (-not $ok) { throw 'server did not become healthy' }
    $body = @{ prompt = $prompt; n_predict = 8; temperature = 0; seed = 42; cache_prompt = $true } |
        ConvertTo-Json -Depth 6 -Compress
    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:8099/completion' -Method Post `
        -ContentType 'application/json' -Body $body -TimeoutSec 1500
    $deadline = (Get-Date).AddSeconds(240)
    $locked = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        if ((Test-Path $errLog) -and (Select-String -Path $errLog -Pattern 'static arena LOCKED' -Quiet)) {
            $locked = $true
            break
        }
        if ($p.HasExited) { break }
    }
    Write-Output "locked=$locked exited=$($p.HasExited)"
} finally {
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
}
