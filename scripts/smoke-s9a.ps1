# S9a determinism / stop-reason harness.
#
# Paired cold restarts (off1, off2) of llama-server with the profiler OFF,
# N turns each on the standard bench-xl smoke prompt (temp 0, seed 42,
# n_probs 5). Per turn the raw record banks the five S9a fields
# (finish_reason, stop_type, first_token_id, logits_finite, graph_aborts)
# plus the SHA-256 of the completion text and the full response.
# scripts/smoke-s9a-analyze.py then classifies the pair: within one serving
# regime, a first divergence that is a top-2 swap with margin <= 0.25 is
# INSTRUMENT-NOISE; anything else is CONTROL-UNSTABLE. Cross-regime pairs
# refuse identity claims (CROSS-REGIME).
#
# Run through the GPU gate wrapper like every other GPU job on this machine.
param(
    [string]$Repo       = 'C:\AI\rdna-spike\llama.cpp',
    [string]$OutDir     = '',
    [string]$PromptFile = 'C:\Users\zackm\bench-xl.txt',
    [string]$ServerExe  = 'C:\AI\rdna-spike\build\bin\llama-server.exe',
    [int]$Turns         = 3
)
$ErrorActionPreference = 'Stop'
if (-not $OutDir) { $OutDir = Join-Path $Repo 'results\2026-12-02-stage0' }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Model     = 'C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf'
$Draft     = 'C:\AI\rdna-spike\models\mtp-Qwen3.8-Flash-Next-draft.gguf'
$Prompt    = ([IO.File]::ReadAllText($PromptFile)).Trim()
$RawPath   = Join-Path $OutDir 's9a-raw.jsonl'
$Port      = 8099

function Start-S9aServer([string]$ErrLog) {
    $args = @(
        '-m', $Model, '--model-draft', $Draft,
        '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.70', '--spec-draft-kv-window', '16384',
        '-ngl', '99', '-ncmoe', '48', '-lme', 'auto',
        '-c', '131072', '-ctk', 'q8_0', '-ctv', 'q4_0', '-fa', 'on', '--fit', 'off',
        '--port', "$Port", '--host', '127.0.0.1'
    )
    $proc = Start-Process -FilePath $ServerExe -ArgumentList $args -WorkingDirectory (Split-Path $ServerExe) `
        -RedirectStandardError $ErrLog -RedirectStandardOutput ($ErrLog + '.out') -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(300)
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { throw "server exited early with code $($proc.ExitCode); see $ErrLog" }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
            if ($h.status -eq 'ok') { return $proc }
        } catch { Start-Sleep -Seconds 5 }
    }
    throw 'server did not become healthy within 300 s'
}

function Stop-S9aServer($proc) {
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
}

$sha = [System.Security.Cryptography.SHA256]::Create()
foreach ($session in @('off1', 'off2')) {
    $errLog = Join-Path $OutDir "srv-s9a-$session.err"
    $proc = Start-S9aServer $errLog
    try {
        for ($t = 1; $t -le $Turns; $t++) {
            $body = @{
                prompt      = $Prompt
                n_predict   = 128
                temperature = 0
                seed        = 42
                cache_prompt = $true
                n_probs     = 5
            } | ConvertTo-Json -Depth 6 -Compress
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post `
                -ContentType 'application/json' -Body $body -TimeoutSec 1500
            $bytes = [Text.Encoding]::UTF8.GetBytes($resp.content)
            $hash = ($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') }) -join ''
            $rec = [ordered]@{
                session  = $session
                turn     = $t
                ts       = (Get-Date).ToString('o')
                sha256   = $hash
                response = $resp
            }
            ($rec | ConvertTo-Json -Depth 12 -Compress) | Add-Content -Path $RawPath -Encoding UTF8
            Write-Output ("{0} turn {1}: sha={2} finish={3} stop={4} first={5} finite={6} aborts={7}" -f `
                $session, $t, $hash.Substring(0, 8), $resp.finish_reason, $resp.stop_type, `
                $resp.first_token_id, $resp.logits_finite, $resp.graph_aborts)
        }
    } finally {
        Stop-S9aServer $proc
    }
}

$analysisPath = Join-Path $OutDir 's9a-analysis.json'
python (Join-Path $Repo 'scripts\smoke-s9a-analyze.py') $RawPath $analysisPath
exit $LASTEXITCODE
