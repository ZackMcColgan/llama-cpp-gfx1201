# M1 Task 09 (S2) - static-arena acceptance smoke.
#
# One llama-server session, N consecutive turns on the bench-xl smoke prompt
# (arenafix inners verbatim), GGML_CUDA_PROFILE=2 with per-cycle JSONL out so
# the analyzer can derive per-turn cache hit rates from the profiler deltas
# (hits / colds / fill_mb) over each turn's profiler line range.
#
# Configuration is entirely by process env set in the gate request; the
# session JSON records exactly which env was in force:
#   baseline : MOE_EXPERT_CACHE_AUX_RESERVE_MIB=1017 (cache-engaged main)
#   static   : GGML_MOE_STATIC_ARENA=1
#   stock    : (no env)
#
# Run through the GPU gate wrapper like every other GPU job on this machine.
param(
    [string]$Tag        = 't09',
    [string]$Repo       = 'C:\AI\rdna-spike\llama.cpp',
    [string]$OutDir     = '',
    [string]$PromptFile = 'C:\Users\zackm\bench-xl.txt',
    [string]$ServerExe  = 'C:\AI\rdna-spike\build\bin\llama-server.exe',
    [int]$Turns         = 10
)
$ErrorActionPreference = 'Stop'
if (-not $OutDir) { $OutDir = Join-Path $Repo 'results\2026-12-02-m1' }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Model  = 'C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf'
$Draft  = 'C:\AI\rdna-spike\models\mtp-Qwen3.8-Flash-Next-draft.gguf'
$Prompt = ([IO.File]::ReadAllText($PromptFile)).Trim()
$Port   = 8099

$TurnsPath   = Join-Path $OutDir "$Tag-turns.jsonl"
$ProfPath    = Join-Path $OutDir "$Tag-prof.jsonl"
$ErrLog      = Join-Path $OutDir "$Tag-server.err"
$SessionPath = Join-Path $OutDir "$Tag-session.json"

$env:GGML_CUDA_PROFILE = '2'
$env:GGML_CUDA_PROFILE_OUT = $ProfPath

$session = [ordered]@{
    tag                    = $Tag
    ts_start               = (Get-Date).ToString('o')
    aux_reserve_mib        = $env:MOE_EXPERT_CACHE_AUX_RESERVE_MIB
    ggml_moe_static_arena  = $env:GGML_MOE_STATIC_ARENA
    moe_expert_seed_heat_pct = $env:MOE_EXPERT_SEED_HEAT_PCT
    moe_host_pool_mib      = $env:MOE_HOST_POOL_MIB
    ggml_moe_cold_ring     = $env:GGML_MOE_COLD_RING
    ggml_cuda_profile      = $env:GGML_CUDA_PROFILE
    server_exe             = $ServerExe
    turns_planned          = $Turns
}
($session | ConvertTo-Json -Compress) | Out-File -FilePath $SessionPath -Encoding utf8
Write-Output "T09 tag=$Tag STATIC=[$env:GGML_MOE_STATIC_ARENA] AUX=[$env:MOE_EXPERT_CACHE_AUX_RESERVE_MIB] SEED_PCT=[$env:MOE_EXPERT_SEED_HEAT_PCT]"

function Get-ProfLines {
    if (Test-Path $ProfPath) { return (Get-Content $ProfPath | Measure-Object -Line).Lines }
    return 0
}

$serverProc = $null
try {
    $args = @(
        '-m', $Model, '--model-draft', $Draft,
        '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.70', '--spec-draft-kv-window', '16384',
        '-ngl', '99', '-ncmoe', '48', '-lme', 'auto',
        '-c', '131072', '-ctk', 'q8_0', '-ctv', 'q4_0', '-fa', 'on', '--fit', 'off',
        '--port', "$Port", '--host', '127.0.0.1'
    )
    $serverProc = Start-Process -FilePath $ServerExe -ArgumentList $args -WorkingDirectory (Split-Path $ServerExe) `
        -RedirectStandardError $ErrLog -RedirectStandardOutput ($ErrLog + '.out') -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(300)
    $ok = $false
    while ((Get-Date) -lt $deadline) {
        if ($serverProc.HasExited) { throw "server exited early with code $($serverProc.ExitCode); see $ErrLog" }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
            if ($h.status -eq 'ok') { $ok = $true; break }
        } catch { Start-Sleep -Seconds 5 }
    }
    if (-not $ok) { throw 'server did not become healthy within 300 s' }
    Write-Output "server healthy pid=$($serverProc.Id)"

    $sha = [System.Security.Cryptography.SHA256]::Create()
    for ($t = 1; $t -le $Turns; $t++) {
        $linesStart = Get-ProfLines
        $tsStart = Get-Date
        $body = @{
            prompt       = $Prompt
            n_predict    = 128
            temperature  = 0
            seed         = 42
            cache_prompt = $true
        } | ConvertTo-Json -Depth 6 -Compress
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post `
            -ContentType 'application/json' -Body $body -TimeoutSec 1500
        $tsEnd = Get-Date
        $linesEnd = Get-ProfLines
        $bytes = [Text.Encoding]::UTF8.GetBytes($resp.content)
        $hash = ($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') }) -join ''
        $rec = [ordered]@{
            tag             = $Tag
            turn            = $t
            ts_start        = $tsStart.ToString('o')
            ts_end          = $tsEnd.ToString('o')
            elapsed_s       = [math]::Round(($tsEnd - $tsStart).TotalSeconds, 3)
            sha256          = $hash
            predicted_n     = $resp.timings.predicted_n
            tg              = $resp.timings.predicted_per_second
            prompt_n        = $resp.timings.prompt_n
            prompt_ms       = $resp.timings.prompt_ms
            prompt_per_second = $resp.timings.prompt_per_second
            stop_type       = $resp.stop_type
            prof_lines_start = $linesStart
            prof_lines_end   = $linesEnd
        }
        ($rec | ConvertTo-Json -Compress) | Add-Content -Path $TurnsPath -Encoding UTF8
        Write-Output ("{0} turn {1}: tg={2:N2} pp={3:N1} pred_n={4} elapsed={5:N1}s prof_lines={6}->{7}" -f `
            $Tag, $t, $resp.timings.predicted_per_second, $resp.timings.prompt_per_second, `
            $resp.timings.predicted_n, ($tsEnd - $tsStart).TotalSeconds, $linesStart, $linesEnd)
    }
} finally {
    if ($serverProc -and -not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
    Write-Output "T09 tag=$Tag done"
}
