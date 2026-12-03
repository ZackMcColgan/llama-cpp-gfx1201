# M0 Task 06 (F2) - page-cache residency falsifier smoke.
#
# One llama-server session, N consecutive turns on the bench-xl smoke prompt
# (arenafix inners verbatim), GGML_CUDA_PROFILE=2 with per-cycle JSONL out,
# plus a ~1 Hz Windows performance-counter capture for the whole session:
#   Memory\Page Reads/sec, PhysicalDisk(_Total)\Disk Read Bytes/sec,
#   Memory\Standby Cache Normal Priority Bytes, Memory\Available Bytes.
#
# Arm selection is by process env set in the gate request:
#   Arm A (stock):     no overrides (host pool allocates as main does)
#   Arm B (zero-pool): MOE_HOST_POOL_MIB=0 (S1 fence makes it real)
# GGML_MOE_COLD_RING is never set by this harness.
#
# Run through the GPU gate wrapper like every other GPU job on this machine.
param(
    [string]$Arm        = 'A',
    [string]$Repo       = 'C:\AI\rdna-spike\llama.cpp',
    [string]$OutDir     = '',
    [string]$PromptFile = 'C:\Users\zackm\bench-xl.txt',
    [string]$ServerExe  = 'C:\AI\rdna-spike\build\bin\llama-server.exe',
    [int]$Turns         = 20
)
$ErrorActionPreference = 'Stop'
if (-not $OutDir) { $OutDir = Join-Path $Repo 'results\2026-12-02-m0' }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Model  = 'C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf'
$Draft  = 'C:\AI\rdna-spike\models\mtp-Qwen3.8-Flash-Next-draft.gguf'
$Prompt = ([IO.File]::ReadAllText($PromptFile)).Trim()
$Port   = 8099
$tag    = "f2-arm$Arm"

$TurnsPath  = Join-Path $OutDir "$tag-turns.jsonl"
$ProfPath   = Join-Path $OutDir "$tag-prof.jsonl"
$CsvPath    = Join-Path $OutDir "$tag-counters.csv"
$StopFile   = Join-Path $OutDir "$tag-counters.stop"
$ErrLog     = Join-Path $OutDir "$tag-server.err"
$SessionPath = Join-Path $OutDir "$tag-session.json"

$env:GGML_CUDA_PROFILE = '2'
$env:GGML_CUDA_PROFILE_OUT = $ProfPath

# Session metadata: exactly which arm env was in force.
$session = [ordered]@{
    arm               = $Arm
    ts_start          = (Get-Date).ToString('o')
    moe_host_pool_mib = $env:MOE_HOST_POOL_MIB
    ggml_moe_cold_ring = $env:GGML_MOE_COLD_RING
    ggml_cuda_profile = $env:GGML_CUDA_PROFILE
    server_exe        = $ServerExe
    turns_planned     = $Turns
}
($session | ConvertTo-Json -Compress) | Out-File -FilePath $SessionPath -Encoding utf8
Write-Output "F2 arm=$Arm MOE_HOST_POOL_MIB=[$env:MOE_HOST_POOL_MIB] GGML_MOE_COLD_RING=[$env:GGML_MOE_COLD_RING]"

# --- perf counter capture loop (separate process, ~1 Hz, until stop file) ---
$counterScript = Join-Path $OutDir "$tag-counterloop.ps1"
$counterBody = @'
param([string]$Csv, [string]$StopFile)
"ts,page_reads_sec,disk_read_bytes_sec,standby_normal_bytes,available_bytes" | Out-File -FilePath $Csv -Encoding ascii
$paths = @('\Memory\Page Reads/sec', '\PhysicalDisk(_Total)\Disk Read Bytes/sec', '\Memory\Standby Cache Normal Priority Bytes', '\Memory\Available Bytes')
while (-not (Test-Path $StopFile)) {
    try {
        $s = Get-Counter -Counter $paths -ErrorAction Stop
        $pr = 0.0; $dr = 0.0; $sb = 0.0; $ab = 0.0
        foreach ($cs in $s.CounterSamples) {
            if ($cs.Path -like '*memory\page reads/sec') { $pr = $cs.CookedValue }
            elseif ($cs.Path -like '*physicaldisk(_total)\disk read bytes/sec') { $dr = $cs.CookedValue }
            elseif ($cs.Path -like '*memory\standby cache normal priority bytes') { $sb = $cs.CookedValue }
            elseif ($cs.Path -like '*memory\available bytes') { $ab = $cs.CookedValue }
        }
        ("{0},{1},{2},{3},{4}" -f (Get-Date).ToString('o'), $pr, $dr, $sb, $ab) | Add-Content -Path $Csv -Encoding ascii
    } catch {}
    Start-Sleep -Seconds 1
}
'@
$counterBody | Out-File -FilePath $counterScript -Encoding ascii
Remove-Item $StopFile -Force -ErrorAction SilentlyContinue
$counterProc = Start-Process -FilePath 'powershell.exe' -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$counterScript`" -Csv `"$CsvPath`" -StopFile `"$StopFile`"" -PassThru -WindowStyle Hidden
Write-Output "counter capture pid=$($counterProc.Id) csv=$CsvPath"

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
            arm             = $Arm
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
        Write-Output ("arm{0} turn {1}: tg={2:N2} pp={3:N1} pred_n={4} elapsed={5:N1}s prof_lines={6}->{7}" -f `
            $Arm, $t, $resp.timings.predicted_per_second, $resp.timings.prompt_per_second, `
            $resp.timings.predicted_n, ($tsEnd - $tsStart).TotalSeconds, $linesStart, $linesEnd)
    }
} finally {
    if ($serverProc -and -not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
    New-Item -ItemType File -Path $StopFile -Force | Out-Null
    if ($counterProc) { $counterProc.WaitForExit(30000) | Out-Null }
    Write-Output "F2 arm=$Arm done; counters stopped"
}
