param(
 [string]$Tag = 'base',
 [string]$Model = 'C:\AI\models\Qwen4-35B-A3B\Qwen4-35B-A3B-Q4_K_M.gguf',
 [string]$Mtp = 'C:\AI\models\Qwen4-35B-A3B\mtp-Qwen4-35B-A3B-Q4_K_M.gguf',
 [int]$NMax = 2, [int]$Ncmoe = 48,
 [int]$ArenaMib = 0, [int]$PoolMib = 0,
 [string]$Mode = 'full',
 [int]$FreshReps = 1, [int]$FreshStart = 1,
 [int]$NPredictStd = 256, [int]$NPredictFresh = 512,
 [int]$StdTurns = 3,
 [string]$ServerExe = 'C:\AI\stock-llamacpp\rocm\llama-server.exe',
 [int]$MoeCacheMib = 0, [switch]$Mmproj, [switch]$OtEmb,
 [string]$SpecType = 'draft-mtp'
)
$ErrorActionPreference = 'Continue'
$outDir = 'C:\Users\zackm\qwen4-tune'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$summaryPath = "$outDir\turns-$Tag.jsonl"
if (Test-Path $summaryPath) { Remove-Item $summaryPath -Force }
$logPath = "$outDir\tune-$Tag.log"
function Log($m) { Write-Host $m; Add-Content -Path $logPath -Value ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }
Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue
Start-Sleep 2
$env:GGML_CUDA_MIN_FREE_MIB = '512'
$env:GGML_CUDA_MALLOC_COUNT = '2'
Remove-Item Env:MOE_EXPERT_CACHE_MIB -ErrorAction SilentlyContinue
Remove-Item Env:MOE_HOST_POOL_MIB -ErrorAction SilentlyContinue
$exe = $ServerExe
$errLog = "$outDir\server-$Tag.err.log"
$outLog = "$outDir\server-$Tag.out.log"
$sargs = @('-m',$Model)
if ($Mtp -ne '') { $sargs += @('-md',$Mtp,'--spec-type',$SpecType,'--spec-draft-n-max',"$NMax",'--spec-draft-p-min','0.70') }
$sargs += @('-ngl','99','-ncmoe',"$Ncmoe",'-c','131072','-ctk','q8_0','-ctv','q4_0','-fa','on','--fit','off','--port','8099','--host','127.0.0.1')
if ($MoeCacheMib -gt 0) { $sargs += @('--moe-cache-mib',"$MoeCacheMib") }
if ($Mmproj) { $sargs += @('--mmproj','C:\AI\models\Qwen4-35B-A3B\mmproj-Qwen4-35B-A3B-BF16.gguf') }
if ($OtEmb) { $sargs += @('-ot','per_layer_token_embd=CPU') }
Log ("starting STOCK server tag=$Tag moecache_mib=$MoeCacheMib nmax=$NMax ncmoe=$Ncmoe exe=$exe model=$Model")
Log ("args: " + ($sargs -join ' '))
$p = Start-Process -FilePath $exe -ArgumentList $sargs -WorkingDirectory (Split-Path $exe) -RedirectStandardInput C:\Users\zackm\empty.in -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -NoNewWindow
$sw = [Diagnostics.Stopwatch]::StartNew(); $ok = $false
while ($sw.Elapsed.TotalSeconds -lt 600) { Start-Sleep 3; if ($p.HasExited) { break }; try { if ((Invoke-WebRequest http://127.0.0.1:8099/health -TimeoutSec 3 -UseBasicParsing).StatusCode -eq 200) { $ok = $true; break } } catch {} }
if (-not $ok) { Log "$Tag NOSTART exited=$($p.HasExited)"; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Log "TUNE_DONE tag=$Tag verdict=FAIL reason=NOSTART"; exit 2 }
Log ("server healthy after {0:N0}s" -f $sw.Elapsed.TotalSeconds)
$allFinite = $true; $minProb = [int]::MaxValue; $turnCount = 0
function Do-Turn($kind, $idx, $promptFile, $nPredict, $cachePrompt, $timeout) {
  $prompt = [IO.File]::ReadAllText($promptFile, (New-Object Text.UTF8Encoding($false, $false))).Trim()
  $body = @{prompt=$prompt; n_predict=$nPredict; temperature=0.0; seed=42; cache_prompt=$cachePrompt; n_probs=10} | ConvertTo-Json -Compress
  try { $r = Invoke-RestMethod http://127.0.0.1:8099/completion -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec $timeout }
  catch { Log ("$kind$idx HTTP_ERROR " + $_.Exception.Message); return $null }
  $h = [BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($r.content))).Replace('-','').Substring(0,10)
  $finite = $true; $nprob = 0
  $cps = $r.completion_probabilities
  if ($null -eq $cps -or $cps.Count -eq 0) { $finite = $false }
  else {
    foreach ($cp in $cps) {
      $nprob++
      $vals = @($cp.logprob)
      if ($cp.top_logprobs) { foreach ($tl in $cp.top_logprobs) { $vals += $tl.logprob } }
      foreach ($v in $vals) {
        if ($null -eq $v) { $finite = $false }
        else { $d = [double]$v; if ([double]::IsNaN($d) -or [double]::IsInfinity($d)) { $finite = $false } }
      }
    }
  }
  if ($nprob -eq 0) { $finite = $false }
  $tm = $r.timings
  $acc = $null; if ($tm.draft_n -gt 0) { $acc = [math]::Round($tm.draft_n_accepted / $tm.draft_n, 4) }
  $rec = [ordered]@{tag=$script:Tag; kind=$kind; idx=$idx; prompt_file=[IO.Path]::GetFileName($promptFile);
    prompt_n=$tm.prompt_n; prompt_per_second=$tm.prompt_per_second; predicted_n=$tm.predicted_n;
    predicted_ms=$tm.predicted_ms; predicted_per_second=$tm.predicted_per_second;
    draft_n=$tm.draft_n; draft_n_accepted=$tm.draft_n_accepted; acceptance=$acc;
    logits_finite=$finite; n_prob_entries=$nprob; sha1_10=$h; stop_type=$r.stop_type; truncated=$r.truncated}
  ($rec | ConvertTo-Json -Compress) | Add-Content -Path $script:summaryPath
  Log ("{0}{1} pp={2:N1} tg={3:N2} acc={4} finite={5} nprob={6} hash={7}" -f $kind, $idx, $tm.prompt_per_second, $tm.predicted_per_second, $acc, $finite, $nprob, $h)
  $script:turnCount++
  if (-not $finite) { $script:allFinite = $false }
  if ($nprob -lt $script:minProb) { $script:minProb = $nprob }
  return $rec
}
$stdRecs = @(); $freshRecs = @()
if ($Mode -eq 'full' -or $Mode -eq 'std') {
  for ($t = 1; $t -le $StdTurns; $t++) {
    $to = if ($t -eq 1) { 1200 } else { 600 }
    $rec = Do-Turn 'std' $t 'C:\Users\zackm\bench-xl.txt' $NPredictStd ($t -gt 1) $to
    if ($null -eq $rec) { break }
    $stdRecs += $rec
  }
}
if ($Mode -eq 'full' -or $Mode -eq 'freshreps') {
  $n = if ($Mode -eq 'full') { 1 } else { $FreshReps }
  for ($i = 0; $i -lt $n; $i++) {
    $num = $FreshStart + $i
    $pf = 'C:\Users\zackm\fresh\fresh-{0:D2}.txt' -f $num
    $rec = Do-Turn 'fresh' ($i + 1) $pf $NPredictFresh $false 1200
    if ($null -eq $rec) { break }
    $freshRecs += $rec
  }
}
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Start-Sleep 2
# ---- parse server err log for cache stats ----
$err = Get-Content -Raw $errLog
function LastMatch($pat) { $m = [regex]::Matches($err, $pat); if ($m.Count -gt 0) { return $m[$m.Count - 1] } else { return $null } }
$arenaInit = $null; $arenaOf = $null; $residency = $null
$m = LastMatch 'arena ([\d.]+) MiB of ([\d.]+) MiB host experts \(([\d.]+)% residency\)'
if ($m) { $arenaInit = [double]$m.Groups[1].Value; $arenaOf = [double]$m.Groups[2].Value; $residency = [double]$m.Groups[3].Value }
$evictTotal = 0.0; $evictCount = 0
foreach ($em in [regex]::Matches($err, 'moe_cache_evict_slab_range: evicted ([\d.]+) MiB')) { $evictTotal += [double]$em.Groups[1].Value; $evictCount++ }
$arenaSteady = $null
$m = LastMatch 'arena now ([\d.]+) MiB'
if ($m) { $arenaSteady = [double]$m.Groups[1].Value }
$poolSlots = $null; $poolCov = $null
$m = LastMatch '(\d+)/(\d+) slots = ([\d. ]+)% coverage'
if ($m) { $poolSlots = $m.Groups[1].Value + '/' + $m.Groups[2].Value; $poolCov = [double]$m.Groups[3].Value.Trim() }
$turnHits = @()
foreach ($hm in [regex]::Matches($err, 'MoE arena = ([\d.]+) \((\d+) hit / (\d+) reaches this turn\)')) {
  $turnHits += [ordered]@{rate=[double]$hm.Groups[1].Value; hit=[long]$hm.Groups[2].Value; reaches=[long]$hm.Groups[3].Value}
}
$statsLines = @()
foreach ($sm in [regex]::Matches($err, '(?m)^.*moe_cache_get_stats.*$')) { $statsLines += $sm.Value.Trim() }
$hostUpd = @()
foreach ($um in [regex]::Matches($err, '(?m)^.*host_update.*$')) { $hostUpd += $um.Value.Trim() }
# ---- aggregates ----
$stdSteady = $null
if ($stdRecs.Count -ge 3) {
  $sn = 0.0; $sm2 = 0.0
  for ($i = 2; $i -lt $stdRecs.Count; $i++) { $sn += [double]$stdRecs[$i]['predicted_n']; $sm2 += [double]$stdRecs[$i]['predicted_ms'] }
  if ($sm2 -gt 0) { $stdSteady = [math]::Round($sn / $sm2 * 1000, 2) }
}
$freshDecode = $null; $freshAcc = $null; $freshPrompt = $null
if ($freshRecs.Count -gt 0) {
  $fn = 0.0; $fm = 0.0; $da = 0.0; $dac = 0.0; $fp = 0.0
  foreach ($fr in $freshRecs) { $fn += [double]$fr['predicted_n']; $fm += [double]$fr['predicted_ms']; $da += [double]$fr['draft_n']; $dac += [double]$fr['draft_n_accepted']; $fp += [double]$fr['prompt_per_second'] }
  if ($fm -gt 0) { $freshDecode = [math]::Round($fn / $fm * 1000, 2) }
  if ($da -gt 0) { $freshAcc = [math]::Round($dac / $da, 4) }
  $freshPrompt = [math]::Round($fp / $freshRecs.Count, 1)
}
$pass = $allFinite -and ($minProb -gt 0) -and ($turnCount -gt 0)
$sum = [ordered]@{tag=$Tag; mode=$Mode; arena_mib_req=$ArenaMib; pool_mib_req=$PoolMib; nmax=$NMax; ncmoe=$Ncmoe; model=[IO.Path]::GetFileName($Model);
  turns=$turnCount; finite_all=$allFinite; nprob_min=$minProb; verdict=$(if ($pass) { 'PASS' } else { 'FAIL' });
  std_prompt_tps=$(if ($stdRecs.Count -gt 0) { $stdRecs[0]['prompt_per_second'] } else { $null });
  std_decode_steady_tps=$stdSteady; fresh_decode_tps=$freshDecode; fresh_acceptance=$freshAcc; fresh_prompt_tps=$freshPrompt;
  arena_init_mib=$arenaInit; arena_of_mib=$arenaOf; residency_pct=$residency; arena_steady_mib=$arenaSteady;
  evict_mib_total=[math]::Round($evictTotal, 1); evict_events=$evictCount; pool_slots=$poolSlots; pool_coverage_pct=$poolCov;
  turn_arena_rates=$turnHits; stats_lines=$statsLines; host_update_lines=$hostUpd}
($sum | ConvertTo-Json -Depth 6) | Set-Content -Path "$outDir\tune-$Tag.summary.json" -Encoding UTF8
Log ("TUNE_DONE tag=$Tag verdict=" + $sum.verdict + " std_pp=" + $sum.std_prompt_tps + " std_tg_steady=" + $stdSteady + " fresh_tg=" + $freshDecode + " fresh_acc=" + $freshAcc + " arena=" + $arenaInit + " steady_arena=" + $arenaSteady + " resid=" + $residency + " evict=" + $evictTotal + " pool=" + $poolSlots)
if ($pass) { exit 0 } else { exit 2 }
