param([string]$Tag = 'qwen4-port', [int]$Turns = 10, [int]$NMax = 3, [string]$Model = 'D:\models\Qwen4-35B-A3B\Qwen4-35B-A3B-Q4_K_M.gguf')
$ErrorActionPreference = 'Continue'
$outDir = 'C:\Users\zackm\qwen4-verify'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$summaryPath = "$outDir\turns-$Tag.jsonl"
if (Test-Path $summaryPath) { Remove-Item $summaryPath -Force }
function Log($m) { Write-Host $m; Add-Content -Path "$outDir\smoke-$Tag.log" -Value ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }
Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue
Start-Sleep 2
$exe = 'C:\AI\rdna-spike\build\bin\llama-server.exe'
$errLog = "$outDir\server-$Tag.err.log"
$outLog = "$outDir\server-$Tag.out.log"
$env:GGML_CUDA_MIN_FREE_MIB = '512'
$env:GGML_CUDA_MALLOC_COUNT = '2'
$sargs = @('-m',$Model,
  '-md','C:\AI\models\Qwen4-35B-A3B\mtp-Qwen4-35B-A3B-Q4_K_M.gguf',
  '--spec-draft-n-max',"$NMax",'--spec-draft-p-min','0.70','--spec-draft-kv-window','16384',
  '-ngl','99','-ncmoe','48','-lme','auto','-c','131072','-ctk','q8_0','-ctv','q4_0',
  '-fa','on','--fit','off','--port','8099','--host','127.0.0.1')
Log ("starting server: " + ($sargs -join ' '))
$p = Start-Process -FilePath $exe -ArgumentList $sargs -RedirectStandardInput C:\Users\zackm\empty.in -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -NoNewWindow
$sw = [Diagnostics.Stopwatch]::StartNew(); $ok = $false
while ($sw.Elapsed.TotalSeconds -lt 600) { Start-Sleep 3; if ($p.HasExited) { break }; try { if ((Invoke-WebRequest http://127.0.0.1:8099/health -TimeoutSec 3 -UseBasicParsing).StatusCode -eq 200) { $ok = $true; break } } catch {} }
if (-not $ok) { Log "$Tag NOSTART exited=$($p.HasExited)"; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; exit 1 }
Log ("server healthy after {0:N0}s" -f $sw.Elapsed.TotalSeconds)
$prompt = (Get-Content -Raw C:\Users\zackm\bench-xl.txt).Trim()
$done = 0
for ($t = 1; $t -le $Turns; $t++) {
  $body = @{prompt=$prompt; n_predict=128; temperature=0.0; seed=42; cache_prompt=$true; n_probs=10} | ConvertTo-Json -Compress
  $timeout = if ($t -eq 1) { 900 } else { 300 }
  try {
    $r = Invoke-RestMethod http://127.0.0.1:8099/completion -Method Post -ContentType 'application/json' -Body $body -TimeoutSec $timeout
  } catch { Log ("turn{0} HTTP_ERROR {1}" -f $t, $_.Exception.Message); break }
  $rawPath = "$outDir\turn-$Tag-$t.json"
  $r | ConvertTo-Json -Depth 12 | Set-Content -Path $rawPath -Encoding UTF8
  $h = [BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($r.content))).Replace('-','').Substring(0,10)
  $finite = $true; $nprob = 0
  if ($r.completion_probabilities) {
    foreach ($cp in $r.completion_probabilities) {
      foreach ($pr in $cp.probs) {
        $nprob++
        if ($null -eq $pr.logprob -or $null -eq $pr.prob) { $finite = $false }
        elseif ([double]::IsNaN([double]$pr.logprob) -or [double]::IsInfinity([double]$pr.logprob)) { $finite = $false }
      }
    }
  } else { $finite = $false }
  $tm = $r.timings
  $rec = [ordered]@{turn=$t; content_len=$r.content.Length; sha1_10=$h; logits_finite=$finite; n_prob_entries=$nprob;
    predicted_n=$tm.predicted_n; predicted_per_second=$tm.predicted_per_second; prompt_n=$tm.prompt_n; prompt_per_second=$tm.prompt_per_second;
    draft_n=$tm.draft_n; draft_n_accepted=$tm.draft_n_accepted; stop_type=$r.stop_type; truncated=$r.truncated}
  ($rec | ConvertTo-Json -Compress) | Add-Content -Path $summaryPath
  Log ("turn{0} pred_n={1} tg={2:N2} pp={3:N1} finite={4} hash={5} draft_n={6} draft_acc={7}" -f $t, $tm.predicted_n, $tm.predicted_per_second, $tm.prompt_per_second, $finite, $h, $tm.draft_n, $tm.draft_n_accepted)
  $done++
}
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Log "SMOKE_DONE tag=$Tag turns_ok=$done"
