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
