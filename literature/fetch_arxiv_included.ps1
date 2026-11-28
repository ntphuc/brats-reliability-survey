# Download arXiv PDFs for included-but-missing papers (need_manual_included.csv).
# Uses the catalog's arxiv id or an arXiv DOI (10.48550/arXiv.<id>). Verifies the %PDF header.
param([string]$List = "need_manual_included.csv", [string]$Catalog = "catalog.csv", [int]$SleepSec = 4)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$cat = @{}
Import-Csv $Catalog | ForEach-Object { $cat[$_.file] = $_ }
$ok = 0; $skip = 0; $fail = 0; $noid = 0
foreach ($r in Import-Csv $List) {
    $dst = Join-Path "pdfs" $r.file
    if (Test-Path $dst) { $skip++; continue }
    $c = $cat[$r.file]
    $id = $null
    if ($c -and $c.arxiv) { $id = $c.arxiv.Trim() }
    elseif ($r.doi -match '10\.48550/arxiv\.(.+)$') { $id = $Matches[1] }
    if (-not $id) { $noid++; continue }
    $url = "https://arxiv.org/pdf/$id"
    try {
        Invoke-WebRequest -Uri $url -OutFile "$dst.part" -UseBasicParsing -UserAgent "literature-survey-script/1.0" -TimeoutSec 90
        $b = [IO.File]::ReadAllBytes("$dst.part")
        if ($b.Length -gt 4 -and [Text.Encoding]::ASCII.GetString($b, 0, 4) -eq "%PDF") {
            Move-Item "$dst.part" $dst -Force; $ok++; Write-Host "OK   $($r.file)"
        } else { Remove-Item "$dst.part"; $fail++; Write-Host "BAD  $($r.file)" }
    } catch { if (Test-Path "$dst.part") { Remove-Item "$dst.part" }; $fail++; Write-Host "FAIL $($r.file): $($_.Exception.Message)" }
    Start-Sleep -Seconds $SleepSec
}
Write-Host "downloaded=$ok already=$skip failed=$fail no_arxiv_id=$noid"
