<#
.SYNOPSIS
  Second-pass full-text retrieval for priority records still missing a PDF after harvest.ps1.
    1) Europe PMC (by DOI)  -> open-access PMC PDF
    2) arXiv API (by title) -> preprint PDF (title must match)
  Then writes:
    catalog.csv            (status updated: epmc / arxiv2 / manual / missing)
    need_manual.csv        (all priority records still missing)
    need_manual_top.csv    (top -Top records ranked by relevance: fetch these first via the library)
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File literature\rescue.ps1
#>
param([string]$Dir = $PSScriptRoot, [int]$Top = 200, [int]$Limit = 0)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$UA = 'Mozilla/5.0 (literature-harvester; academic survey)'
$PdfDir = Join-Path $Dir 'pdfs'
$LogFile = Join-Path $Dir 'harvest.log'
function Log($m) { $line = "[$(Get-Date -Format 'HH:mm:ss')] [rescue] $m"; Write-Host $line; Add-Content -Path $LogFile -Value $line -Encoding UTF8 }
function Norm([string]$s) { if (-not $s) { return '' }; return (($s.ToLowerInvariant()) -replace '[^a-z0-9]', '') }
function TitleMatch([string]$a, [string]$b) {
    $x = Norm $a; $y = Norm $b
    if ($x.Length -lt 15 -or $y.Length -lt 15) { return ($x -eq $y) }
    $k = [Math]::Min(40, [Math]::Min($x.Length, $y.Length))
    return ($x.Substring(0, $k) -eq $y.Substring(0, $k))
}
$Stop = @('a', 'an', 'the', 'of', 'for', 'and', 'or', 'in', 'on', 'with', 'to', 'by', 'via', 'from', 'using', 'based', 'its', 'at', 'as', 'into')
function Tokens([string]$s) {
    return @(("$s".ToLowerInvariant() -replace '[^a-z0-9 ]', ' ') -split '\s+' | Where-Object { $_ -and ($Stop -notcontains $_) })
}
function Jaccard([string]$a, [string]$b) {
    $x = @(Tokens $a | Select-Object -Unique); $y = @(Tokens $b | Select-Object -Unique)
    if ($x.Count -eq 0 -or $y.Count -eq 0) { return 0 }
    $inter = @($x | Where-Object { $y -contains $_ }).Count
    return $inter / [double](@($x + $y | Select-Object -Unique).Count)
}
function Test-Pdf([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $false }
    if ((Get-Item -LiteralPath $path).Length -lt 20000) { return $false }
    $fs = [IO.File]::OpenRead($path)
    try { $b = New-Object byte[] 5; [void]$fs.Read($b, 0, 5) } finally { $fs.Close() }
    return ([Text.Encoding]::ASCII.GetString($b) -eq '%PDF-')
}
function Get-Pdf([string]$url, [string]$dest) {
    $tmp = "$dest.part"
    try {
        Invoke-WebRequest -Uri $url -OutFile $tmp -UserAgent $UA -TimeoutSec 120 -MaximumRedirection 10 -UseBasicParsing | Out-Null
        if (Test-Pdf $tmp) { Move-Item -Force -LiteralPath $tmp -Destination $dest; return $true }
    } catch { }
    if (Test-Path -LiteralPath $tmp) { Remove-Item -Force -LiteralPath $tmp }
    return $false
}
function Get-Text([string]$url) {
    for ($i = 1; $i -le 4; $i++) {
        try {
            $r = Invoke-WebRequest -Uri $url -UserAgent $UA -TimeoutSec 60 -UseBasicParsing
            $ms = New-Object IO.MemoryStream; $r.RawContentStream.Position = 0; $r.RawContentStream.CopyTo($ms)
            return [Text.Encoding]::UTF8.GetString($ms.ToArray())
        } catch { Start-Sleep -Seconds (5 * $i) }
    }
    return $null
}

$catalogPath = Join-Path $Dir 'catalog.csv'
$cat = Import-Csv $catalogPath
$miss = @($cat | Where-Object { $_.priority -eq 'yes' -and $_.status -eq 'missing' })
if ($Limit -gt 0) { $miss = @($miss | Select-Object -First $Limit) }
Log "priority records missing a PDF: $($miss.Count)"

$i = 0; $gotE = 0; $gotA = 0
foreach ($r in $miss) {
    $i++
    $dest = Join-Path $PdfDir $r.file
    if (Test-Pdf $dest) { $r.status = 'manual'; continue }

    # 1) Europe PMC by DOI
    if ($r.doi) {
        $q = [uri]::EscapeDataString("DOI:`"$($r.doi)`"")
        $txt = Get-Text "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=$q&format=json&resultType=lite"
        if ($txt -and $txt -match '"pmcid"\s*:\s*"(PMC\d+)"' ) {
            $pmc = $matches[1]   # lite results carry no OA flag: just try the PMC renderers
            if (Get-Pdf "https://europepmc.org/articles/$pmc`?pdf=render" $dest) { $r.status = 'epmc'; $gotE++; continue }
            if (Get-Pdf "https://pmc.ncbi.nlm.nih.gov/articles/$pmc/pdf/" $dest) { $r.status = 'epmc'; $gotE++; continue }
        }
        Start-Sleep -Milliseconds 300
    }

    # 2) arXiv by title
    $t = ("$($r.title)" -replace '[^A-Za-z0-9 ]', ' ' -replace '\s+', ' ').Trim()
    if ($t.Length -ge 15) {
        $sig = @(Tokens $t | Where-Object { $_.Length -gt 3 } | Select-Object -First 6)
        $words = 'ti:' + ($sig -join ' AND ti:')
        $url = "http://export.arxiv.org/api/query?search_query=$([uri]::EscapeDataString($words))&max_results=5"
        $xml = Get-Text $url
        Start-Sleep -Seconds 3   # arXiv API policy
        $last = Norm ((("$($r.first_author)").Trim() -split '\s+')[-1])
        if ($xml) {
            $entries = [regex]::Matches($xml, '<entry>([\s\S]*?)</entry>')
            foreach ($e in $entries) {
                $body = $e.Groups[1].Value
                $et = [regex]::Match($body, '<title>([\s\S]*?)</title>').Groups[1].Value -replace '\s+', ' '
                $eid = [regex]::Match($body, '<id>https?://arxiv\.org/abs/([^<]+?)(v\d+)?</id>').Groups[1].Value
                $fa = Norm ((([regex]::Match($body, '<name>([^<]+)</name>').Groups[1].Value).Trim() -split '\s+')[-1])
                $jac = Jaccard $r.title $et
                $ok = ($jac -ge 0.8) -or ($jac -ge 0.5 -and $last -and $fa -eq $last)
                if ($eid -and $ok) {
                    if (Get-Pdf "https://arxiv.org/pdf/$eid" $dest) { $r.status = 'arxiv2'; $r.arxiv = $eid; $gotA++ }
                    Start-Sleep -Seconds 3
                    break
                }
            }
        }
    }
    if ($i % 25 -eq 0) { Log "  $i / $($miss.Count)   epmc=$gotE arxiv=$gotA" }
}

# Detect manually added files for all records.
foreach ($r in $cat) { if ($r.status -in '', 'missing' -and (Test-Pdf (Join-Path $PdfDir $r.file))) { $r.status = 'manual' } }
$cat | Export-Csv -Path $catalogPath -NoTypeInformation -Encoding UTF8

# Relevance ranking for the manual list.
$axisTitle = 'uncertaint|calibrat|robust|shift|generali|missing modalit|incomplete|quality|failure|out-of-distribution|conformal|inter-?rater|label noise|annotat|adversarial|trustworth|reliab|bayesian|ensemble|evidential'
$left = @($cat | Where-Object { $_.priority -eq 'yes' -and $_.status -eq 'missing' } | ForEach-Object {
    $s = 0
    if ($_.foundational -eq 'yes') { $s += 100 }
    if ("$($_.title)" -match $axisTitle) { $s += 30 }
    $s += 5 * @("$($_.axes)" -split ';' | Where-Object { $_ }).Count
    $s += [Math]::Min(30, [Math]::Log10([double]([int]$_.cited_by + 1)) * 12)
    if ([int]$_.year -ge 2022) { $s += 10 }
    $_ | Add-Member -NotePropertyName score -NotePropertyValue ([Math]::Round($s, 1)) -PassThru
} | Sort-Object score -Descending)
$cols = 'score', 'file', 'title', 'year', 'first_author', 'venue', 'doi', 'cited_by'
$left | Select-Object $cols | Export-Csv -Path (Join-Path $Dir 'need_manual.csv') -NoTypeInformation -Encoding UTF8
$left | Select-Object -First $Top | Select-Object $cols | Export-Csv -Path (Join-Path $Dir 'need_manual_top.csv') -NoTypeInformation -Encoding UTF8

$pr = @($cat | Where-Object priority -eq 'yes')
Log "=== RESCUE SUMMARY ==="
Log "  new via Europe PMC  $gotE"
Log "  new via arXiv title $gotA"
Log "  priority with PDF   $(@($pr | Where-Object { $_.status -ne 'missing' }).Count) / $($pr.Count)"
Log "  still missing       $($left.Count)  (top $Top -> need_manual_top.csv)"
