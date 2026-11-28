<#
.SYNOPSIS
  Literature harvester for the brain-tumor MRI segmentation reliability survey.

  1) Topic search: 9 reliability topics x brain-tumour segmentation (title+abstract), 2015-now.
  2) Foundational papers looked up by exact title.
  3) catalog.csv : every record with abstract (input for PRISMA title/abstract screening).
  4) Full text  : open-access PDFs of PRIORITY records -> pdfs/ (arXiv first, then OA URL),
                  validated by the %PDF header. Missing ones -> need_manual.csv
                  (download via university library, save under the name in column `file`).

  Sources:
    -Source s2       (default) Semantic Scholar Graph API, no key needed (optional key: $env:S2_API_KEY)
    -Source openalex OpenAlex; needs $env:OPENALEX_API_KEY (free key; keyless budget is ~100 calls/day)

  Re-runnable: valid PDFs are kept; manually added PDFs are detected and marked "manual".

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File literature\harvest.ps1
  powershell -ExecutionPolicy Bypass -File literature\harvest.ps1 -NoDownload
  powershell -ExecutionPolicy Bypass -File literature\harvest.ps1 -DownloadAll
#>
param(
    [ValidateSet('s2', 'openalex')][string]$Source = 's2',
    [string]$OutDir = $PSScriptRoot,
    [int]$PerQuery = 3000,
    [int]$FromYear = 2015,
    [switch]$NoDownload,
    [switch]$DownloadAll
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$UA = 'Mozilla/5.0 (literature-harvester; academic survey)'
$PdfDir = Join-Path $OutDir 'pdfs'
New-Item -ItemType Directory -Force -Path $PdfDir | Out-Null
$LogFile = Join-Path $OutDir 'harvest.log'
function Log($m) { $line = "[$(Get-Date -Format 'HH:mm:ss')] $m"; Write-Host $line; Add-Content -Path $LogFile -Value $line -Encoding UTF8 }

# ----------------------------------------------------------------------------
# Topics (two syntaxes: OpenAlex boolean / Semantic Scholar bulk: + AND, | OR)
# ----------------------------------------------------------------------------
$BrainTerms = @('"brain tumor"', '"brain tumour"', '"brain tumors"', 'glioma', 'glioblastoma', 'BraTS')
$Topics = [ordered]@{
    uq          = @('uncertainty', 'Bayesian', '"Monte Carlo dropout"', 'ensemble', 'evidential')
    calibration = @('calibration', 'calibrated', 'miscalibration', 'overconfidence')
    robustness  = @('robustness', '"domain shift"', '"distribution shift"', '"dataset shift"', '"domain generalization"', '"domain generalisation"', '"scanner variability"', '"image corruption"', '"motion artifact"', '"motion artefact"')
    missing_mod = @('"missing modality"', '"missing modalities"', '"incomplete modalities"', '"incomplete multimodal"', '"absent modalities"')
    qc_ood      = @('"quality control"', '"failure detection"', '"quality assessment"', '"out-of-distribution"', '"error detection"', '"segmentation quality"')
    conformal   = @('conformal')
    annotation  = @('"inter-rater"', 'interrater', '"inter-observer"', '"label noise"', '"noisy labels"', '"multiple annotators"', '"annotation variability"')
    adversarial = @('adversarial')
    trust       = @('trustworthy', 'trustworthiness', 'reliability', '"uncertainty-aware"', '"safe deployment"')
}
$AxisRegex = [ordered]@{
    uq          = 'uncertaint|bayesian|monte carlo dropout|mc dropout|ensemble|evidential'
    calibration = 'calibrat|overconfiden'
    robustness  = 'robustness|domain shift|distribution shift|dataset shift|domain generali|scanner variab|corruption|motion artifact|motion artefact'
    missing_mod = 'missing modalit|incomplete (multi)?modal|absent modalit'
    qc_ood      = 'quality control|failure detection|quality assessment|out-of-distribution|\bood\b|error detection|segmentation quality'
    conformal   = 'conformal'
    annotation  = 'inter-?rater|inter-?observer|label noise|noisy label|multiple annotators|annotat\w* variab'
    adversarial = 'adversarial'
    trust       = 'trustworth|reliabilit|uncertainty-aware|safe deployment'
}

$Foundational = @(
    'U-Net: Convolutional Networks for Biomedical Image Segmentation',
    '3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation',
    'nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation',
    '3D MRI brain tumor segmentation using autoencoder regularization',
    'UNETR: Transformers for 3D Medical Image Segmentation',
    'Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images',
    'MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation',
    'Segment Anything',
    'Segment anything in medical images',
    'The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)',
    'Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features',
    'Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge',
    'The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification',
    'The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient Population (BraTS-Africa)',
    'The Brain Tumor Segmentation (BraTS) Challenge 2023: Focus on Pediatrics (CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs)',
    'The ASNR-MICCAI Brain Tumor Segmentation (BraTS) Challenge 2023: Intracranial Meningioma',
    'On Calibration of Modern Neural Networks',
    'Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning',
    'What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?',
    'Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles',
    'Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation with convolutional neural networks',
    'Evidential Deep Learning to Quantify Classification Uncertainty',
    'A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification',
    'Conformal Risk Control',
    'Assessing Reliability and Challenges of Uncertainty Estimations for Medical Image Segmentation',
    'Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation',
    'QU-BraTS: MICCAI BraTS 2020 Challenge on Quantifying Uncertainty in Brain Tumor Segmentation - Analysis of Ranking Scores and Benchmarking Results',
    'Metrics reloaded: recommendations for image analysis validation',
    'Understanding metric-related pitfalls in image analysis validation',
    'A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification',
    'A Probabilistic U-Net for Segmentation of Ambiguous Images',
    'PHiSeg: Capturing Uncertainty in Medical Image Segmentation',
    'ValUES: A Framework for Systematic Validation of Uncertainty Estimation in Semantic Segmentation',
    'HeMIS: Hetero-Modal Image Segmentation',
    'mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation',
    'Calibrating Deep Neural Networks using Focal Loss',
    'The Devil is in the Margin: Margin-based Label Smoothing for Network Calibration',
    'Automated quality control in image segmentation: application to the UK Biobank cardiovascular magnetic resonance imaging study',
    'Benchmarking Neural Network Robustness to Common Corruptions and Perturbations',
    'Can You Trust Your Model''s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift',
    'TorchIO: a Python library for efficient loading, preprocessing, augmentation and patch-based sampling of medical images in deep learning',
    'The PRISMA 2020 statement: an updated guideline for reporting systematic reviews',
    'MONAI: An open-source framework for deep learning in healthcare',
    'Bayesian QuickNAT: Model uncertainty in deep whole-brain segmentation for structure-wise quality control',
    'Exploring uncertainty measures in deep networks for multiple sclerosis lesion detection and segmentation'
)

# ----------------------------------------------------------------------------
# HTTP + JSON (case-sensitive parser: OpenAlex abstracts contain keys "The"/"the")
# ----------------------------------------------------------------------------
Add-Type -AssemblyName System.Web.Extensions
$Json = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$Json.MaxJsonLength = [int]::MaxValue
$Json.RecursionLimit = 1000

function Invoke-Json([string]$Url, [hashtable]$Headers = @{}) {
    for ($i = 1; $i -le 8; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -UserAgent $UA -TimeoutSec 90 -UseBasicParsing -Headers $Headers
            $ms = New-Object IO.MemoryStream
            $resp.RawContentStream.Position = 0
            $resp.RawContentStream.CopyTo($ms)
            $txt = [Text.Encoding]::UTF8.GetString($ms.ToArray())
            return $Json.DeserializeObject($txt.Substring($txt.IndexOf('{')))
        }
        catch {
            $code = $null
            if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
            if ($code -eq 404) { return $null }
            if ($code -eq 401 -or $code -eq 403) { throw "HTTP $code (quota/auth) for $Url" }
            $wait = [Math]::Min(90, 5 * [Math]::Pow(2, $i - 1))
            Log "  retry $i (HTTP $code) in ${wait}s : $($_.Exception.Message)"
            Start-Sleep -Seconds $wait
        }
    }
    throw "Request failed: $Url"
}

function Norm([string]$s) { if (-not $s) { return '' }; return (($s.ToLowerInvariant()) -replace '[^a-z0-9]', '') }
function Safe([string]$s, [int]$max) {
    if (-not $s) { return 'x' }
    $n = $s.Normalize([Text.NormalizationForm]::FormD) -replace '\p{Mn}', ''
    $n = ($n -replace '[^A-Za-z0-9]+', '-').Trim('-')
    if ($n.Length -gt $max) { $n = $n.Substring(0, $max).Trim('-') }
    if (-not $n) { return 'x' }
    return $n
}
function TitleMatch([string]$a, [string]$b) {
    $x = Norm $a; $y = Norm $b
    if (-not $x -or -not $y) { return $false }
    $k = [Math]::Min(30, [Math]::Min($x.Length, $y.Length))
    return ($x.Substring(0, $k) -eq $y.Substring(0, $k))
}

# ----------------------------------------------------------------------------
# Record store (dedup by DOI, then normalised title)
# ----------------------------------------------------------------------------
$Records = New-Object System.Collections.ArrayList
$ByKey = @{}

function Add-Record([hashtable]$f, [string]$tag, [bool]$foundational) {
    $keys = @()
    if ($f.doi) { $keys += 'doi:' + $f.doi.ToLowerInvariant() }
    $nt = Norm $f.title
    if ($nt) { $keys += 't:' + $nt }
    foreach ($k in $keys) {
        if ($ByKey.ContainsKey($k)) {
            $r = $ByKey[$k]
            if ($r.queries -notmatch "(^|;)$([regex]::Escape($tag))(;|$)") { $r.queries = ($r.queries + ';' + $tag).Trim(';') }
            if ($foundational) { $r.foundational = 'yes' }
            if (-not $r.arxiv -and $f.arxiv) { $r.arxiv = $f.arxiv }
            if (-not $r.pdf_url -and $f.pdf_url) { $r.pdf_url = $f.pdf_url }
            return
        }
    }
    $text = ("$($f.title) $($f.abstract)").ToLowerInvariant()
    $axes = @(); foreach ($k in $AxisRegex.Keys) { if ($text -match $AxisRegex[$k]) { $axes += $k } }
    $lastName = ("$($f.first_author)".Trim() -split '\s+')[-1]
    $titleWords = (("$($f.title)" -replace '[^A-Za-z0-9 ]', ' ') -split '\s+' | Where-Object { $_.Length -gt 3 } | Select-Object -First 3) -join '-'
    $file = "{0}_{1}_{2}.pdf" -f $f.year, (Safe $lastName 20), (Safe $titleWords 40)
    $r = [pscustomobject]@{
        file = $file; title = $f.title; year = $f.year; first_author = $f.first_author; venue = $f.venue
        type = $f.type; cited_by = $f.cited_by; doi = $f.doi; source_id = $f.source_id; arxiv = $f.arxiv
        pdf_url = $f.pdf_url; axes = ($axes -join ';'); queries = $tag
        foundational = $(if ($foundational) { 'yes' } else { '' }); priority = ''; status = ''; abstract = $f.abstract
    }
    [void]$Records.Add($r)
    foreach ($k in $keys) { $ByKey[$k] = $r }
}

# ---- Semantic Scholar ---------------------------------------------------------
$S2 = 'https://api.semanticscholar.org/graph/v1'
$S2Fields = 'title,year,venue,citationCount,externalIds,openAccessPdf,authors,abstract,publicationTypes'
$S2Headers = @{}; if ($env:S2_API_KEY) { $S2Headers['x-api-key'] = $env:S2_API_KEY }
function From-S2($p) {
    $ext = $p.externalIds; $doi = ''; $arxiv = ''
    if ($ext) { if ($ext.ContainsKey('DOI') -and $ext['DOI']) { $doi = $ext['DOI'] }; if ($ext.ContainsKey('ArXiv') -and $ext['ArXiv']) { $arxiv = $ext['ArXiv'] } }
    $pdf = ''; if ($p.openAccessPdf -and $p.openAccessPdf.url) { $pdf = $p.openAccessPdf.url }
    $first = ''; if ($p.authors -and @($p.authors).Count -gt 0) { $first = @($p.authors)[0].name }
    return @{ title = $p.title; year = $p.year; venue = $p.venue; cited_by = $p.citationCount; doi = $doi; arxiv = $arxiv
        pdf_url = $pdf; first_author = $first; type = (@($p.publicationTypes) -join ';'); abstract = $p.abstract; source_id = 'S2:' + $p.paperId }
}
function Search-S2([string]$tag, [string[]]$terms) {
    $q = '(' + ($BrainTerms -join ' | ') + ') + segmentation + (' + ($terms -join ' | ') + ')'
    $token = $null; $n = 0; $total = $null
    do {
        $url = "$S2/paper/search/bulk?query=$([uri]::EscapeDataString($q))&year=$FromYear-&fields=$S2Fields"
        if ($token) { $url += "&token=$([uri]::EscapeDataString($token))" }
        $res = Invoke-Json $url $S2Headers
        if ($null -eq $total) { $total = $res.total }
        foreach ($p in @($res.data)) { if ($n -ge $PerQuery) { break }; Add-Record (From-S2 $p) $tag $false; $n++ }
        $token = $res.token
        Start-Sleep -Seconds 1
    } while ($token -and $n -lt $PerQuery)
    return @($total, $n)
}
function Find-S2([string]$title) {
    $url = "$S2/paper/search/match?query=$([uri]::EscapeDataString($title))&fields=$S2Fields"
    $res = Invoke-Json $url $S2Headers
    Start-Sleep -Seconds $(if ($env:S2_API_KEY) { 1 } else { 4 })
    if ($res -and $res.data -and @($res.data).Count -gt 0) { return @($res.data)[0] }
    return $null
}

# ---- OpenAlex -----------------------------------------------------------------
$OA = 'https://api.openalex.org/works'
$OASelect = 'id,doi,title,publication_year,type,cited_by_count,authorships,primary_location,best_oa_location,locations,abstract_inverted_index'
$OAKey = ''; if ($env:OPENALEX_API_KEY) { $OAKey = "&api_key=$($env:OPENALEX_API_KEY)" }
function From-OA($w) {
    $pos = @{}
    if ($w.abstract_inverted_index) { foreach ($k in $w.abstract_inverted_index.Keys) { foreach ($i in $w.abstract_inverted_index[$k]) { $pos[[int]$i] = $k } } }
    $abs = ($pos.Keys | Sort-Object | ForEach-Object { $pos[$_] }) -join ' '
    $first = ''; if ($w.authorships -and @($w.authorships).Count -gt 0) { $first = @($w.authorships)[0].author.display_name }
    $venue = ''; if ($w.primary_location -and $w.primary_location.source) { $venue = $w.primary_location.source.display_name }
    $pdf = ''; if ($w.best_oa_location -and $w.best_oa_location.pdf_url) { $pdf = $w.best_oa_location.pdf_url }
    $arxiv = ''
    foreach ($l in @($w.locations)) {
        if (-not $l) { continue }
        if ("$($l.landing_page_url) $($l.pdf_url)" -match 'arxiv\.org/(abs|pdf)/(\d{4}\.\d{4,5})') { $arxiv = $matches[2] }
        if (-not $pdf -and $l.pdf_url) { $pdf = $l.pdf_url }
    }
    $doi = "$($w.doi)" -replace '^https://doi.org/', ''
    if (-not $arxiv -and $doi -match '10\.48550/arxiv\.(\d{4}\.\d{4,5})') { $arxiv = $matches[1] }
    return @{ title = $w.title; year = $w.publication_year; venue = $venue; cited_by = $w.cited_by_count; doi = $doi; arxiv = $arxiv
        pdf_url = $pdf; first_author = $first; type = $w.type; abstract = $abs; source_id = $w.id }
}
function Search-OA([string]$tag, [string[]]$terms) {
    $q = '(' + ($BrainTerms -join ' OR ') + ') AND segmentation AND (' + ($terms -join ' OR ') + ')'
    $filter = "title_and_abstract.search:$q,from_publication_date:$FromYear-01-01"
    $cursor = '*'; $n = 0; $total = $null
    while ($cursor -and $n -lt $PerQuery) {
        $res = Invoke-Json "$OA`?filter=$([uri]::EscapeDataString($filter))&select=$OASelect&per-page=200&cursor=$([uri]::EscapeDataString($cursor))$OAKey"
        if ($null -eq $total) { $total = $res.meta.count }
        foreach ($w in @($res.results)) { if ($n -ge $PerQuery) { break }; Add-Record (From-OA $w) $tag $false; $n++ }
        $cursor = $res.meta.next_cursor
        if (@($res.results).Count -eq 0) { break }
    }
    return @($total, $n)
}
function Find-OA([string]$title) {
    $clean = ($title -replace '[^A-Za-z0-9\- ]', ' ' -replace '\s+', ' ').Trim()
    $res = Invoke-Json "$OA`?filter=$([uri]::EscapeDataString("title.search:$clean"))&select=$OASelect&per-page=5&sort=cited_by_count:desc$OAKey"
    foreach ($w in @($res.results)) { if (TitleMatch $title $w.title) { return $w } }
    return $null
}

# ----------------------------------------------------------------------------
# 1) Topic queries
# ----------------------------------------------------------------------------
Log "=== Source=$Source  topic queries (from $FromYear, max $PerQuery each) ==="
foreach ($t in $Topics.Keys) {
    try {
        if ($Source -eq 's2') { $tn = Search-S2 $t $Topics[$t] } else { $tn = Search-OA $t $Topics[$t] }
    } catch { Log "  [err] topic $t : $($_.Exception.Message)"; $tn = @('ERR', 0) }
    Log ("  {0,-12} hits={1,6}  taken={2,5}  catalog={3}" -f $t, $tn[0], $tn[1], $Records.Count)
}

# ----------------------------------------------------------------------------
# 2) Foundational papers
# ----------------------------------------------------------------------------
Log "=== Foundational papers ==="
$notFound = @()
foreach ($title in $Foundational) {
    $hit = $null
    try {
        if ($Source -eq 's2') {
            $p = Find-S2 $title
            if ($p -and (TitleMatch $title $p.title)) { $hit = From-S2 $p }
        } else {
            $w = Find-OA $title
            if ($w) { $hit = From-OA $w }
        }
    } catch { Log "  [err]  $($_.Exception.Message)" }
    if ($hit) { Add-Record $hit 'foundational' $true; Log "  [ok]   $title" }
    else { $notFound += $title; Log "  [MISS] $title" }
}

# ----------------------------------------------------------------------------
# 3) Priority (= full text fetched now). Rest stays in catalog.csv for screening.
#    foundational
#    OR title(brain) AND title(reliability axis)
#    OR title(brain) AND abstract(axis) AND (cited_by >= 30 OR year >= 2024)
# ----------------------------------------------------------------------------
$brainRx = 'brain tumo|glioma|glioblastoma|brats|brain lesion'
$axisAny = ($AxisRegex.Values -join '|')
foreach ($r in $Records) {
    $t = "$($r.title)".ToLowerInvariant()
    $brainT = $t -match $brainRx
    if ($r.foundational -eq 'yes' -or ($brainT -and ($t -match $axisAny)) -or
        ($brainT -and $r.axes -and ([int]$r.cited_by -ge 30 -or [int]$r.year -ge 2024))) { $r.priority = 'yes' }
}

# ----------------------------------------------------------------------------
# 4) Full-text download
# ----------------------------------------------------------------------------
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

$todo = @($Records | Where-Object { $DownloadAll -or $_.priority -eq 'yes' })
Log "=== Full-text: $($todo.Count) target records (catalog $($Records.Count)) ==="
$i = 0
foreach ($r in $todo) {
    $i++
    $dest = Join-Path $PdfDir $r.file
    if (Test-Pdf $dest) { $r.status = 'have'; continue }
    if ($NoDownload) { $r.status = 'missing'; continue }
    $ok = $false
    if ($r.arxiv) {
        $ok = Get-Pdf "https://arxiv.org/pdf/$($r.arxiv)" $dest
        Start-Sleep -Seconds 3   # arXiv rate policy
        if ($ok) { $r.status = 'arxiv' }
    }
    if (-not $ok -and $r.pdf_url) { $ok = Get-Pdf $r.pdf_url $dest; if ($ok) { $r.status = 'oa' } }
    if (-not $ok) { $r.status = 'missing' }
    if ($i % 25 -eq 0) { Log "  progress $i / $($todo.Count)" }
}
foreach ($r in $Records) {
    if ((-not $r.status -or $r.status -eq 'missing') -and (Test-Pdf (Join-Path $PdfDir $r.file))) { $r.status = 'manual' }
}

# ----------------------------------------------------------------------------
# 5) Outputs
# ----------------------------------------------------------------------------
$all = $Records | Sort-Object @{e = { $_.priority -eq 'yes' }; Descending = $true }, @{e = { [int]$_.cited_by }; Descending = $true }
$all | Export-Csv -Path (Join-Path $OutDir 'catalog.csv') -NoTypeInformation -Encoding UTF8
$all | Where-Object { $_.priority -eq 'yes' -and $_.status -eq 'missing' } |
    Select-Object file, title, year, first_author, venue, doi, cited_by |
    Export-Csv -Path (Join-Path $OutDir 'need_manual.csv') -NoTypeInformation -Encoding UTF8
$notFound | Set-Content -Path (Join-Path $OutDir 'foundational_not_found.txt') -Encoding UTF8

$pr = @($all | Where-Object { $_.priority -eq 'yes' })
Log "=== SUMMARY ==="
Log "  catalog_total       $($Records.Count)"
Log "  priority            $($pr.Count)"
Log "  pdf via arXiv       $(@($pr | Where-Object status -eq 'arxiv').Count)"
Log "  pdf via OA URL      $(@($pr | Where-Object status -eq 'oa').Count)"
Log "  pdf already/manual  $(@($pr | Where-Object { $_.status -in 'have', 'manual' }).Count)"
Log "  need_manual         $(@($pr | Where-Object status -eq 'missing').Count)"
Log "  foundational_miss   $($notFound.Count)"
foreach ($k in $AxisRegex.Keys) { Log ("  axis {0,-12} {1}" -f $k, @($pr | Where-Object { $_.axes -match $k }).Count) }
