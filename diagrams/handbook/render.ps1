# render a handbook page with headless chrome or edge.
#   pwsh diagrams/handbook/render.ps1 diagrams/handbook/ragpatch-2.1.html
# writes a pdf for print and a 2x png preview next to the html, then
# prints the page's own fit check. exits 3 when the page overflows,
# because the page clips overflow silently.
param([Parameter(Mandatory = $true)][string]$Html)

$ErrorActionPreference = "Stop"
$full = (Resolve-Path $Html).Path
$base = [IO.Path]::ChangeExtension($full, $null).TrimEnd(".")
$url = "file:///" + ($full -replace "\\", "/")

$candidates = @(@(
    $env:CHROME,
    "C:\Program Files\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { $_ -and (Test-Path $_) })
if (-not $candidates) { Write-Error "no chrome or edge found. set CHROME to the browser path"; exit 1 }
$browser = $candidates[0]

# a4 at 96 dpi. the time budget lets fonts and the fit script settle.
$flags = @("--headless=new", "--disable-gpu", "--allow-file-access-from-files",
    "--virtual-time-budget=4000", "--window-size=794,1123")

& $browser @flags --no-pdf-header-footer "--print-to-pdf=$base.pdf" $url 2>$null | Out-Null
& $browser @flags --hide-scrollbars --force-device-scale-factor=2 "--screenshot=$base.png" $url 2>$null | Out-Null
$dom = & $browser @flags --dump-dom $url 2>$null | Out-String
$fit = [regex]::Match($dom, 'data-fit="([^"]*)"').Groups[1].Value

Write-Output "pdf: $base.pdf"
Write-Output "png: $base.png"
Write-Output ("fit: " + ($(if ($fit) { $fit } else { "unknown" })))
if ($fit -like "OVERFLOW*") { Write-Error "page overflows. cut words or a table row, not type size"; exit 3 }
