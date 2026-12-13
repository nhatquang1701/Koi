# Repeats a labelled or name-filtered CTest subset to surface intermittent
# failures. CTest runs the subset once per repeat; the script reports every run
# and exits non-zero when any run fails.
#
# Examples:
#   .\tools\test\flake_probe.ps1 -TestRegex koi_search_tests -CaseFilter "short oracle b2b4 rook lift"
#   .\tools\test\flake_probe.ps1 -Label timing -Repeats 5
#   .\tools\test\flake_probe.ps1 -TestRegex "koi_engine_time_safety_process" -Repeats 3
[CmdletBinding()]
param(
    [string]$BuildDirectory = "build/release",
    [string]$Configuration = "Release",
    [string]$TestRegex = "",
    [string[]]$Label = @(),
    [string]$CaseFilter = "",
    [ValidateRange(1, 1000)]
    [int]$Repeats = 5,
    [string]$OutputDirectory = "",
    [string]$CTestPath = "ctest",
    [ValidateRange(1, 256)]
    [int]$Parallel = 1
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

Import-Module (Join-Path $PSScriptRoot '../stability/EtaSupport.psm1') -Force

function Resolve-PsFullPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    return [System.IO.Path]::GetFullPath(
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

$ctestCommand = Get-Command $CTestPath -ErrorAction SilentlyContinue
if (-not $ctestCommand) {
    throw "Required command '$CTestPath' was not found on PATH."
}
$ctest = $ctestCommand.Source
$includeLabels = @(
    $Label | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' }
)
if (-not $TestRegex -and $includeLabels.Count -eq 0) {
    throw "Provide -TestRegex and/or -Label to select the subset."
}
$BuildDirectory = Resolve-PsFullPath $BuildDirectory
if (-not (Test-Path -LiteralPath $BuildDirectory -PathType Container)) {
    throw "Build directory '$BuildDirectory' does not exist or is not a directory."
}

if (-not $OutputDirectory) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutputDirectory = Join-Path "artifacts/verification/test-suite-hardening" "flake-probe-$stamp"
}
$OutputDirectory = Resolve-PsFullPath $OutputDirectory
if (Test-Path -LiteralPath $OutputDirectory -PathType Leaf) {
    throw "Output directory '$OutputDirectory' points to an existing file."
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

$hadPreviousFilter = Test-Path Env:\KOI_TEST_FILTER
$previousFilter = $env:KOI_TEST_FILTER
if ($CaseFilter) {
    $env:KOI_TEST_FILTER = $CaseFilter
}

$failures = 0
$results = @()
$probeStartedUtc = [DateTime]::UtcNow
try {
    for ($run = 1; $run -le $Repeats; ++$run) {
        $arguments = @("--test-dir", $BuildDirectory, "-C", $Configuration, "--output-on-failure", "-j", "$Parallel")
        if ($TestRegex) {
            $arguments += @("-R", $TestRegex)
        }
        if ($includeLabels.Count -eq 1) {
            $arguments += @("-L", $includeLabels[0])
        } elseif ($includeLabels.Count -gt 1) {
            $arguments += @("-L", ("({0})" -f ($includeLabels -join "|")))
        }
        $logPath = Join-Path $OutputDirectory ("run-{0:D2}.log" -f $run)
        Write-Host (Format-StepProgress -Step $run -Total $Repeats -Label ("probe: {0}" -f ($arguments -join " ")) -StartedUtc $probeStartedUtc)
        $previousErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $capturedLines = [System.Collections.Generic.List[string]]::new()
            & $ctest @arguments 2>&1 | ForEach-Object {
                $line = $_.ToString()
                $capturedLines.Add($line)
                Write-Host $line
            }
            $code = $LASTEXITCODE
            $logText = if ($capturedLines.Count -eq 0) { '' } else { ($capturedLines -join "`n") + "`n" }
            [System.IO.File]::WriteAllText($logPath, $logText, $utf8NoBom)
        } finally {
            $ErrorActionPreference = $previousErrorAction
        }
        $status = if ($code -eq 0) { "pass" } else { "fail" }
        if ($code -ne 0) {
            ++$failures
        }
        $results += [pscustomobject]@{ Run = $run; Status = $status; ExitCode = $code }
        $probeEta = Get-LinearEta -Completed $run -Total $Repeats `
            -ElapsedSeconds ([DateTime]::UtcNow - $probeStartedUtc).TotalSeconds
        Write-Host ("probe {0}/{1}: {2} | elapsed {3} | eta {4}" -f $run, $Repeats, $status, $probeEta.elapsed_text, $probeEta.eta_text)
    }
} finally {
    if ($hadPreviousFilter) {
        $env:KOI_TEST_FILTER = $previousFilter
    } else {
        Remove-Item Env:\KOI_TEST_FILTER -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "flake probe summary ($OutputDirectory):"
$results | Format-Table -AutoSize | Out-String | Write-Host
if ($failures -gt 0) {
    throw "flake probe failed $failures of $Repeats runs."
}
Write-Host "flake probe: $Repeats/$Repeats runs passed."
