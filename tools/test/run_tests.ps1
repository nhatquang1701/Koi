# On Windows this requires the repository's MSVC x64 environment. Either run it
# from a Visual Studio developer shell, let it auto-discover vcvars64.bat via
# vswhere.exe, or pass -EnvironmentScript pointing at a .cmd wrapper that calls
# vcvars64.bat and forwards its arguments. On Linux and macOS no wrapper is
# needed: the default GCC/Clang toolchain is used as-is.
#
# Examples:
#   .\tools\test\run_tests.ps1                                  # full Release suite, parallel
#   .\tools\test\run_tests.ps1 -Label unit                      # fast unit subset
#   .\tools\test\run_tests.ps1 -Filter koi_search_tests -NoBuild
#   .\tools\test\run_tests.ps1 -RepeatUntilPass 1               # disable transient retries
[CmdletBinding()]
param(
    [string]$BuildDirectory = "build/release",
    [string]$Configuration = "Release",
    [string[]]$Label = @(),
    [string[]]$ExcludeLabel = @(),
    [string]$Filter = "",
    [int]$Parallel = 0,
    # CTest retries a failed test until it passes this many attempts.  One
    # retry guards against transient OS/runtime crashes in the process tests
    # (for example the observed pwsh 7 TaskbarJumpList internal CLR error)
    # while a genuine assertion failure still fails every attempt.  Set 1 to
    # disable retries.
    [ValidateRange(1, 10)]
    [int]$RepeatUntilPass = 2,
    [string]$OutputDirectory = "",
    [switch]$NoBuild,
    [switch]$NoJUnit,
    [string]$CMakePath = "cmake",
    [string]$CTestPath = "ctest",
    [string]$EnvironmentScript = $env:KOI_MSVC_ENV
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

Import-Module (Join-Path $PSScriptRoot '../stability/EtaSupport.psm1') -Force

function Resolve-CommandPath {
    param([string]$Name)
    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $command) {
        throw "Required command '$Name' was not found on PATH."
    }
    return $command.Source
}

function Resolve-PsFullPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    return [System.IO.Path]::GetFullPath(
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
}

function Find-VisualStudioVcVars64 {
    $programFilesX86 = ${env:ProgramFiles(x86)}
    if ([string]::IsNullOrWhiteSpace($programFilesX86)) {
        return $null
    }
    $vswhere = Join-Path $programFilesX86 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        return $null
    }
    $installPath = (& $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath 2>$null | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($installPath)) {
        return $null
    }
    $vcvars = Join-Path $installPath.Trim() 'VC/Auxiliary/Build/vcvars64.bat'
    if (Test-Path -LiteralPath $vcvars -PathType Leaf) {
        return $vcvars
    }
    return $null
}

$cmake = if (-not $NoBuild) { Resolve-CommandPath $CMakePath } else { $null }
$ctest = Resolve-CommandPath $CTestPath

if ($Parallel -le 0) {
    $Parallel = [Math]::Max(1, [Environment]::ProcessorCount)
}

$isWindowsHost = $env:OS -eq 'Windows_NT'
$BuildDirectory = Resolve-PsFullPath $BuildDirectory

if (-not (Test-Path -LiteralPath $BuildDirectory -PathType Container)) {
    throw "Build directory '$BuildDirectory' does not exist or is not a directory. Configure the tree first (see tests/README.md)."
}

$runnerStartedUtc = [DateTime]::UtcNow
if (-not $NoBuild) {
    Write-Host "[1/3] build: $BuildDirectory ($Configuration)"
    if (-not $isWindowsHost) {
        & $cmake --build $BuildDirectory --config $Configuration --parallel $Parallel
    } elseif (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        & $cmake --build $BuildDirectory --config $Configuration --parallel $Parallel
    } elseif ($EnvironmentScript) {
        & $EnvironmentScript $cmake --build $BuildDirectory --config $Configuration --parallel $Parallel
    } else {
        $vcvars = Find-VisualStudioVcVars64
        if (-not $vcvars) {
            throw "cl.exe is not on PATH, Visual Studio x64 tools were not found via vswhere, and no -EnvironmentScript was provided."
        }
        $cmdLine = ('call "{0}" >nul && "{1}" --build "{2}" --config "{3}" --parallel {4}' -f `
            $vcvars, $cmake, $BuildDirectory, $Configuration, $Parallel)
        & cmd.exe /d /c $cmdLine
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE."
    }
} else {
    Write-Host "[1/3] build: skipped (-NoBuild)"
}

if (-not $OutputDirectory) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutputDirectory = Join-Path "artifacts/verification/test-suite-hardening" "run-$stamp"
}
$OutputDirectory = Resolve-PsFullPath $OutputDirectory
if (Test-Path -LiteralPath $OutputDirectory -PathType Leaf) {
    throw "Output directory '$OutputDirectory' points to an existing file."
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

$arguments = @("--test-dir", $BuildDirectory, "-C", $Configuration, "--progress", "--output-on-failure", "-j", "$Parallel")
if ($RepeatUntilPass -gt 1) {
    $arguments += @("--repeat", "until-pass:$RepeatUntilPass")
}
if ($Filter) {
    $arguments += @("-R", $Filter)
}
$includeLabels = @(
    $Label | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' }
)
if ($includeLabels.Count -eq 1) {
    $arguments += @("-L", $includeLabels[0])
} elseif ($includeLabels.Count -gt 1) {
    $arguments += @("-L", ("({0})" -f ($includeLabels -join "|")))
}
$excludeLabels = @(
    $ExcludeLabel | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' }
)
if ($excludeLabels.Count -eq 1) {
    $arguments += @("-LE", $excludeLabels[0])
} elseif ($excludeLabels.Count -gt 1) {
    $arguments += @("-LE", ("({0})" -f ($excludeLabels -join "|")))
}
$junitPath = Join-Path $OutputDirectory "ctest-junit.xml"
if (-not $NoJUnit) {
    $arguments += @("--output-junit", $junitPath)
}

$ctestStartedUtc = [DateTime]::UtcNow
$lastEtaReportUtc = $ctestStartedUtc
Write-Host "[2/3] ctest: $ctest $($arguments -join ' ')"
$previousErrorAction = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $ctest @arguments | ForEach-Object {
        $_
        if ($_ -match '^\s*(?<done>[0-9]+)/(?<total>[0-9]+)\s+Test\s+#') {
            $doneCount = [int]$Matches['done']
            $totalCount = [int]$Matches['total']
            $now = [DateTime]::UtcNow
            if ($doneCount -eq $totalCount -or (($now - $lastEtaReportUtc).TotalSeconds -ge 10.0)) {
                $lastEtaReportUtc = $now
                $ctestEta = Get-LinearEta -Completed $doneCount -Total $totalCount `
                    -ElapsedSeconds ($now - $ctestStartedUtc).TotalSeconds
                Write-Host ("[ctest {0}/{1}] elapsed {2} | eta {3}" -f `
                    $doneCount, $totalCount, $ctestEta.elapsed_text, $ctestEta.eta_text)
            }
        }
    }
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousErrorAction
}

$lastTestLog = Join-Path $BuildDirectory "Testing/Temporary/LastTest.log"
if (Test-Path -LiteralPath $lastTestLog) {
    Copy-Item -LiteralPath $lastTestLog -Destination (Join-Path $OutputDirectory "LastTest.log") -Force
}

$totalElapsedText = Format-DurationSeconds ([DateTime]::UtcNow - $runnerStartedUtc).TotalSeconds
Write-Host "[3/3] results: $OutputDirectory | elapsed $totalElapsedText"
if ($exitCode -ne 0) {
    throw "CTest failed with exit code $exitCode."
}
