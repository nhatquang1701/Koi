param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath,
    [Parameter(Mandatory = $true)]
    [string]$Avx2EnginePath,
    [Parameter(Mandatory = $true)]
    [string]$Avx512EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$TimeoutMilliseconds = if ($env:KOI_UCI_TIMEOUT_MS) {
    [int]$env:KOI_UCI_TIMEOUT_MS
} else {
    15000
}

Import-Module ([System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '../../support/UciSession.psm1'))) -Force

# Every engine process the shared session module starts is tracked there so a
# failed assertion can never orphan a running koi.exe. The trap runs on
# any terminating error, kills the survivors, and then lets the error propagate.
trap {
    Stop-AllUciSessions
    break
}

function Invoke-EngineTranscript {
    <#
    .SYNOPSIS
        Runs one complete UCI transcript through an engine executable with an
        optional KOI_CPU_VARIANT value and returns its exit code, stdout lines,
        and stderr text.
    #>
    param(
        [Parameter(Mandatory = $true)]
        [string]$Executable,
        [string]$Variant = $null,
        [string]$Commands = "uci`nisready`nsetoption name Threads value 1`nisready`nposition startpos moves e2e4 e7e5 g1f3`ngo depth 3`nwait`nquit`n"
    )

    $previousVariant = $env:KOI_CPU_VARIANT
    if ($null -ne $Variant) {
        $env:KOI_CPU_VARIANT = $Variant
    } else {
        Remove-Item Env:\KOI_CPU_VARIANT -ErrorAction SilentlyContinue
    }
    try {
        $session = Start-UciSession -Executable $Executable
        $stdoutTask = $session.Process.StandardOutput.ReadToEndAsync()
        $session.Process.StandardInput.Write($Commands)
        $session.Process.StandardInput.Close()

        if (-not $session.Process.WaitForExit($TimeoutMilliseconds)) {
            Stop-TimedOutSession $session 'engine transcript did not exit within the timeout.'
        }

        return [pscustomobject]@{
            ExitCode = $session.Process.ExitCode
            Lines = @($stdoutTask.GetAwaiter().GetResult() -split "`r?`n" |
                Where-Object { $_.Length -ne 0 })
            Diagnostics = $session.StderrTask.GetAwaiter().GetResult()
        }
    } finally {
        if ($null -ne $previousVariant) {
            $env:KOI_CPU_VARIANT = $previousVariant
        } else {
            Remove-Item Env:\KOI_CPU_VARIANT -ErrorAction SilentlyContinue
        }
    }
}

function Assert-HealthyTranscript {
    param(
        [Parameter(Mandatory = $true)]
        $Result,
        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    if ($Result.ExitCode -ne 0) {
        throw "$Description exited with $($Result.ExitCode): $($Result.Diagnostics)"
    }
    if ($Result.Diagnostics.Length -ne 0) {
        throw "$Description wrote diagnostics for a valid transcript: $($Result.Diagnostics)"
    }
    if ($Result.Lines -notcontains 'uciok') {
        throw "$Description did not answer uciok."
    }
    if (-not ($Result.Lines | Where-Object { $_ -like 'bestmove *' })) {
        throw "$Description did not return a bestmove."
    }
}

function Assert-GatedOrHealthy {
    param(
        [Parameter(Mandatory = $true)]
        $Result,
        [Parameter(Mandatory = $true)]
        [string]$Description,
        [Parameter(Mandatory = $true)]
        [string]$Instruction
    )

    if ($Result.ExitCode -eq 0) {
        Assert-HealthyTranscript $Result $Description
        return
    }
    if ($Result.ExitCode -eq 3 -and $Result.Diagnostics -match $Instruction) {
        return
    }
    throw "$Description failed unexpectedly: exit $($Result.ExitCode): $($Result.Diagnostics)"
}

function Get-DeterministicSearchSignature {
    param([Parameter(Mandatory = $true)]$Result)
    $best = @($Result.Lines | Where-Object { $_ -like 'bestmove *' }) | Select-Object -Last 1
    $depth3 = @($Result.Lines | Where-Object { $_ -match '^info depth 3 .* nodes (\d+)' }) | Select-Object -Last 1
    $nodes = if ($depth3 -and $depth3 -match 'nodes (\d+)') { $Matches[1] } else { '' }
    $score = if ($depth3 -and $depth3 -match 'score (cp -?\d+|mate -?\d+)') { $Matches[1] } else { '' }
    return [pscustomobject]@{
        Bestmove = $best
        Nodes = $nodes
        Score = $score
    }
}

function Assert-VariantSearchParity {
    param(
        [Parameter(Mandatory = $true)]$Baseline,
        [Parameter(Mandatory = $true)]$Candidate,
        [Parameter(Mandatory = $true)][string]$Label
    )
    if ($Baseline.Bestmove -cne $Candidate.Bestmove -or
        $Baseline.Nodes -cne $Candidate.Nodes -or
        $Baseline.Score -cne $Candidate.Score) {
        throw "$Label diverged from generic Threads=1 depth-3 search: generic=($($Baseline.Bestmove), nodes=$($Baseline.Nodes), score=$($Baseline.Score)) vs $Label=($($Candidate.Bestmove), nodes=$($Candidate.Nodes), score=$($Candidate.Score))"
    }
}

# The default startup path must stay a clean UCI engine: on a capable host the
# selector silently re-execs the best sibling, and on an old host it runs the
# baseline build in-process. Either way stdout/stderr stay protocol-clean.
Write-TestProgress 1 8 'automatic CPU variant selector'
$automatic = Invoke-EngineTranscript -Executable $EnginePath
Assert-HealthyTranscript $automatic 'koi.exe (automatic)'

# The explicit baseline override must run the generic build on any x64 CPU.
Write-TestProgress 2 8 'explicit KOI_CPU_VARIANT=generic'
$generic = Invoke-EngineTranscript -Executable $EnginePath -Variant 'generic'
Assert-HealthyTranscript $generic 'koi.exe (KOI_CPU_VARIANT=generic)'
$genericSig = Get-DeterministicSearchSignature $generic
Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $automatic) 'koi.exe (automatic)'

# An unknown value and mixed-case AUTO both fall back cleanly to automatic mode.
Write-TestProgress 3 8 'unknown and mixed-case KOI_CPU_VARIANT fallback'
$unknown = Invoke-EngineTranscript -Executable $EnginePath -Variant 'bogus'
Assert-HealthyTranscript $unknown 'koi.exe (unknown KOI_CPU_VARIANT)'
Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $unknown) 'koi.exe (unknown)'
$mixedAuto = Invoke-EngineTranscript -Executable $EnginePath -Variant ' AUTO '
Assert-HealthyTranscript $mixedAuto 'koi.exe (KOI_CPU_VARIANT= AUTO )'
Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $mixedAuto) 'koi.exe (AUTO)'

# The direct AVX2 binary is healthy on an AVX2 host and must gate itself with a
# clear message (exit 3) on anything older, never crash with an illegal opcode.
Write-TestProgress 4 8 'direct koi-avx2 executable'
$avx2 = Invoke-EngineTranscript -Executable $Avx2EnginePath
$hostSupportsAvx2 = $avx2.ExitCode -eq 0
Assert-GatedOrHealthy $avx2 'koi-avx2.exe' 'AVX2'
if ($hostSupportsAvx2) {
    Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $avx2) 'koi-avx2.exe'
}

# A forced AVX2 selection goes through the selector, so the child's exit code
# and diagnostics must be forwarded unchanged.
Write-TestProgress 5 8 'forced KOI_CPU_VARIANT=avx2'
$forcedAvx2 = Invoke-EngineTranscript -Executable $EnginePath -Variant 'avx2'
if ($hostSupportsAvx2) {
    Assert-HealthyTranscript $forcedAvx2 'koi.exe (KOI_CPU_VARIANT=avx2)'
    Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $forcedAvx2) 'koi.exe (forced avx2)'
} else {
    Assert-GatedOrHealthy $forcedAvx2 'koi.exe (KOI_CPU_VARIANT=avx2)' 'AVX2'
}

# The direct AVX-512 binary is healthy on an AVX-512 host and gates itself on
# every other CPU; this test host has AVX2 only, so both outcomes are accepted
# as long as the binary never crashes.
Write-TestProgress 6 8 'direct koi-avx512 executable'
$avx512 = Invoke-EngineTranscript -Executable $Avx512EnginePath
Assert-GatedOrHealthy $avx512 'koi-avx512.exe' 'AVX-512'
if ($avx512.ExitCode -eq 0) {
    Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $avx512) 'koi-avx512.exe'
}

# Forcing the AVX-512 sibling through the selector must forward its behavior.
Write-TestProgress 7 8 'forced KOI_CPU_VARIANT=avx512'
$forcedAvx512 = Invoke-EngineTranscript -Executable $EnginePath -Variant 'avx512'
Assert-GatedOrHealthy $forcedAvx512 'koi.exe (KOI_CPU_VARIANT=avx512)' 'AVX-512'
if ($forcedAvx512.ExitCode -eq 0) {
    Assert-VariantSearchParity $genericSig (Get-DeterministicSearchSignature $forcedAvx512) 'koi.exe (forced avx512)'
}

Write-TestProgress 8 8 'verified ISA parity across runnable variants'
