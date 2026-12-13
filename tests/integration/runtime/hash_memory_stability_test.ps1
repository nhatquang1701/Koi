[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$soakScript = Join-Path $repositoryRoot 'tools/stability/hash_memory_soak.ps1'

# A per-run scratch directory keeps this test independent of any other soak run
# and removes the previous "newest manifest wins" race under parallel CTest.
# It must stay under the repository artifact directory because the soak script
# enforces that policy; the GUID suffix is what makes parallel runs safe.
$outputDirectory = Join-Path $repositoryRoot ('artifacts/stability/hash-memory-' + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

try {
    Write-Output '[1/2] run hash_memory_soak.ps1 smoke'
    & $soakScript -EnginePath $EnginePath -HashValues '1,2' -Cycles 1 -OutputDirectory $outputDirectory
    if (-not $?) {
        throw 'Hash memory stability smoke failed'
    }

    $manifest = Get-ChildItem -LiteralPath $outputDirectory -Filter 'manifest.json' -Recurse -File |
        Sort-Object LastWriteTimeUtc | Select-Object -Last 1
    if ($null -eq $manifest) {
        throw 'Hash memory stability smoke did not produce a manifest'
    }

    Write-Output '[2/2] verify hash memory manifest and telemetry records'
    $report = Get-Content -LiteralPath $manifest.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($report.status -cne 'pass' -or @($report.failures).Count -ne 0) {
        throw "Hash memory soak manifest reported failure status '$($report.status)'."
    }
    $records = @($report.records)
    if ($records.Count -ne 2) {
        throw "Expected 2 hash memory records for HashValues='1,2' Cycles=1, got $($records.Count)."
    }
    $requestedMb = @($records | ForEach-Object { [int]$_.hash_requested_mb } | Sort-Object)
    if (($requestedMb -join ',') -cne '1,2') {
        throw "Expected requested hash records for 1,2 MB; got $($requestedMb -join ',')."
    }
    foreach ($record in $records) {
        if ($record.exit_code -ne 0 -or $record.bestmove_count -ne 2) {
            throw "Hash memory record failed for requested hash $($record.hash_requested_mb) MB (exit=$($record.exit_code), bestmoves=$($record.bestmove_count))"
        }
        if ($record.hash_effective_mb -lt 1 -or $record.hash_effective_mb -gt $record.hash_requested_mb) {
            throw "Hash memory record has invalid effective hash for requested hash $($record.hash_requested_mb) MB"
        }
        if ($record.peak_working_set_bytes -le 0 -or $record.peak_commit_bytes -le 0) {
            throw "Hash memory record has incomplete memory telemetry for requested hash $($record.hash_requested_mb) MB"
        }
        if (-not (Test-Path -LiteralPath $record.diagnostics -PathType Leaf)) {
            throw "Hash memory record is missing diagnostics for requested hash $($record.hash_requested_mb) MB"
        }
        $diagText = Get-Content -LiteralPath $record.diagnostics -Raw -Encoding UTF8
        if ([string]::IsNullOrWhiteSpace($diagText) -or $diagText -match 'AddressSanitizer|Assertion failed') {
            throw "Hash memory diagnostics for $($record.hash_requested_mb) MB are empty or contain error markers."
        }
    }
} finally {
    if (Test-Path -LiteralPath $outputDirectory) {
        Remove-Item -LiteralPath $outputDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
