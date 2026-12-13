[CmdletBinding()]
param(
    [string]$EnginePath = '',
    [ValidateNotNullOrEmpty()]
    [string]$HashValues = '512,2048,3072,4096',
    [ValidateRange(1, 100)]
    [int]$Cycles = 1,
    [string]$NnuePath = '',
    [switch]$Hce,
    [string]$OutputDirectory = ''
)

$binarySuffix = if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' }
if ([string]::IsNullOrWhiteSpace($EnginePath)) {
    $EnginePath = Join-Path (Join-Path $PSScriptRoot '../../build/release') "koi$binarySuffix"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $PSScriptRoot '../../artifacts/stability/hash-memory'
}

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Import-Module (Join-Path $PSScriptRoot 'EtaSupport.psm1') -Force

function Resolve-PsFullPath([string]$Path) {
    return [System.IO.Path]::GetFullPath(
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
}

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$resolvedEnginePath = Resolve-PsFullPath $EnginePath
$resolvedOutputDirectory = Resolve-PsFullPath $OutputDirectory
$parsedHashList = [System.Collections.Generic.List[int]]::new()
foreach ($token in @($HashValues -split '[,;\s]+' | Where-Object { $_ -ne '' })) {
    [int]$parsedHash = 0
    if (-not [int]::TryParse($token, [System.Globalization.NumberStyles]::Integer, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$parsedHash)) {
        throw "HashValues contains a non-integer entry: $token"
    }
    $parsedHashList.Add($parsedHash)
}
$parsedHashValues = @($parsedHashList)
if ($parsedHashValues.Count -lt 1) {
    throw 'HashValues must contain at least one integer megabyte value.'
}
foreach ($hashValue in $parsedHashValues) {
    if ($hashValue -lt 1 -or $hashValue -gt 4096) {
        throw "Hash value is outside the public UCI range: $hashValue"
    }
}
$artifactRoot = [System.IO.Path]::GetFullPath((Join-Path $repositoryRoot 'artifacts'))
$artifactPrefix = $artifactRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

if ($Hce -and -not [string]::IsNullOrWhiteSpace($NnuePath)) {
    throw 'Specify either -NnuePath or -Hce, not both.'
}
$resolvedNnuePath = ''
if (-not [string]::IsNullOrWhiteSpace($NnuePath)) {
    $resolvedNnuePath = Resolve-PsFullPath $NnuePath
    if (-not (Test-Path -LiteralPath $resolvedNnuePath -PathType Leaf)) {
        throw "NNUE network was not found: $resolvedNnuePath"
    }
}
if (-not (Test-Path -LiteralPath $resolvedEnginePath -PathType Leaf)) {
    throw "Engine executable was not found: $resolvedEnginePath"
}
if (-not $resolvedOutputDirectory.StartsWith($artifactPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Hash soak output must remain under the repository artifacts directory: $resolvedOutputDirectory"
}
if (Test-Path -LiteralPath $resolvedOutputDirectory -PathType Leaf) {
    throw "Hash soak output directory points to an existing file: $resolvedOutputDirectory"
}

$runDirectory = Join-Path $resolvedOutputDirectory (((Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss-fff')) + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null

function Invoke-HashProbe {
    param(
        [string]$Path,
        [int]$HashMegabytes,
        [int]$Cycle,
        [string]$Directory
    )

    $stdoutPath = Join-Path $Directory 'stdout.log'
    $stderrPath = Join-Path $Directory 'stderr.log'
    $debugPath = Join-Path $Directory 'koi-debug.jsonl'
    $start = Get-Date
    $processInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $processInfo.FileName = $Path
    $processInfo.UseShellExecute = $false
    $processInfo.CreateNoWindow = $true
    $processInfo.RedirectStandardInput = $true
    $processInfo.RedirectStandardOutput = $true
    $processInfo.RedirectStandardError = $true
    if ($null -ne $processInfo.PSObject.Properties['StandardInputEncoding']) {
        $processInfo.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
    }
    $processInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $processInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    if ($Hce) {
        $processInfo.EnvironmentVariables['KOI_EVALUATOR'] = 'hce'
        $processInfo.EnvironmentVariables['KOI_NNUE_AUTODETECT'] = '0'
        $processInfo.EnvironmentVariables.Remove('KOI_NNUE_PATH')
    } elseif (-not [string]::IsNullOrWhiteSpace($resolvedNnuePath)) {
        $processInfo.EnvironmentVariables['KOI_NNUE_PATH'] = $resolvedNnuePath
        $processInfo.EnvironmentVariables.Remove('KOI_EVALUATOR')
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $processInfo
    $writer = $null
    try {
        $previousInputEncoding = $null
        if ($null -eq $processInfo.PSObject.Properties['StandardInputEncoding']) {
            try {
                $currentInputEncoding = [Console]::InputEncoding
                if ($null -ne $currentInputEncoding -and $currentInputEncoding.GetPreamble().Length -gt 0) {
                    $previousInputEncoding = $currentInputEncoding
                    [Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
                }
            } catch {
                $previousInputEncoding = $null
            }
        }
        try {
            if (-not $process.Start()) {
                throw "Unable to start engine for Hash=$HashMegabytes cycle=$Cycle"
            }
        } finally {
            if ($null -ne $previousInputEncoding) {
                try { [Console]::InputEncoding = $previousInputEncoding } catch { }
            }
        }

        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $writer = $process.StandardInput
        function Get-MemorySample {
            param([System.Diagnostics.Process]$ObservedProcess)

            try {
                $ObservedProcess.Refresh()
                return [pscustomobject]@{
                    working_set = $ObservedProcess.WorkingSet64
                    commit = $ObservedProcess.PrivateMemorySize64
                }
            } catch [System.InvalidOperationException] {
                # The process may exit between Refresh and property access. The
                # caller retains the peak counters collected before exit.
                return [pscustomobject]@{ working_set = 0; commit = 0 }
            }
        }

        @(
            'uci'
            "setoption name DebugFile value $debugPath"
            'setoption name Debug value true'
            "setoption name Hash value $HashMegabytes"
            'isready'
            'position startpos'
            'go depth 1'
            'wait'
            'ucinewgame'
            'position startpos'
            'go depth 1'
            'wait'
        ) | ForEach-Object { $writer.WriteLine($_) }
        $writer.Flush()

        [Int64]$peakWorkingSet = 0
        [Int64]$peakCommitBytes = 0
        for ($sampleIndex = 0; $sampleIndex -lt 4; ++$sampleIndex) {
            $sample = Get-MemorySample -ObservedProcess $process
            $peakWorkingSet = [Math]::Max($peakWorkingSet, $sample.working_set)
            $peakCommitBytes = [Math]::Max($peakCommitBytes, $sample.commit)
            Start-Sleep -Milliseconds 50
        }

        $writer.WriteLine('quit')
        $writer.Close()
        $writer = $null
        $shutdownDeadline = [DateTime]::UtcNow.AddSeconds(30)
        while (-not $process.WaitForExit(100)) {
            if ([DateTime]::UtcNow -ge $shutdownDeadline) {
                if ($env:OS -eq 'Windows_NT') {
                    & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
                }
                if (-not $process.HasExited) {
                    try { $process.Kill($true) } catch {
                        try { $process.Kill() } catch {}
                    }
                }
                $null = $process.WaitForExit(2000)
                throw "Engine hung shutting down for Hash=$HashMegabytes cycle=$Cycle"
            }
            $sample = Get-MemorySample -ObservedProcess $process
            $peakWorkingSet = [Math]::Max($peakWorkingSet, $sample.working_set)
            $peakCommitBytes = [Math]::Max($peakCommitBytes, $sample.commit)
        }
        $sample = Get-MemorySample -ObservedProcess $process
        $peakWorkingSet = [Math]::Max($peakWorkingSet, $sample.working_set)
        $peakCommitBytes = [Math]::Max($peakCommitBytes, $sample.commit)
        try {
            $peakWorkingSet = [Math]::Max($peakWorkingSet, $process.PeakWorkingSet64)
            $peakCommitBytes = [Math]::Max($peakCommitBytes, $process.PeakPagedMemorySize64)
        } catch [System.InvalidOperationException] {
            # The process handle may no longer expose peak counters. A zero value
            # is still rejected by the integration test as incomplete telemetry.
        }
        $process.WaitForExit()
        $exitCode = $process.ExitCode

        $stdout = $stdoutTask.GetAwaiter().GetResult()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::WriteAllText($stdoutPath, $stdout, $utf8NoBom)
        [System.IO.File]::WriteAllText($stderrPath, $stderr, $utf8NoBom)
    } finally {
        if ($null -ne $writer) {
            try { $writer.Dispose() } catch {}
        }
        if ($null -ne $process) {
            try {
                if (-not $process.HasExited) {
                    if ($env:OS -eq 'Windows_NT') {
                        & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
                    }
                    try { $process.Kill($true) } catch {
                        try { $process.Kill() } catch {}
                    }
                    $null = $process.WaitForExit(2000)
                }
            } catch {
            }
            $process.Dispose()
        }
    }

    $resizeEvent = $null
    if (Test-Path -LiteralPath $debugPath -PathType Leaf) {
        foreach ($line in [System.IO.File]::ReadLines($debugPath, [System.Text.Encoding]::UTF8)) {
            try {
                $event = $line | ConvertFrom-Json
                if ($event.event -eq 'hash_resize') {
                    $resizeEvent = $event
                }
            } catch {
                # Preserve the raw diagnostic file even if an individual line is incomplete.
            }
        }
    }

    $effectiveHash = if ($null -ne $resizeEvent) {
        [int]$resizeEvent.effective_mb
    } else {
        $HashMegabytes
    }
    $resizeStatus = if ($null -ne $resizeEvent) { [string]$resizeEvent.status } else { 'unobserved' }
    $resizeReason = if ($null -ne $resizeEvent) { [string]$resizeEvent.reason } else { 'unobserved' }
    $bestmoveCount = @($stdout -split "`r?`n" | Where-Object { $_ -like 'bestmove *' }).Count
    [pscustomobject]@{
        hash_requested_mb = $HashMegabytes
        hash_effective_mb = $effectiveHash
        hash_status = $resizeStatus
        hash_reason = $resizeReason
        cycle = $Cycle
        exit_code = $exitCode
        duration_ms = [int]((Get-Date) - $start).TotalMilliseconds
        peak_working_set_bytes = $peakWorkingSet
        peak_commit_bytes = $peakCommitBytes
        bestmove_count = $bestmoveCount
        stdout = $stdoutPath
        stderr = $stderrPath
        diagnostics = $debugPath
    }
}

$records = [System.Collections.Generic.List[object]]::new()
$failures = [System.Collections.Generic.List[string]]::new()
$totalProbes = $parsedHashValues.Count * $Cycles
$probeIndex = 0
$soakStartedUtc = [DateTime]::UtcNow
foreach ($hash in $parsedHashValues) {
    for ($cycle = 1; $cycle -le $Cycles; ++$cycle) {
        ++$probeIndex
        $caseDirectory = Join-Path $runDirectory ("hash-{0:D4}-cycle-{1:D2}" -f $hash, $cycle)
        New-Item -ItemType Directory -Path $caseDirectory -Force | Out-Null
        try {
            $record = Invoke-HashProbe -Path $resolvedEnginePath -HashMegabytes $hash -Cycle $cycle -Directory $caseDirectory
            $records.Add($record)
            if ($record.exit_code -ne 0 -or $record.bestmove_count -lt 2) {
                $failures.Add("Hash=$hash cycle=$cycle exit=$($record.exit_code) bestmoves=$($record.bestmove_count)")
            }
        } catch {
            $failures.Add("Hash=$hash cycle=$cycle exception=$($_.Exception.Message)")
        }
        Write-Host (Format-StepProgress -Step $probeIndex -Total $totalProbes `
            -Label "Hash=${hash}MB cycle=$cycle" -StartedUtc $soakStartedUtc -StepCompleted)
    }
}

$sha256 = [System.Security.Cryptography.SHA256]::Create()
try {
    $engineStream = [System.IO.File]::OpenRead($resolvedEnginePath)
    try {
        $engineSha256 = ([System.BitConverter]::ToString($sha256.ComputeHash($engineStream)) -replace '-', '').ToUpperInvariant()
    } finally {
        $engineStream.Dispose()
    }
} finally {
    $sha256.Dispose()
}

$manifest = [ordered]@{
    schema = 'koi-hash-memory-soak-v1'
    generated_utc = (Get-Date).ToUniversalTime().ToString('o')
    repository_root = $repositoryRoot
    engine_path = $resolvedEnginePath
    engine_sha256 = $engineSha256
    evaluator = if ($Hce) { 'hce' } elseif (-not [string]::IsNullOrWhiteSpace($resolvedNnuePath)) { 'nnue' } else { 'default' }
    hash_values_mb = @($parsedHashValues)
    cycles = $Cycles
    records = @($records)
    failures = @($failures)
    status = if ($failures.Count -eq 0) { 'pass' } else { 'fail' }
}
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$manifestPath = Join-Path $runDirectory 'manifest.json'
$manifestJson = ($manifest | ConvertTo-Json -Depth 8) + "`n"
$manifestStage = "$manifestPath.tmp.$PID.$([guid]::NewGuid().ToString('N'))"
try {
    [System.IO.File]::WriteAllText($manifestStage, $manifestJson, $utf8NoBom)
    Move-Item -LiteralPath $manifestStage -Destination $manifestPath -Force
} finally {
    if (Test-Path -LiteralPath $manifestStage -PathType Leaf) {
        Remove-Item -LiteralPath $manifestStage -Force -ErrorAction SilentlyContinue
    }
}
Write-Output ($manifest | ConvertTo-Json -Depth 8)
if ($failures.Count -ne 0) {
    exit 1
}
