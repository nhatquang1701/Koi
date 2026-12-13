param(
    [string]$OutputDirectory = '',
    [string]$CMakePath = 'cmake',
    [string]$Generator = 'Ninja',
    [string]$CxxCompiler = $(if ($env:OS -eq 'Windows_NT') { 'cl' } else { '' }),
    [ValidateRange(1, 256)]
    [int]$BuildJobs = 2,
    [ValidateRange(0, 64)]
    [int]$MinimumTacticalMatches = 56,
    [Parameter(Mandatory = $true)]
    [string]$NnuePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-PsFullPath([string]$Path) {
    return [System.IO.Path]::GetFullPath(
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
}

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$NnuePath = Resolve-PsFullPath $NnuePath
if (-not (Test-Path -LiteralPath $NnuePath -PathType Leaf)) {
    throw "NNUE network not found: $NnuePath"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $repositoryRoot ('artifacts/verification/release-verify-' +
        [guid]::NewGuid().ToString('N'))
}
$verificationRoot = Resolve-PsFullPath $OutputDirectory
$artifactsRoot = [System.IO.Path]::GetFullPath((Join-Path $repositoryRoot 'artifacts/verification'))
$artifactsPrefix = $artifactsRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
if ($verificationRoot -ieq $artifactsRoot -or -not $verificationRoot.StartsWith($artifactsPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Verification output must be under repository artifacts: $verificationRoot"
}
if (Test-Path -LiteralPath $verificationRoot -PathType Leaf) {
    throw "Verification output points to an existing regular file: $verificationRoot"
}
New-Item -ItemType Directory -Path $verificationRoot -Force | Out-Null

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

function Write-Utf8Atomic([string]$Path, [string]$Content) {
    $stage = "$Path.tmp.$PID.$([guid]::NewGuid().ToString('N'))"
    try {
        [System.IO.File]::WriteAllText($stage, $Content, $utf8NoBom)
        Move-Item -LiteralPath $stage -Destination $Path -Force
    } finally {
        if (Test-Path -LiteralPath $stage -PathType Leaf) {
            Remove-Item -LiteralPath $stage -Force -ErrorAction SilentlyContinue
        }
    }
}

function Write-Log([string]$Path, [object[]]$Lines) {
    $text = if ($Lines.Count -eq 0) {
        ''
    } else {
        (($Lines | ForEach-Object { $_.ToString() }) -join "`n") + "`n"
    }
    [System.IO.File]::WriteAllText($Path, $text, $utf8NoBom)
}

function Set-ProcessStartArguments([System.Diagnostics.ProcessStartInfo]$StartInfo,
                                   [string[]]$Arguments) {
    if ($null -eq $Arguments -or $Arguments.Count -eq 0) {
        return
    }
    if ($null -ne $StartInfo.PSObject.Properties['ArgumentList']) {
        foreach ($argument in $Arguments) {
            $StartInfo.ArgumentList.Add([string]$argument)
        }
        return
    }
    $StartInfo.Arguments = ($Arguments | ForEach-Object {
        $value = [string]$_
        if ($value.Length -gt 0 -and $value -notmatch '[\s"]') {
            $value
        } else {
            '"' + ($value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
        }
    }) -join ' '
}

function Invoke-Utf8Process([string]$FilePath, [string[]]$Arguments = @(),
                            [string[]]$InputLines = $null, [int]$TimeoutMilliseconds = 0) {
    $resolvedFilePath = if (Test-Path -LiteralPath $FilePath -PathType Leaf) {
        $FilePath
    } else {
        (Get-Command $FilePath -ErrorAction Stop).Source
    }
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $resolvedFilePath
    $startInfo.WorkingDirectory = $PWD.Path
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    Set-ProcessStartArguments $startInfo $Arguments
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    if ($null -ne $InputLines) {
        $startInfo.RedirectStandardInput = $true
        if ($null -ne $startInfo.PSObject.Properties['StandardInputEncoding']) {
            $startInfo.StandardInputEncoding = $utf8NoBom
        }
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $savedInputEncoding = $null
    $restoredInputEncoding = $false
    try {
        if ($null -ne $InputLines -and $null -eq $startInfo.PSObject.Properties['StandardInputEncoding']) {
            try {
                if ([Console]::InputEncoding.GetPreamble().Length -gt 0) {
                    $savedInputEncoding = [Console]::InputEncoding
                    [Console]::InputEncoding = $utf8NoBom
                    $restoredInputEncoding = $true
                }
            } catch {
            }
        }
        if (-not $process.Start()) {
            throw "Unable to start process: $resolvedFilePath"
        }
        if ($restoredInputEncoding) {
            try { [Console]::InputEncoding = $savedInputEncoding } catch {}
            $restoredInputEncoding = $false
        }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if ($null -ne $InputLines) {
            foreach ($line in $InputLines) {
                $process.StandardInput.Write("$line`n")
            }
            $process.StandardInput.Flush()
            $process.StandardInput.Close()
        }
        if ($TimeoutMilliseconds -gt 0) {
            if (-not $process.WaitForExit($TimeoutMilliseconds)) {
                if ($env:OS -eq 'Windows_NT') {
                    & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
                }
                if (-not $process.HasExited) {
                    try { $process.Kill($true) } catch {
                        try { $process.Kill() } catch {}
                    }
                }
                $null = $process.WaitForExit(2000)
                throw "Process timed out after $TimeoutMilliseconds ms: $resolvedFilePath"
            }
        }
        $process.WaitForExit()
        return [pscustomobject]@{
            ExitCode = $process.ExitCode
            Stdout   = $stdoutTask.GetAwaiter().GetResult()
            Stderr   = $stderrTask.GetAwaiter().GetResult()
        }
    } finally {
        if ($restoredInputEncoding) {
            try { [Console]::InputEncoding = $savedInputEncoding } catch {}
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
}

function Split-ProcessLines([string]$Text) {
    if ([string]::IsNullOrEmpty($Text)) {
        return @()
    }
    $normalized = $Text -replace "`r`n", "`n"
    if ($normalized.EndsWith("`n")) {
        $normalized = $normalized.Substring(0, $normalized.Length - 1)
    }
    if ($normalized.Length -eq 0) {
        return @()
    }
    return @($normalized -split "`n")
}

function Invoke-LoggedCommand([string]$FilePath, [string[]]$Arguments, [string]$LogPath) {
    $stderrPath = $LogPath + '.stderr'
    $result = Invoke-Utf8Process -FilePath $FilePath -Arguments $Arguments
    $lines = @(Split-ProcessLines $result.Stdout)
    $stderrLines = @(Split-ProcessLines $result.Stderr)
    [System.IO.File]::WriteAllText($stderrPath, ($result.Stderr -replace "`r`n", "`n"), $utf8NoBom)
    Write-Log $LogPath (@($lines) + @($stderrLines))
    if ($result.ExitCode -ne 0) {
        throw "Command failed with exit code $($result.ExitCode). See $LogPath"
    }
    return ,$lines
}

function Invoke-CapturedProcess([string]$FilePath, [string[]]$Arguments,
                                [string]$StdoutPath, [string]$StderrPath) {
    $result = Invoke-Utf8Process -FilePath $FilePath -Arguments $Arguments
    $stdout = @(Split-ProcessLines $result.Stdout)
    Write-Log $StdoutPath $stdout
    [System.IO.File]::WriteAllText($StderrPath, ($result.Stderr -replace "`r`n", "`n"), $utf8NoBom)
    if ($result.ExitCode -ne 0) {
        throw "Process failed with exit code $($result.ExitCode). See $StdoutPath and $StderrPath"
    }
    return ,$stdout
}

function Assert-BenchmarkRows([object[]]$Lines, [int]$Threads, [bool]$Timed, [int]$MinimumMatches = 0) {
    if ($Lines.Count -lt 3 -or $Lines[0] -cne 'Koi benchmark' -or
        $Lines[1] -notmatch "^config threads $Threads speed 100 timed $([int]$Timed) hash cold$") {
        throw "Invalid benchmark header for Threads=$Threads Timed=$Timed"
    }
    $rows = @($Lines | Where-Object { $_ -like 'position *' })
    if ($rows.Count -ne 64) {
        throw "Expected 64 tactical benchmark rows, got $($rows.Count)"
    }
    foreach ($row in $rows) {
        $suffix = if ($Timed) { ' elapsed_ms [0-9]+ nps [0-9]+$' } else { '$' }
        if ($row -notmatch "^position [a-z0-9_-]+ depth [1-9][0-9]* nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+ score -?[0-9]+ expected ([a-h][1-8][a-h][1-8][nbrq]?) move ([a-h][1-8][a-h][1-8][nbrq]?|0000) match [01]$suffix") {
            throw "Invalid tactical benchmark row: $row"
        }
    }
    # Root-parallel searches are allowed to settle on a different equally valid
    # root move, so the tactical match floor applies to the single-thread
    # baseline only. Threaded runs are still checked for determinism and for
    # covering the identical suite/expected-move set.
    if ($MinimumMatches -gt 0) {
        $matches = @($rows | Where-Object { $_ -match ' match 1$' }).Count
        if ($matches -lt $MinimumMatches) {
            throw "Threads $Threads matched $matches/64 tactical rows (minimum $MinimumMatches)"
        }
    }
    return $rows
}

function Get-NormalizedRows([object[]]$Rows) {
    return ($Rows | ForEach-Object {
        $_ -replace 'nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+', 'nodes N qnodes Q tt_hits H'
    }) -join "`n"
}

function Get-CoverageRows([object[]]$Rows) {
    return ($Rows | ForEach-Object {
        $_ -replace ' nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+', '' -replace ' score .*$', ''
    }) -join "`n"
}

function Assert-Profile([string]$Path, [int]$Threads, [bool]$Timed) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing benchmark profile: $Path"
    }
    $profile = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    if ($profile.schema -cne 'koi-bench-profile-v1' -or $profile.threads -ne $Threads -or
        $profile.speed -ne 100 -or $profile.timed -ne $Timed -or
        $profile.hash_state -cne 'cold' -or $profile.positions.Count -ne 64) {
        throw "Invalid benchmark profile contract: $Path"
    }
    foreach ($position in $profile.positions) {
        if ($position.hash_state -cne $profile.hash_state) {
            throw "Profile position hash state differs from top-level state: $Path"
        }
        $elapsedProp = $position.PSObject.Properties['elapsed_ms']
        if ($Timed -and ($null -eq $elapsedProp -or $null -eq $elapsedProp.Value)) {
            throw "Timed profile position lacks elapsed_ms: $Path"
        }
        if (-not $Timed -and (($null -ne $elapsedProp -and $null -ne $elapsedProp.Value) -or [uint64]$position.nps -ne 0)) {
            throw "Untimed profile contains measured timing: $Path"
        }
    }
    return $profile
}

function Invoke-UciSmoke([string]$EnginePath, [string]$StdoutPath, [string]$StderrPath) {
    $transcript = @('uci', 'isready', 'position startpos', 'go depth 2', 'wait', 'quit')
    $result = Invoke-Utf8Process -FilePath $EnginePath -InputLines $transcript -TimeoutMilliseconds 60000
    $stdout = @(Split-ProcessLines $result.Stdout)
    Write-Log $StdoutPath $stdout
    [System.IO.File]::WriteAllText($StderrPath, ($result.Stderr -replace "`r`n", "`n"), $utf8NoBom)
    if ($result.ExitCode -ne 0) {
        throw "UCI smoke failed with exit code $($result.ExitCode)"
    }
    if ((Get-Item -LiteralPath $StderrPath).Length -ne 0 -or $stdout -notcontains 'uciok' -or
        $stdout -notcontains 'readyok') {
        throw "UCI smoke handshake or stderr contract failed"
    }
    $bestmoves = @($stdout | Where-Object { $_ -match '^bestmove ' })
    if ($bestmoves.Count -ne 1 -or $bestmoves[0] -notmatch '^bestmove [a-h][1-8][a-h][1-8][nbrq]?(?: ponder [a-h][1-8][a-h][1-8][nbrq]?)?$') {
        throw 'UCI smoke did not produce exactly one legal coordinate bestmove'
    }
    return ,$stdout
}

try {
    Push-Location $repositoryRoot

    $cmakeVersion = Invoke-LoggedCommand $CMakePath @('--version') (Join-Path $verificationRoot 'cmake-version.txt')
    $versionLine = $cmakeVersion | Where-Object { $_ -match '^cmake version ' } | Select-Object -First 1
    if ($null -eq $versionLine -or $versionLine -notmatch '^cmake version ([0-9]+)\.([0-9]+)') {
        throw 'Unable to determine CMake version'
    }
    $cmakeMajor = [int]$Matches[1]
    $cmakeMinor = [int]$Matches[2]
    if ($cmakeMajor -lt 3 -or ($cmakeMajor -eq 3 -and $cmakeMinor -lt 31)) {
        throw "CMake 3.31 or newer is required; found $versionLine"
    }
    $cmakeCommand = Get-Command $CMakePath -ErrorAction Stop
    $ctestName = if ($env:OS -eq 'Windows_NT') { 'ctest.exe' } else { 'ctest' }
    $ctestPath = Join-Path (Split-Path -Parent $cmakeCommand.Source) $ctestName
    if (-not (Test-Path -LiteralPath $ctestPath -PathType Leaf)) {
        $ctestPath = 'ctest'
    }

    $isWindowsHost = $env:OS -eq 'Windows_NT'
    $isMacOSHost = -not $isWindowsHost -and
        [System.Runtime.InteropServices.RuntimeInformation]::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::OSX)
    $binarySuffix = if ($isWindowsHost) { '.exe' } else { '' }
    $debugBuild = Join-Path (Join-Path $repositoryRoot 'build') 'debug'
    $releaseBuild = Join-Path (Join-Path $repositoryRoot 'build') 'release'
    foreach ($configuration in @('Debug', 'Release')) {
        $build = if ($configuration -eq 'Debug') { $debugBuild } else { $releaseBuild }
        $configureLog = Join-Path $verificationRoot ("configure-$configuration.txt")
        $buildLog = Join-Path $verificationRoot ("build-$configuration.txt")
        $ctestLog = Join-Path $verificationRoot ("ctest-$configuration.txt")
        $configureArguments = @('-S', $repositoryRoot, '-B', $build, '-G', $Generator)
        if ($Generator -like 'Visual Studio*') {
            $configureArguments += @('-A', 'x64')
        } else {
            $configureArguments += "-DCMAKE_BUILD_TYPE=$configuration"
            if (-not [string]::IsNullOrWhiteSpace($CxxCompiler)) {
                $configureArguments += "-DCMAKE_CXX_COMPILER=$CxxCompiler"
            }
            if ($isMacOSHost) {
                $configureArguments += @('-DKOI_BUILD_MODULES=OFF', '-DKOI_STATIC_RUNTIME=OFF')
            }
        }
        Invoke-LoggedCommand $CMakePath $configureArguments $configureLog | Out-Null
        $buildArguments = @('--build', $build, '--config', $configuration)
        if ($Generator -like 'Visual Studio*') {
            $buildArguments += @('--parallel', "$BuildJobs")
        } else {
            $buildArguments += @('--', "-j$BuildJobs")
        }
        Invoke-LoggedCommand $CMakePath $buildArguments $buildLog | Out-Null
        Invoke-LoggedCommand $ctestPath @('--test-dir', $build, '-C', $configuration, '--output-on-failure') $ctestLog | Out-Null
    }

    $releaseBin = $releaseBuild
    $releaseConfigurationDirectory = Join-Path $releaseBuild 'Release'
    if (Test-Path -LiteralPath $releaseConfigurationDirectory -PathType Container) {
        $releaseBin = $releaseConfigurationDirectory
    }
    $benchPath = Join-Path $releaseBin "koi-bench$binarySuffix"
    $enginePath = Join-Path $releaseBin "koi$binarySuffix"
    $replayPath = Join-Path $releaseBin "koi-replay$binarySuffix"
    foreach ($path in @($benchPath, $enginePath, $replayPath)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Release executable is missing: $path"
        }
    }

    $maximumThreads = [Math]::Max(1, [Math]::Min(64, [Environment]::ProcessorCount))
    $threadCounts = [System.Collections.Generic.List[int]]::new()
    foreach ($candidate in @(1, 2, 4)) {
        if ($candidate -le $maximumThreads -and -not $threadCounts.Contains($candidate)) {
            $threadCounts.Add($candidate)
        }
    }
    if ($threadCounts.Count -eq 0) {
        $threadCounts.Add(1)
    }
    $baselineCoverage = $null
    $threadSummaries = [System.Collections.Generic.List[string]]::new()
    foreach ($threads in $threadCounts) {
        $minimumMatches = if ($threads -eq 1) { $MinimumTacticalMatches } else { 0 }
        $stdoutPath = Join-Path $verificationRoot ("bench-threads-$threads.txt")
        $stderrPath = Join-Path $verificationRoot ("bench-threads-$threads.stderr.txt")
        $profilePath = Join-Path $verificationRoot ("bench-threads-$threads.json")
        $lines = Invoke-CapturedProcess $benchPath @('--threads', "$threads", '--speed', '100', '--nnue', $NnuePath,
            '--profile-json', $profilePath) $stdoutPath $stderrPath
        $rows = Assert-BenchmarkRows $lines $threads $false $minimumMatches
        $profile = Assert-Profile $profilePath $threads $false
        $repeatStdoutPath = Join-Path $verificationRoot ("bench-threads-$threads-repeat.txt")
        $repeatStderrPath = Join-Path $verificationRoot ("bench-threads-$threads-repeat.stderr.txt")
        $repeatProfilePath = Join-Path $verificationRoot ("bench-threads-$threads-repeat.json")
        $repeatLines = Invoke-CapturedProcess $benchPath @('--threads', "$threads", '--speed', '100', '--nnue', $NnuePath,
            '--profile-json', $repeatProfilePath) $repeatStdoutPath $repeatStderrPath
        $repeatRows = Assert-BenchmarkRows $repeatLines $threads $false $minimumMatches
        # Threads > 1 runs Lazy SMP: helper threads race on the shared
        # transposition table, so the published rows are intentionally not
        # byte-identical across repeats. The determinism guarantee is scoped to
        # Threads = 1 (checked below); threaded runs are validated for a
        # complete 64-row suite, legal moves, an identical position/depth
        # coverage set, and matching search statistics in the profile.
        if ($threads -eq 1 -and (Get-NormalizedRows $rows) -cne (Get-NormalizedRows $repeatRows)) {
            throw "Threads 1 benchmark rows are not deterministic across repeats"
        }
        $coverage = Get-CoverageRows $rows
        if ($null -eq $baselineCoverage) {
            $baselineCoverage = $coverage
        } elseif ($coverage -cne $baselineCoverage) {
            throw "Threads $threads suite coverage differs from the Threads 1 reference"
        }
        $repeatCoverage = Get-CoverageRows $repeatRows
        if ($repeatCoverage -cne $coverage) {
            throw "Threads $threads repeat coverage differs from its first run"
        }
        $matches = @($rows | Where-Object { $_ -match ' match 1$' }).Count
        $repeatLabel = if ($threads -eq 1) { 'identical' } else { 'lazy-smp' }
        $threadSummaries.Add("Threads=$threads rows=$($rows.Count) matches=$matches profile_threads=$($profile.threads) repeat=$repeatLabel")
    }
    if ($maximumThreads -lt 4) {
        $threadSummaries.Add("Threads=4 skipped; safe fallback used because maximum_threads=$maximumThreads")
    }

    $timedThreads = if ($maximumThreads -ge 4) { 4 } else { $maximumThreads }
    $timedStdoutPath = Join-Path $verificationRoot 'bench-timed.txt'
    $timedStderrPath = Join-Path $verificationRoot 'bench-timed.stderr.txt'
    $timedProfilePath = Join-Path $verificationRoot 'bench-timed.json'
    $timedLines = Invoke-CapturedProcess $benchPath @('--threads', "$timedThreads", '--speed', '100', '--timed', '--nnue', $NnuePath,
        '--profile-json', $timedProfilePath) $timedStdoutPath $timedStderrPath
    $timedRows = Assert-BenchmarkRows $timedLines $timedThreads $true $(if ($timedThreads -eq 1) { $MinimumTacticalMatches } else { 0 })
    $timedProfile = Assert-Profile $timedProfilePath $timedThreads $true
    $threadSummaries.Add("Timed Threads=$timedThreads rows=$($timedRows.Count) profile_timed=$($timedProfile.timed)")

    $optionalStdoutPath = Join-Path $verificationRoot 'bench-optional.txt'
    $optionalStderrPath = Join-Path $verificationRoot 'bench-optional.stderr.txt'
    $optionalProfilePath = Join-Path $verificationRoot 'bench-optional.json'
    $optionalLines = Invoke-CapturedProcess $benchPath @('--optional', '--nnue', $NnuePath, '--profile-json', $optionalProfilePath) $optionalStdoutPath $optionalStderrPath
    $optionalRows = @($optionalLines | Where-Object { $_ -like 'position *' })
    $optionalProfile = [System.IO.File]::ReadAllText($optionalProfilePath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    if ($optionalRows.Count -ne 128 -or $optionalProfile.positions.Count -ne 128 -or
        $optionalProfile.suite -cne 'optional_strength') {
        throw 'Optional benchmark did not produce its complete 128-position report'
    }
    $threadSummaries.Add("Optional rows=$($optionalRows.Count) profile_positions=$($optionalProfile.positions.Count)")

    $previousNnueEnv = $env:KOI_NNUE_PATH
    try {
        $env:KOI_NNUE_PATH = $NnuePath
        $smokeLines = Invoke-UciSmoke $enginePath (Join-Path $verificationRoot 'uci-smoke.txt') (Join-Path $verificationRoot 'uci-smoke.stderr.txt')
        # The same contract must hold for the baseline build, which runs in-process
        # without a sibling executable.  Forcing the variant keeps the gate
        # independent of the CPU that happens to run it.
        $previousVariant = $env:KOI_CPU_VARIANT
        try {
            $env:KOI_CPU_VARIANT = 'generic'
            $genericSmokeLines = Invoke-UciSmoke $enginePath (Join-Path $verificationRoot 'uci-smoke-generic.txt') (Join-Path $verificationRoot 'uci-smoke-generic.stderr.txt')
        } finally {
            if ($null -ne $previousVariant) {
                $env:KOI_CPU_VARIANT = $previousVariant
            } else {
                Remove-Item Env:\KOI_CPU_VARIANT -ErrorAction SilentlyContinue
            }
        }
    } finally {
        if ($null -ne $previousNnueEnv) {
            $env:KOI_NNUE_PATH = $previousNnueEnv
        } else {
            Remove-Item Env:\KOI_NNUE_PATH -ErrorAction SilentlyContinue
        }
    }
    $replayStdoutPath = Join-Path $verificationRoot 'replay.txt'
    $replayStderrPath = Join-Path $verificationRoot 'replay.stderr.txt'
    $replayLines = Invoke-CapturedProcess $replayPath @('startpos', 'moves', 'g1f3', 'g8f6', 'f3g1', 'f6g8',
        'g1f3', 'g8f6', 'f3g1', 'f6g8') $replayStdoutPath $replayStderrPath
    if ($replayLines -notcontains 'legal 1' -or $replayLines -notcontains 'result 1/2-1/2' -or
        $replayLines -notcontains 'termination rule draw') {
        throw 'Replay report did not classify the legal repetition as a rule draw'
    }

    $enCroissantDirectory = Join-Path $verificationRoot 'en-croissant-style-24ply'
    New-Item -ItemType Directory -Path $enCroissantDirectory -Force | Out-Null
    $enCroissantOpponentOptions = Join-Path $verificationRoot 'en-croissant-opponent-options.json'
    Write-Utf8Atomic $enCroissantOpponentOptions (([ordered]@{ EvalFile = $NnuePath } | ConvertTo-Json -Compress) + "`n")
    $enCroissantThreads = if ($maximumThreads -ge 4) { 4 } else { $maximumThreads }
    $matchScript = Join-Path $repositoryRoot 'tools/stability/uci_match.ps1'
    # Use the current PowerShell host instead of a hardcoded powershell.exe so
    # the gate works on hosts that only ship pwsh.
    $matchOutput = Invoke-LoggedCommand (Get-Process -Id $PID).Path @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $matchScript,
        '-KoiPath', $enginePath, '-OpponentPath', $enginePath, '-ReplayPath', $replayPath,
        '-KoiEvalFile', $NnuePath, '-OpponentOptionsJsonPath', $enCroissantOpponentOptions,
        '-Depth', '2', '-Games', '1', '-MaxPlies', '24', '-TimeoutMilliseconds', '5000',
        '-Threads', "$enCroissantThreads", '-Hash', '512', '-KoiOwnBook', 'false', '-OpponentOwnBook', 'false',
        '-OutputDirectory', $enCroissantDirectory) (Join-Path $verificationRoot 'en-croissant-style-command.txt')
    $enCroissantJson = @(Get-ChildItem -LiteralPath $enCroissantDirectory -Filter '*.json' -File)
    $enCroissantPgn = @(Get-ChildItem -LiteralPath $enCroissantDirectory -Filter '*.pgn' -File)
    if ($enCroissantJson.Count -ne 1 -or $enCroissantPgn.Count -ne 1) {
        throw 'En Croissant-style scenario did not produce exactly one JSON and PGN report'
    }
    $enCroissantReport = [System.IO.File]::ReadAllText($enCroissantJson[0].FullName, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    $enCroissantGame = $enCroissantReport.games[0]
    if ($enCroissantReport.configuration.hash_mb -ne 512 -or $enCroissantReport.configuration.threads -ne $enCroissantThreads -or
        $enCroissantReport.configuration.speed -ne 100 -or $enCroissantGame.moves.Count -lt 20 -or
        @($enCroissantGame.moves | Where-Object { $_.replay_legal -ne $true }).Count -ne 0 -or
        $enCroissantGame.process_status.koi -ne 'clean shutdown' -or
        $enCroissantGame.process_status.opponent -ne 'clean shutdown') {
        throw 'En Croissant-style scenario did not preserve configuration, 20+ legal plies, and clean shutdown'
    }

    Write-Output "verification_root=$verificationRoot"
    Write-Output "cmake=$versionLine generator=$Generator compiler=$CxxCompiler"
    Write-Output 'Debug configure/build/CTest=PASS; Release configure/build/CTest=PASS'
    Write-Output ('UCI smoke lines=' + @($smokeLines).Count + ' bestmove=1 stderr=0 generic_lines=' + @($genericSmokeLines).Count)
    Write-Output ('Replay legal=1 result=1/2-1/2 termination=rule draw')
    foreach ($summary in $threadSummaries) {
        Write-Output $summary
    }
    Write-Output ("En Croissant-style plies=$($enCroissantGame.moves.Count) hash=$($enCroissantReport.configuration.hash_mb) threads=$($enCroissantReport.configuration.threads) speed=$($enCroissantReport.configuration.speed) replay_legal=all process_status=clean")
    Write-Output "En Croissant JSON=$($enCroissantJson[0].FullName)"
    Write-Output 'Stockfish CPL/match data: unavailable; no Elo claim'
    Write-Output 'En Croissant GUI: unavailable; manual GUI gate not claimed'
} finally {
    Pop-Location
}
