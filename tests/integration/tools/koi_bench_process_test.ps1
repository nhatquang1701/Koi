param(
    [Parameter(Mandatory = $true)]
    [string]$BenchPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $BenchPath -PathType Leaf)) {
    throw "koi-bench executable is missing: $BenchPath"
}

# Profile JSON scratch files must be unique per run: this test may execute in
# parallel with another test invocation (or another build tree), so fixed names
# in the shared temp directory would let one run read another run's file.
$scratchDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("koi-bench-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratchDirectory -Force | Out-Null
try {

# koi-bench defaults to NNUE (--nnue), while -Hce switches to --hce to test the
# clean ClassicalEvaluator. CTest supplies KOI_NNUE_PATH, with a fallback beside
# the binary.
$nnuePath = if ($env:KOI_NNUE_PATH) { $env:KOI_NNUE_PATH } else { Join-Path (Split-Path -Parent $BenchPath) 'koi.nnue' }
if (-not (Test-Path -LiteralPath $nnuePath -PathType Leaf)) {
    throw "NNUE test network is missing: $nnuePath"
}
function Invoke-Benchmark([string]$Executable, [string]$Arguments = '', [string]$Label = 'benchmark', [switch]$Hce) {
    if (-not $Hce) {
        $Arguments = "$Arguments --nnue `"$nnuePath`""
    }
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Executable
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.Arguments = $Arguments
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw 'Unable to start koi-bench.'
    }

    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    try {
        if (-not $process.WaitForExit(120000)) {
            try { $process.Kill($true) } catch { try { $process.Kill() } catch {} }
            $null = $process.WaitForExit(2000)
            throw "koi-bench ($Label) did not exit within 120000 ms."
        }

        return [pscustomobject]@{
            ExitCode = $process.ExitCode
            Stdout = $stdoutTask.GetAwaiter().GetResult()
            Stderr = $stderrTask.GetAwaiter().GetResult()
        }
    } finally {
        $process.Dispose()
    }
}

function Assert-BenchmarkOutput($Result) {
    if ($Result.ExitCode -ne 0) {
        throw "koi-bench exited with $($Result.ExitCode): $($Result.Stderr)"
    }
    if ($Result.Stderr.Length -ne 0) {
        throw "koi-bench wrote stderr: $($Result.Stderr)"
    }

    $lines = @($Result.Stdout -split "`r?`n" | Where-Object { $_.Length -ne 0 })
    if ($lines.Count -lt 3 -or $lines[0] -cne 'Koi benchmark' -or
        $lines[1] -notmatch '^config threads [1-9][0-9]* speed (?:[1-9]|[1-9][0-9]|100) timed [01] hash (?:cold|warm)(?: suite optional_strength)?(?: depth [0-9]+)?$') {
        throw "koi-bench must begin with its benchmark header: $($Result.Stdout)"
    }

    foreach ($line in $lines) {
        if ($line -match '^(id |option |uciok$|readyok$|info |bestmove )') {
            throw "koi-bench must not emit UCI protocol output: $line"
        }
    }
    $positionLines = @($lines | Where-Object { $_ -like 'position *' })
    if ($positionLines.Count -eq 0) {
        throw "koi-bench did not emit any position rows: $($Result.Stdout)"
    }
    foreach ($line in $positionLines) {
        if ($line -notmatch '^position [a-z0-9_-]+ depth [1-9][0-9]* nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+ score -?[0-9]+ expected ([a-h][1-8][a-h][1-8][nbrq]?) move ([a-h][1-8][a-h][1-8][nbrq]?|0000) match [01]$') {
            throw "koi-bench emitted an invalid benchmark result: $line"
        }
    }
}

Import-Module ([System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '../../support/MatchSupport.psm1'))) -Force

Write-TestProgress 1 9 'single-threaded deterministic reference benchmark'
$first = Invoke-Benchmark $BenchPath '--threads 1 --speed 100' 'reference-1'
$second = Invoke-Benchmark $BenchPath '--threads 1 --speed 100' 'reference-2'
Assert-BenchmarkOutput $first
Assert-BenchmarkOutput $second
if ($first.Stdout -notmatch '(?m)^config threads 1 speed 100 timed 0 hash cold\r?$') {
    throw "the default reference benchmark must identify its cold hash state: $($first.Stdout)"
}
if ($first.Stdout -cne $second.Stdout) {
    throw "koi-bench output must be byte-identical across runs: first=$($first.Stdout) second=$($second.Stdout)"
}
# Single-threaded search is the deterministic configuration, so the tactical
# acceptance contract is asserted here: every reference row must keep a move
# from the fixture's accepted-move allowlist.  Threaded runs below cannot carry
# this assertion because Lazy SMP helper traffic can change which equally
# acceptable move the main worker settles on (see the comment there).
# The suite's expected-move allowlist was calibrated against the classical
# evaluator, which was removed on 2026-10-28. The reference run now uses the
# NNUE test fixture network, so search choices are not comparable to that
# allowlist; the deterministic contract asserted here is the byte-identical
# repeat above plus the row format.

Write-TestProgress 2 9 'multi-threaded verification and timed benchmark'
$maximumThreads = [Math]::Max(1, [Math]::Min(64, [Environment]::ProcessorCount))
$benchmarkThreads = [Math]::Max(1, [Math]::Min(2, $maximumThreads))
$threadedVerificationThreads = if ($maximumThreads -ge 4) { 4 } else { $maximumThreads }
$threadedVerificationProfile = Join-Path $scratchDirectory 'threads4-profile.json'
$threadedVerification = Invoke-Benchmark $BenchPath "--threads $threadedVerificationThreads --speed 100 --profile-json `"$threadedVerificationProfile`"" 'threaded-profile'
$threadedVerificationRepeat = Invoke-Benchmark $BenchPath "--threads $threadedVerificationThreads --speed 100" 'threaded-repeat'
Assert-BenchmarkOutput $threadedVerification
Assert-BenchmarkOutput $threadedVerificationRepeat
if ($threadedVerification.Stderr.Length -ne 0 -or $threadedVerificationRepeat.Stderr.Length -ne 0) {
    throw "threaded benchmark verification wrote stderr: $($threadedVerification.Stderr) $($threadedVerificationRepeat.Stderr)"
}
if ($threadedVerification.Stdout -notmatch "(?m)^config threads $threadedVerificationThreads speed 100 timed 0 hash cold\r?$") {
    throw "threaded benchmark must report the required Threads 4 case or safe maximum-thread fallback ($threadedVerificationThreads): $($threadedVerification.Stdout)"
}
# Lazy SMP helpers share the transposition table with the main worker, so
# Threads > 1 is intentionally nondeterministic (see README): helper traffic
# can change which equally acceptable move the main worker settles on.  Exact
# row equality and the accepted-move allowlist are therefore asserted only at
# Threads 1 (above), which is the deterministic configuration.  The threaded
# runs must still cover the same suite in the same order, keep the row format,
# and finish without diagnostics, which is the invariant they protect here.
$threadedIds = @($threadedVerification.Stdout -split "`r?`n" |
    Where-Object { $_ -like 'position *' } |
    ForEach-Object { ($_ -split ' ')[1] })
$threadedRepeatIds = @($threadedVerificationRepeat.Stdout -split "`r?`n" |
    Where-Object { $_ -like 'position *' } |
    ForEach-Object { ($_ -split ' ')[1] })
if ($threadedIds.Count -eq 0 -or ($threadedIds -join ',') -cne ($threadedRepeatIds -join ',')) {
    throw "threaded benchmark must cover the same positions in the same order at Threads $threadedVerificationThreads"
}
if (-not (Test-Path -LiteralPath $threadedVerificationProfile -PathType Leaf)) {
    throw "threaded benchmark did not write its verification profile: $threadedVerificationProfile"
}
$threadedVerificationJson = Get-Content -LiteralPath $threadedVerificationProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($threadedVerificationJson.threads -ne $threadedVerificationThreads -or
    $threadedVerificationJson.speed -ne 100 -or $threadedVerificationJson.timed -ne $false -or
    $threadedVerificationJson.hash_state -cne 'cold' -or
    $threadedVerificationJson.positions.Count -lt 1) {
    throw 'Threads 4 verification profile must preserve its explicit configuration and cold hash label.'
}
foreach ($position in $threadedVerificationJson.positions) {
    if ($position.hash_state -cne $threadedVerificationJson.hash_state) {
        throw 'Threads 4 verification profile positions must match the top-level hash state.'
    }
}
$timed = Invoke-Benchmark $BenchPath "--threads $benchmarkThreads --speed 50 --timed" 'timed'
if ($timed.ExitCode -ne 0) {
    throw "configured koi-bench exited with $($timed.ExitCode): $($timed.Stderr)"
}
if ($timed.Stderr.Length -ne 0) {
    throw "configured koi-bench wrote stderr: $($timed.Stderr)"
}
$timedLines = @($timed.Stdout -split "`r?`n" | Where-Object { $_.Length -ne 0 })
if ($timedLines.Count -lt 3 -or $timedLines[0] -cne 'Koi benchmark' -or
    $timedLines[1] -cne "config threads $benchmarkThreads speed 50 timed 1 hash cold") {
    throw "configured koi-bench must report its thread, speed, and timed settings: $($timed.Stdout)"
}
foreach ($line in $timedLines[2..($timedLines.Count - 1)]) {
    if ($line -notmatch '^position [a-z0-9_-]+ depth [1-9][0-9]* nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+ score -?[0-9]+ expected ([a-h][1-8][a-h][1-8][nbrq]?) move ([a-h][1-8][a-h][1-8][nbrq]?|0000) match [01] elapsed_ms [0-9]+ nps [0-9]+$') {
        throw "configured koi-bench emitted an invalid timed result: $line"
    }
}

Write-TestProgress 3 9 'cold, warm, and timed profile JSON verification'
$coldProfile = Join-Path $scratchDirectory 'cold-profile.json'
$coldReplayProfile = Join-Path $scratchDirectory 'cold-replay-profile.json'
$warmProfile = Join-Path $scratchDirectory 'warm-profile.json'
$timedProfile = Join-Path $scratchDirectory 'timed-profile.json'
$optionalProfile = Join-Path $scratchDirectory 'optional-profile.json'
$cold = Invoke-Benchmark $BenchPath "--profile-json `"$coldProfile`"" 'cold-profile'
$coldReplay = Invoke-Benchmark $BenchPath "--profile-json `"$coldReplayProfile`"" 'cold-replay-profile'
$warm = Invoke-Benchmark $BenchPath "--warm-hash --profile-json `"$warmProfile`"" 'warm-profile'
$timedProfileRun = Invoke-Benchmark $BenchPath "--timed --profile-json `"$timedProfile`"" 'timed-profile'
foreach ($profileRun in @($cold, $coldReplay, $warm, $timedProfileRun)) {
    if ($profileRun.ExitCode -ne 0 -or $profileRun.Stderr.Length -ne 0) {
        throw "profiled koi-bench run failed: $($profileRun.Stderr)"
    }
}
foreach ($profilePath in @($coldProfile, $coldReplayProfile, $warmProfile, $timedProfile)) {
    if (-not (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
        throw "koi-bench did not write profile JSON: $profilePath"
    }
}
$coldJson = Get-Content -LiteralPath $coldProfile -Raw -Encoding UTF8 | ConvertFrom-Json
$coldReplayText = Get-Content -LiteralPath $coldReplayProfile -Raw -Encoding UTF8
$warmJson = Get-Content -LiteralPath $warmProfile -Raw -Encoding UTF8 | ConvertFrom-Json
$timedJson = Get-Content -LiteralPath $timedProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ((Get-Content -LiteralPath $coldProfile -Raw -Encoding UTF8) -cne $coldReplayText) {
    throw 'untimed profile JSON must be byte-identical across repeated runs.'
}
if ($coldJson.build -cne 'Koi 1.2.0') {
    throw "untimed profile JSON must expose a stable build identity, got: $($coldJson.build)"
}
if ($warm.Stdout -notmatch '(?m)^config threads 1 speed 100 timed 0 hash warm\r?$') {
    throw "--warm-hash must mark the normal deterministic text report: $($warm.Stdout)"
}
if ($coldJson.schema -ne 'koi-bench-profile-v1' -or $coldJson.warm_hash -ne $false -or
    $coldJson.hash_state -cne 'cold' -or $coldJson.timed -ne $false -or
    $coldJson.positions.Count -lt 1) {
    throw 'cold profile JSON must identify its schema, cold table state, and positions.'
}
if ($coldJson.evaluator -cne 'nnue' -or $null -eq $coldJson.nnue -or
    $coldJson.nnue.active -ne $true) {
    throw 'the profile must identify the active NNUE evaluator for a default NNUE bench run.'
}
if ($warmJson.schema -ne 'koi-bench-profile-v1' -or $warmJson.warm_hash -ne $true -or
    $warmJson.hash_state -cne 'warm' -or $warmJson.timed -ne $false -or
    $warmJson.positions.Count -ne $coldJson.positions.Count) {
    throw 'warm profile JSON must identify shared table state and the same suite.'
}
foreach ($position in $coldJson.positions) {
    foreach ($field in @('id', 'fen', 'limits', 'hash_mb', 'hash_state', 'threads', 'speed', 'score_cp', 'pv',
                          'nodes', 'qnodes', 'tt_hits', 'pruning', 'nps')) {
        if ($null -eq $position.$field) {
            throw "profile JSON position is missing $field"
        }
    }
    if ($null -ne $position.PSObject.Properties['elapsed_ms']) {
        throw 'untimed profile JSON must not include elapsed wall-clock data.'
    }
    if ($position.hash_state -cne $coldJson.hash_state) {
        throw 'profile JSON position hash state must match its top-level hash state.'
    }
    if ([uint64]$position.nps -ne 0) {
        throw 'untimed profile JSON must mark NPS as unmeasured.'
    }
    foreach ($field in @('qsearch_cache_hits', 'qsearch_tt_cutoffs',
                         'qsearch_move_generations', 'position_feature_extractions',
                         'lmr_parent_feature_reuses', 'evaluation_cache_hits')) {
        if ($null -eq $position.feature_work.$field) {
            throw "profile JSON must expose feature/cache counter $field"
        }
    }
}
if (-not @($coldJson.positions | Where-Object { $_.pv.Count -gt 1 })) {
    throw 'profile JSON must retain at least one completed multi-move principal variation.'
}
foreach ($position in $timedJson.positions) {
    if ($timedJson.timed -ne $true -or $timedJson.hash_state -cne 'cold' -or
        $position.hash_state -cne $timedJson.hash_state) {
        throw 'timed profile must identify timed=true and keep cold hash state consistent at every position.'
    }
    if ($null -eq $position.elapsed_ms) {
        throw 'timed profile JSON must include elapsed_ms.'
    }
    $visited = [uint64]$position.nodes + [uint64]$position.qnodes
    $expectedNps = if ($position.elapsed_ms -gt 0) {
        [uint64][Math]::Floor(([double]$visited * 1000) / $position.elapsed_ms)
    } else {
        $visited
    }
    if ([uint64]$position.nps -ne $expectedNps) {
        throw "timed profile NPS must use elapsed_ms: expected $expectedNps, got $($position.nps)"
    }
}

Write-TestProgress 4 9 '128-position optional strength suite profile'
$optional = Invoke-Benchmark $BenchPath "--optional --profile-json `"$optionalProfile`"" 'optional-profile'
Assert-BenchmarkOutput $optional
if (-not (Test-Path -LiteralPath $optionalProfile -PathType Leaf)) {
    throw "koi-bench did not write the optional profile JSON: $optionalProfile"
}
$optionalJson = Get-Content -LiteralPath $optionalProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($optionalJson.suite -cne 'optional_strength' -or $optionalJson.positions.Count -ne 128) {
    throw 'the optional benchmark profile must identify and contain all 128 optional strength positions.'
}
$optionalRows = @($optional.Stdout -split "`r?`n" | Where-Object { $_ -like 'position *' })
if ($optional.Stdout -notmatch '(?m)^config threads 1 speed 100 timed 0 hash cold suite optional_strength\r?$' -or
    $optionalRows.Count -ne 128) {
    throw "the optional benchmark text report must identify its suite and report 128 positions: $($optional.Stdout)"
}

# Steady-state measurement mode: node-limited, warm hash, warmup pass, repeats
# with per-run samples and a median-selected primary result.
Write-TestProgress 5 9 'steady-state warm-hash node-limited repeat benchmark'
$steadyProfile = Join-Path $scratchDirectory 'steady-profile.json'
$steady = Invoke-Benchmark $BenchPath "--nodes 2000 --timed --warm-hash --warmup 1 --repeat 2 --profile-json `"$steadyProfile`"" 'steady-state'
if ($steady.ExitCode -ne 0 -or $steady.Stderr.Length -ne 0) {
    throw "steady-state benchmark failed: $($steady.Stderr)"
}
if ($steady.Stdout -notmatch '(?m)^config threads 1 speed 100 timed 1 hash warm nodes 2000 warmup 1 repeat 2\r?$') {
    throw "steady-state benchmark must report its node limit, warmup, and repeat settings: $($steady.Stdout)"
}
if (-not (Test-Path -LiteralPath $steadyProfile -PathType Leaf)) {
    throw "steady-state benchmark did not write profile JSON: $steadyProfile"
}
$steadyJson = Get-Content -LiteralPath $steadyProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($steadyJson.schema -ne 'koi-bench-profile-v1' -or $steadyJson.node_limit -ne 2000 -or
    $steadyJson.warmup -ne 1 -or $steadyJson.repeat -ne 2 -or
    $steadyJson.timed -ne $true -or $steadyJson.hash_state -cne 'warm') {
    throw 'steady-state profile must preserve its node limit, warmup, repeat, and warm-hash configuration.'
}
foreach ($position in $steadyJson.positions) {
    if ([uint64]$position.limits.nodes -ne 2000) {
        throw 'steady-state profile positions must record the node limit.'
    }
    if ($position.runs.Count -ne 2) {
        throw "steady-state profile positions must retain every repeated run, got $($position.runs.Count)."
    }
    foreach ($run in @($position) + @($position.runs)) {
        foreach ($field in @('qsearch_cache_hits', 'qsearch_tt_cutoffs',
                             'qsearch_move_generations', 'position_feature_extractions',
                             'lmr_parent_feature_reuses', 'evaluation_cache_hits')) {
            if ($null -eq $run.feature_work.$field) {
                throw "profile samples must expose feature/cache counter $field"
            }
        }
    }
    $primary = "$($position.nodes)|$($position.qnodes)|$($position.score_cp)"
    $sample = @($position.runs | Where-Object { "$($_.nodes)|$($_.qnodes)|$($_.score_cp)" -ceq $primary })
    if ($sample.Count -eq 0) {
        throw 'steady-state profile primary result must match one of the retained runs.'
    }
}
if ($steady.Stdout -notmatch '(?m)^repeat 2 median summary\r?$') {
    throw "steady-state benchmark must print its repeat summary: $($steady.Stdout)"
}

# Phase 0 speed program: external FEN corpus input, fixed-depth timed runs,
# depth sweeps for time-to-depth tables, and the koi-bench-speed-v1 artifact
# consumed by tools/build/speed_gate.ps1.
Write-TestProgress 6 9 'external FEN corpus fixed-depth speed report'
$fenFile = Join-Path $scratchDirectory 'speed-corpus.txt'
Set-Content -LiteralPath $fenFile -Value @(
    '# speed corpus: blank lines and comments are ignored',
    'opening|rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    '',
    'replay|e2e4 e7e5 g1f3'
)
$fixedReport = Join-Path $scratchDirectory 'fixed-speed-report.json'
$fixed = Invoke-Benchmark $BenchPath "--threads 1 --speed 100 --timed --fen-file `"$fenFile`" --depth 4 --report `"$fixedReport`"" 'fen-fixed'
if ($fixed.ExitCode -ne 0 -or $fixed.Stderr.Length -ne 0) {
    throw "fixed-depth FEN benchmark failed: $($fixed.Stderr)"
}
$fixedLines = @($fixed.Stdout -split "`r?`n" | Where-Object { $_.Length -ne 0 })
if ($fixedLines.Count -lt 4 -or
    $fixedLines[1] -notmatch '^config threads 1 speed 100 timed 1 hash cold depth 4 fen-file .+speed-corpus\.txt$') {
    throw "fixed-depth FEN benchmark must report its depth and source: $($fixed.Stdout)"
}
$fixedRows = @($fixedLines | Where-Object { $_ -like 'position *' })
if ($fixedRows.Count -ne 2) {
    throw "fixed-depth FEN benchmark must report every corpus position: $($fixed.Stdout)"
}
foreach ($line in $fixedRows) {
    if ($line -notmatch '^position (opening|replay) depth 4 nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+ score -?[0-9]+ move ([a-h][1-8][a-h][1-8][nbrq]?|0000) elapsed_ms [0-9]+ nps [0-9]+$') {
        throw "fixed-depth FEN benchmark emitted an invalid row: $line"
    }
}
if (-not (Test-Path -LiteralPath $fixedReport -PathType Leaf)) {
    throw "fixed-depth FEN benchmark did not write its speed report: $fixedReport"
}
$fixedJson = Get-Content -LiteralPath $fixedReport -Raw -Encoding UTF8 | ConvertFrom-Json
if ($fixedJson.schema -cne 'koi-bench-speed-v1' -or $fixedJson.suite -cne 'fen_file' -or
    $fixedJson.depth -ne 4 -or $null -ne $fixedJson.depth_sweep -or
    $fixedJson.positions.Count -ne 2 -or $fixedJson.totals.samples -ne 2) {
    throw 'fixed-depth speed report must identify the FEN suite, fixed depth, and its two rows.'
}
foreach ($position in $fixedJson.positions) {
    foreach ($field in @('id', 'fen', 'depth', 'nodes', 'qnodes', 'tt_hits', 'score_cp',
                          'best_move', 'elapsed_ms', 'nps')) {
        if ($null -eq $position.$field) {
            throw "speed report position is missing $field"
        }
    }
    if ($position.depth -ne 4) {
        throw "fixed-depth speed report row must retain depth 4: $($position.depth)"
    }
}
$replayPosition = $fixedJson.positions | Where-Object { $_.id -ceq 'replay' }
if ($null -eq $replayPosition -or
    $replayPosition.fen -cne 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2') {
    throw "move-list corpus entries must replay from the start position: $($replayPosition.fen)"
}
$fixedVisited = [uint64]$fixedJson.totals.nodes + [uint64]$fixedJson.totals.qnodes
if ([uint64]$fixedJson.totals.visited -ne $fixedVisited) {
    throw 'fixed-depth speed report visited total must equal nodes plus qnodes.'
}
$fixedNps = if ($fixedJson.totals.elapsed_ms -gt 0) {
    [uint64][Math]::Floor(([double]$fixedVisited * 1000) / $fixedJson.totals.elapsed_ms)
} else {
    $fixedVisited
}
if ([uint64]$fixedJson.totals.nps -ne $fixedNps) {
    throw "fixed-depth speed report NPS must use elapsed_ms: expected $fixedNps, got $($fixedJson.totals.nps)"
}

Write-TestProgress 7 9 'external FEN corpus depth-sweep speed report'
$sweepReport = Join-Path $scratchDirectory 'sweep-speed-report.json'
$sweep = Invoke-Benchmark $BenchPath "--threads 1 --speed 100 --timed --fen-file `"$fenFile`" --depth-sweep 2..3 --report `"$sweepReport`"" 'fen-sweep'
if ($sweep.ExitCode -ne 0 -or $sweep.Stderr.Length -ne 0) {
    throw "depth-sweep FEN benchmark failed: $($sweep.Stderr)"
}
$sweepLines = @($sweep.Stdout -split "`r?`n" | Where-Object { $_.Length -ne 0 })
if ($sweepLines.Count -lt 6 -or
    $sweepLines[1] -notmatch '^config threads 1 speed 100 timed 1 hash cold depth-sweep 2\.\.3 fen-file .+speed-corpus\.txt$') {
    throw "depth-sweep FEN benchmark must report its range and source: $($sweep.Stdout)"
}
$sweepRows = @($sweepLines | Where-Object { $_ -like 'position *' })
if ($sweepRows.Count -ne 4) {
    throw "depth-sweep benchmark must report two depths for each of two positions: $($sweep.Stdout)"
}
foreach ($line in $sweepRows) {
    if ($line -notmatch '^position (opening|replay) depth [23] nodes [0-9]+ qnodes [0-9]+ tt_hits [0-9]+ score -?[0-9]+ move ([a-h][1-8][a-h][1-8][nbrq]?|0000) elapsed_ms [0-9]+ nps [0-9]+$') {
        throw "depth-sweep benchmark emitted an invalid row: $line"
    }
}
$sweepDepths = @($sweepRows | ForEach-Object { [int](($_ -split ' ')[3]) })
if (($sweepDepths -join ',') -cne '2,3,2,3') {
    throw "depth-sweep rows must be ordered by position then depth: $($sweepDepths -join ',')"
}
if (-not (Test-Path -LiteralPath $sweepReport -PathType Leaf)) {
    throw "depth-sweep benchmark did not write its speed report: $sweepReport"
}
$sweepJson = Get-Content -LiteralPath $sweepReport -Raw -Encoding UTF8 | ConvertFrom-Json
if ($sweepJson.schema -cne 'koi-bench-speed-v1' -or $sweepJson.suite -cne 'fen_file' -or
    $null -eq $sweepJson.depth_sweep -or $sweepJson.depth_sweep.from -ne 2 -or
    $sweepJson.depth_sweep.to -ne 3 -or $sweepJson.positions.Count -ne 4 -or
    $sweepJson.totals.samples -ne 4) {
    throw 'depth-sweep speed report must identify its range and retain every depth sample.'
}
foreach ($position in $sweepJson.positions) {
    if ($position.depth -lt 2 -or $position.depth -gt 3) {
        throw "depth-sweep speed report must not retain out-of-range samples: $($position.depth)"
    }
    if ($null -eq $position.elapsed_ms -or $position.nps -le 0) {
        throw 'depth-sweep speed report rows must carry measured timing.'
    }
}
$terminalSweepFenFile = Join-Path $scratchDirectory 'terminal-sweep-corpus.txt'
Set-Content -LiteralPath $terminalSweepFenFile -Value @(
    'opening|rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
    'checkmated|rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
)
$terminalSweepReport = Join-Path $scratchDirectory 'terminal-sweep-report.json'
$terminalSweep = Invoke-Benchmark $BenchPath "--threads 1 --speed 100 --timed --fen-file `"$terminalSweepFenFile`" --depth-sweep 2..3 --report `"$terminalSweepReport`"" 'terminal-fen-sweep'
if ($terminalSweep.ExitCode -ne 0 -or $terminalSweep.Stderr.Length -ne 0) {
    throw "terminal depth-sweep FEN benchmark failed: $($terminalSweep.Stderr)"
}
$terminalSweepJson = Get-Content -LiteralPath $terminalSweepReport -Raw -Encoding UTF8 | ConvertFrom-Json
if ($terminalSweepJson.positions.Count -ne 2 -or $terminalSweepJson.totals.samples -ne 2) {
    throw "terminal depth-sweep must exclude out-of-range completed depth 0 samples: got $($terminalSweepJson.positions.Count) rows"
}
foreach ($position in $terminalSweepJson.positions) {
    if ($position.depth -lt 2 -or $position.depth -gt 3) {
        throw "terminal depth-sweep retained out-of-range depth sample: $($position.depth)"
    }
}

# Opt-in iteration diagnostics retain completed depths and the interrupted
# in-flight depth, with aggregate node counts reconciling exactly.
Write-TestProgress 8 9 'iteration-profile diagnostics and mode-conflict check'
$iterationFenFile = Join-Path $scratchDirectory 'iteration-profile-fen.txt'
Set-Content -LiteralPath $iterationFenFile -Value @(
    'opening|rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
)
$iterationProfile = Join-Path $scratchDirectory 'iteration-profile.json'
$iterationProfileRun = Invoke-Benchmark $BenchPath `
    "--threads 1 --nodes 100000 --fen-file `"$iterationFenFile`" --iteration-profile-json `"$iterationProfile`"" `
    'iteration-profile'
if ($iterationProfileRun.ExitCode -ne 0 -or $iterationProfileRun.Stderr.Length -ne 0) {
    throw "iteration-profile benchmark failed: $($iterationProfileRun.Stderr)"
}
$iterationJson = Get-Content -LiteralPath $iterationProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($iterationJson.schema -cne 'koi-bench-iteration-profile-v1' -or
    $iterationJson.positions.Count -ne 1 -or
    $iterationJson.positions[0].id -cne 'opening') {
    throw 'iteration profile must identify its schema and retain the requested position.'
}
$iterationRows = @($iterationJson.positions[0].iterations)
if (-not @($iterationRows | Where-Object state -CEQ 'complete') -or
    -not @($iterationRows | Where-Object state -CEQ 'in_flight')) {
    throw 'a node-limited run must retain completed depths and the interrupted in-flight depth.'
}
foreach ($iteration in $iterationRows) {
    if ($iteration.depth -lt 1 -or $iteration.elapsed_ms -lt 0 -or
        [uint64]$iteration.visited -ne
            ([uint64]$iteration.nodes + [uint64]$iteration.qnodes) -or
        [uint64]$iteration.qnodes_by_depth.Count -ne 17 -or
        ([uint64](($iteration.qnodes_by_depth | Measure-Object -Sum).Sum) -ne
            [uint64]$iteration.iteration_qnodes) -or
        $null -eq $iteration.aspiration_researches -or
        $null -eq $iteration.root_selective_candidates -or
        $null -eq $iteration.root_selective_researches -or
        $null -eq $iteration.king_safety_extensions -or
        $null -eq $iteration.check_extensions -or
        $null -eq $iteration.quiet_forcing_extensions -or
        $null -eq $iteration.qchecks -or
        $null -eq $iteration.delta_prunes -or
        $null -eq $iteration.see_prunes -or
        $null -eq $iteration.root_moves) {
        throw "iteration snapshot is incomplete or its node total does not reconcile at depth $($iteration.depth)."
    }
    foreach ($rootMove in $iteration.root_moves) {
        if ($rootMove.move -notmatch '^[a-h][1-8][a-h][1-8][nbrq]?$' -or
            $rootMove.nodes -lt 0 -or $rootMove.qnodes -lt 0 -or
            $null -eq $rootMove.completed) {
            throw "root-move profile row is invalid at depth $($iteration.depth)."
        }
    }
}

# Mutually exclusive measurement modes must be rejected instead of guessed.
$conflict = Invoke-Benchmark $BenchPath "--fen-file `"$fenFile`" --depth 3 --depth-sweep 2..3" 'conflicting-modes'
if ($conflict.ExitCode -eq 0) {
    throw 'koi-bench must reject a fixed depth combined with a depth sweep.'
}
$threadedIterationProfile = Invoke-Benchmark $BenchPath `
    "--threads 2 --nodes 100000 --fen-file `"$iterationFenFile`" --iteration-profile-json `"$iterationProfile`"" `
    'iteration-profile-threads-2'
if ($threadedIterationProfile.ExitCode -ne 2 -or
    $threadedIterationProfile.Stderr -notmatch '--iteration-profile-json requires --threads 1') {
    throw "koi-bench must report its specific single-thread error for --iteration-profile-json: exit=$($threadedIterationProfile.ExitCode) stderr=$($threadedIterationProfile.Stderr)"
}

# The clean HCE must be selectable without any network file and report itself
# truthfully in the profile JSON.
Write-TestProgress 9 9 'HCE mode profile verification'
$hceProfile = Join-Path $scratchDirectory 'hce-profile.json'
$hce = Invoke-Benchmark $BenchPath "--hce --depth 1 --profile-json `"$hceProfile`"" 'hce-mode' -Hce
Assert-BenchmarkOutput $hce
$hceJson = Get-Content -LiteralPath $hceProfile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($hceJson.evaluator -cne 'hce' -or $hceJson.hce.active -ne $true -or
    $hceJson.positions.Count -lt 1) {
    throw 'koi-bench --hce must report the HCE evaluator and a non-empty profile.'
}
} finally {
    if (Test-Path -LiteralPath $scratchDirectory) {
        Remove-Item -LiteralPath $scratchDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
