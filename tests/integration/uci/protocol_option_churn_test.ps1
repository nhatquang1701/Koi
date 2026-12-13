param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

# Option-churn race surface: resource and asset options (Hash, Threads,
# MultiPV, EvalFile, BookFile, SyzygyPath) may arrive while a search is
# running.  Each change must stop/join/suppress the old generation without
# leaving a late bestmove, and the next search must still complete with exactly
# one legal bestmove; a malformed asset swap must be rejected cleanly.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$TimeoutMilliseconds = if ($env:KOI_UCI_TIMEOUT_MS) {
    [int]$env:KOI_UCI_TIMEOUT_MS
} else {
    30000
}

Import-Module ([System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '../../support/UciSession.psm1'))) -Force
Set-UciTimeoutMilliseconds $TimeoutMilliseconds

trap {
    Stop-AllUciSessions
    break
}

function Send-AndExpect($Session, [string]$Command, [string]$Expected, [string]$Description) {
    Send-UciCommand $Session $Command
    [void](Read-UciUntil $Session { param($line) $line -eq $Expected } $Description -ValidateUciOutput)
}

function Start-Search($Session) {
    Send-UciCommand $Session 'position startpos'
    Send-UciCommand $Session 'go infinite'
    [void](Read-UciUntil $Session { param($line) $line -match '^info depth [1-9]' } 'active search depth' -ValidateUciOutput)
}

function Stop-Expect-Suppressed($Session, [string]$Description) {
    # An option change stops and suppresses the active generation: isready must
    # answer without any bestmove in between (Read-UciUntil validates the
    # transcript lines it skips, so a stray bestmove fails the test).
    Send-AndExpect $Session 'isready' 'readyok' $Description
}

function Search-Expect-Bestmove($Session, [string]$Position, [string]$Description) {
    Send-UciCommand $Session "position $Position"
    Send-UciCommand $Session 'go depth 2'
    Send-UciCommand $Session 'stop'
    $line = Read-UciUntil $Session { param($candidate) $candidate -match '^bestmove ' } $Description -ValidateUciOutput
    if ($line -notmatch '^bestmove [a-h][1-8][a-h][1-8][nbrq]?( ponder [a-h][1-8][a-h][1-8][nbrq]?)?$') {
        throw "invalid bestmove for $Description`: $line"
    }
    return $line
}

$scratchRoot = Join-Path (Split-Path -Parent $EnginePath) ("option-churn-assets-" + $PID)
New-Item -ItemType Directory -Path $scratchRoot -Force | Out-Null
$badNet = Join-Path $scratchRoot 'bad.nnue'
[System.IO.File]::WriteAllBytes($badNet, [byte[]]::new(32))
$missing = Join-Path $scratchRoot 'definitely-missing'

$session = Start-UciSession -Executable $EnginePath
try {
    Send-AndExpect $session 'uci' 'uciok' 'handshake'
    Send-AndExpect $session 'isready' 'readyok' 'initial readiness'

    # 1. Hash resize during an active search.
    Write-TestProgress 1 10 'Hash resize during active search'
    Start-Search $session
    Send-UciCommand $session 'setoption name Hash value 32'
    Stop-Expect-Suppressed $session 'hash-change readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves e2e4' 'hash-change replacement search')

    # 2. Threads and MultiPV changes during an active search.
    Write-TestProgress 2 10 'Threads and MultiPV changes during active search'
    Start-Search $session
    Send-UciCommand $session 'setoption name Threads value 2'
    Stop-Expect-Suppressed $session 'threads-change readiness'
    Send-UciCommand $session 'setoption name MultiPV value 2'
    Stop-Expect-Suppressed $session 'multipv-change readiness'
    Send-UciCommand $session 'setoption name MultiPV value 1'
    Stop-Expect-Suppressed $session 'multipv-restore readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves d2d4' 'threads/multipv replacement search')

    # 3. Malformed EvalFile swapped in during a search.
    Write-TestProgress 3 10 'Malformed EvalFile swap during active search'
    Start-Search $session
    Send-UciCommand $session "setoption name EvalFile value $badNet"
    Send-AndExpect $session 'isready' 'readyok' 'bad-evalfile readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves g1f3' 'post-bad-evalfile search')

    # 4. BookFile/SyzygyPath churn during a search.
    Write-TestProgress 4 10 'BookFile and SyzygyPath churn during active search'
    Start-Search $session
    Send-UciCommand $session ("setoption name BookFile value " + (Join-Path $missing 'book.bin'))
    Stop-Expect-Suppressed $session 'bookfile-change readiness'
    Send-UciCommand $session "setoption name SyzygyPath value $missing"
    Stop-Expect-Suppressed $session 'syzygypath-change readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves c2c4' 'post-asset-churn search')

    # 5. Burst of Hash resizes while one search is active.
    Write-TestProgress 5 10 'Burst of Hash resizes during active search'
    Start-Search $session
    foreach ($hash in @(8, 16, 24, 48, 64)) {
        Send-UciCommand $session "setoption name Hash value $hash"
    }
    Stop-Expect-Suppressed $session 'hash-burst readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves b1c3' 'post-hash-burst search')

    # 6. Threads=4 with a Hash resize while the search is active (Lazy SMP
    # helper join + TT reallocation race).
    Write-TestProgress 6 10 'Threads=4 with Hash resize during active search'
    Send-UciCommand $session 'setoption name Threads value 4'
    Stop-Expect-Suppressed $session 'threads4 readiness'
    Start-Search $session
    Send-UciCommand $session 'setoption name Hash value 64'
    Stop-Expect-Suppressed $session 'threads4-hash-change readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves e2e4 e7e5' 'threads4-hash replacement search')

    # 7. Option change during a ponder search: the pondering generation must be
    # suppressed and the next real search must answer.
    Write-TestProgress 7 10 'Option change during ponder search'
    Send-UciCommand $session 'setoption name Threads value 1'
    Stop-Expect-Suppressed $session 'threads1 readiness'
    Send-UciCommand $session 'position startpos'
    Send-UciCommand $session 'go ponder depth 1'
    Send-UciCommand $session 'setoption name Hash value 16'
    Stop-Expect-Suppressed $session 'ponder-change readiness'
    [void](Search-Expect-Bestmove $session 'startpos moves d2d4 d7d5' 'post-ponder-change search')

    # 8. Valid EvalFile swap during an active search: the evaluator installs
    # (reported once) and the next search answers legally.
    Write-TestProgress 8 10 'Valid EvalFile swap during active search'
    if (-not [string]::IsNullOrWhiteSpace($env:KOI_NNUE_PATH) -and
        (Test-Path -LiteralPath $env:KOI_NNUE_PATH -PathType Leaf)) {
        $validNet = Join-Path $scratchRoot 'valid-swap.nnue'
        Copy-Item -LiteralPath $env:KOI_NNUE_PATH -Destination $validNet
        Start-Search $session
        Send-UciCommand $session "setoption name EvalFile value $validNet"
        Stop-Expect-Suppressed $session 'valid-evalfile readiness'
        [void](Search-Expect-Bestmove $session 'startpos moves e2e4 e7e5' 'post-valid-evalfile search')
    }

    # 9. Book/RandomSeed options during an active search.  Whether a given
    # option stops the search or only takes effect for the next one, no stray
    # completion is allowed and the replacement search must answer.
    Write-TestProgress 9 10 'Book and RandomSeed options during active search'
    Start-Search $session
    foreach ($bookOption in @(
            'setoption name OwnBook value true',
            'setoption name BookDepth value 8',
            'setoption name BookRandom value true',
            'setoption name BookSafety value false',
            'setoption name RandomSeed value 42')) {
        Send-UciCommand $session $bookOption
        Stop-Expect-Suppressed $session "book-option readiness ($bookOption)"
    }
    [void](Search-Expect-Bestmove $session 'startpos moves g1f3 g8f6' 'post-book-option search')

    # 10. EvalMode, Dynamic Overhead, Contempt, UCI_ShowWDL, and Syzygy50MoveRule
    # churn during an active search.
    Write-TestProgress 10 10 'EvalMode and analysis/time options during active search'
    Start-Search $session
    foreach ($modeOption in @(
            'setoption name EvalMode value hce',
            'setoption name Dynamic Overhead value true',
            'setoption name Contempt value 15',
            'setoption name UCI_ShowWDL value true',
            'setoption name Syzygy50MoveRule value false',
            'setoption name EvalMode value nnue',
            'setoption name Dynamic Overhead value false',
            'setoption name Contempt value 0',
            'setoption name Syzygy50MoveRule value true')) {
        Send-UciCommand $session $modeOption
        Stop-Expect-Suppressed $session "mode-option readiness ($modeOption)"
    }
    [void](Search-Expect-Bestmove $session 'startpos moves c2c4 e7e5' 'post-evalmode-option search')

    Send-UciCommand $session 'quit'
    $transcript = Complete-UciSession $session $false

    $hadValidSwap = Test-Path -LiteralPath (Join-Path $scratchRoot 'valid-swap.nnue')
    $expectedBestmoves = if ($hadValidSwap) { 10 } else { 9 }
    $bestmoves = @($transcript | Where-Object { $_ -match '^bestmove ' })
    if ($bestmoves.Count -ne $expectedBestmoves) {
        throw "option churn must complete exactly its replacement searches, got $($bestmoves.Count) bestmoves (expected $expectedBestmoves)"
    }
    $maxNnueInstallAnnouncements = if ($hadValidSwap) { 2 } else { 1 }
    if (@($transcript | Where-Object { $_ -match '^info string NNUE enabled from' }).Count -gt $maxNnueInstallAnnouncements) {
        throw "EvalFile/EvalMode swaps emitted too many NNUE installation lines (max $maxNnueInstallAnnouncements)"
    }
    if (@($transcript | Where-Object { $_ -ceq 'info string evaluator hce' }).Count -lt 1 -or
        @($transcript | Where-Object { $_ -ceq 'info string evaluator nnue' }).Count -lt 1) {
        throw 'EvalMode churn must report both evaluator hce and evaluator nnue transitions'
    }
    $rejected = @($transcript | Where-Object { $_ -match '^info string EvalFile rejected' })
    if ($rejected.Count -ne 1) {
        throw 'a malformed EvalFile swap must be rejected exactly once'
    }
    Write-Output 'PASS protocol option churn'
}
finally {
    Stop-AllUciSessions
    Remove-Item -LiteralPath $scratchRoot -Recurse -Force -ErrorAction SilentlyContinue
}
