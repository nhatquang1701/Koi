param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Import-Module ([System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../support/UciSession.psm1'))) -Force

function Get-HardSafetyMilliseconds {
    param([int]$RemainingMs)

    $overhead = 30
    $doubled = (2 * $overhead) + 15
    $fraction = [Math]::Min(50, [int]($RemainingMs / 20))
    return [Math]::Max($doubled, $fraction)
}

$session = $null
try {
    $session = Start-UciSession -Executable $EnginePath

    Send-UciCommand -Session $session -Command 'uci'
    $null = Read-UciUntil -Session $session -Predicate { param($line) $line -eq 'uciok' } `
        -Description 'the engine to answer uci with uciok'

    Send-UciCommand -Session $session -Command 'isready'
    $null = Read-UciUntil -Session $session -Predicate { param($line) $line -eq 'readyok' } `
        -Description 'the engine to answer isready with readyok'

    # A single timed move: the engine must answer with bestmove and must leave the
    # safety margin on the clock, otherwise it would flag in a real game.
    function Invoke-TimedMove {
        param($Session, [int]$RemainingMs, [int]$IncrementMs, [string]$Label)

        Send-UciCommand -Session $Session -Command 'position startpos'
        $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
        Send-UciCommand -Session $Session -Command (
            "go wtime $RemainingMs btime $RemainingMs winc $IncrementMs binc $IncrementMs")
        $line = Read-UciUntil -Session $Session -Predicate { param($value) $value.StartsWith('bestmove') } `
            -Description "the engine to answer $Label with a bestmove"
        $stopwatch.Stop()

        return [pscustomobject]@{
            ElapsedMs = $stopwatch.ElapsedMilliseconds
            Line      = $line
        }
    }

    # 6+1 is the control that lost on time before the fix.
    Write-TestProgress 1 8 '6+1 clock safety (8 moves)'
    $remaining = 6000
    $increment = 1000
    for ($move = 1; $move -le 8; $move++) {
        $safety = Get-HardSafetyMilliseconds -RemainingMs $remaining
        $result = Invoke-TimedMove -Session $session -RemainingMs $remaining -IncrementMs $increment `
            -Label "6+1 move $move"
        if ($result.ElapsedMs -ge ($remaining - $safety)) {
            throw ("6+1 move $move spent $($result.ElapsedMs) ms with $remaining ms on the clock; " +
                "the safety margin of $safety ms was violated.")
        }
        $remaining = $remaining - $result.ElapsedMs + $increment
        if ($remaining -le 0) {
            throw "the 6+1 clock reached $remaining ms after move $move."
        }
    }

    # 1+0 is the tightest increment-less control.
    Write-TestProgress 2 8 '1+0 clock safety (12 moves)'
    $remaining = 1000
    for ($move = 1; $move -le 12; $move++) {
        $safety = Get-HardSafetyMilliseconds -RemainingMs $remaining
        $result = Invoke-TimedMove -Session $session -RemainingMs $remaining -IncrementMs 0 `
            -Label "1+0 move $move"
        if ($result.ElapsedMs -ge ($remaining - $safety)) {
            throw ("1+0 move $move spent $($result.ElapsedMs) ms with $remaining ms on the clock; " +
                "the safety margin of $safety ms was violated.")
        }
        $remaining = $remaining - $result.ElapsedMs
        if ($remaining -le 0) {
            throw "the 1+0 clock reached $remaining ms after move $move."
        }
    }

    # An explicit movetime must be honoured without overrunning.
    Write-TestProgress 3 8 'explicit movetime 500 bound'
    Send-UciCommand -Session $session -Command 'position startpos'
    $priorLineCount = $session.Lines.Count
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    Send-UciCommand -Session $session -Command 'go movetime 500'
    $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('bestmove') } `
        -Description 'a bestmove after go movetime 500'
    $stopwatch.Stop()
    $reportedTimeMatch = $null
    for ($i = $session.Lines.Count - 1; $i -ge $priorLineCount; --$i) {
        if ($session.Lines[$i] -match '\btime\s+([0-9]+)\b') {
            $reportedTimeMatch = [int]$Matches[1]
            break
        }
    }
    if ($null -ne $reportedTimeMatch -and $reportedTimeMatch -ge 500) {
        throw "a go movetime 500 search reported internal time $reportedTimeMatch ms."
    }
    # Explicit movetime keeps a 25 ms teardown/safety margin (475 ms internal
    # budget), so PowerShell pipe wakeup + Windows timer-tick scheduling jitter
    # can cross 500 ms by a few milliseconds on busy runners; cap wall clock at
    # 550 ms while enforcing the < 500 ms check on the engine's reported clock.
    if ($stopwatch.ElapsedMilliseconds -ge 550) {
        throw "a go movetime 500 search took $($stopwatch.ElapsedMilliseconds) ms."
    }

    # Slow Mover tunes clock allocation; it must not extend a movetime request.
    Write-TestProgress 4 8 'Slow Mover 300 with movetime 300'
    Send-UciCommand -Session $session -Command 'setoption name Slow Mover value 300'
    Send-UciCommand -Session $session -Command 'position startpos'
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    Send-UciCommand -Session $session -Command 'go movetime 300'
    $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('bestmove') } `
        -Description 'a bestmove after go movetime 300 with Slow Mover 300'
    $stopwatch.Stop()
    Send-UciCommand -Session $session -Command 'setoption name Slow Mover value 100'
    if ($stopwatch.ElapsedMilliseconds -ge 500) {
        throw "Slow Mover 300 extended a go movetime 300 search to $($stopwatch.ElapsedMilliseconds) ms."
    }

    # Fixed-depth searches are not governed by the clock and must stay fast.
    Write-TestProgress 5 8 'fixed-depth search bound'
    Send-UciCommand -Session $session -Command 'position startpos'
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    Send-UciCommand -Session $session -Command 'go depth 2'
    $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('bestmove') } `
        -Description 'a bestmove after go depth 2'
    $stopwatch.Stop()
    if ($stopwatch.ElapsedMilliseconds -gt 5000) {
        throw "a go depth 2 search took $($stopwatch.ElapsedMilliseconds) ms."
    }

    # Mixed depth/node and clock limits: depth and nodes stay strict upper
    # bounds, but a supplied clock must still bound the search. Before the fix
    # these commands ignored the clock entirely and ran for several seconds.
    Write-TestProgress 6 8 'mixed depth/node and clock limits'
    foreach ($mixed in @(
            @{ Command = 'go depth 6 wtime 200 btime 200'; Label = 'go depth 6 with a 200 ms clock' },
            @{ Command = 'go nodes 2000000 wtime 200 btime 200'; Label = 'go nodes 2000000 with a 200 ms clock' })) {
        Send-UciCommand -Session $session -Command 'position startpos'
        $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
        Send-UciCommand -Session $session -Command $mixed.Command
        $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('bestmove') } `
            -Description "a bestmove after $($mixed.Label)"
        $stopwatch.Stop()
        if ($stopwatch.ElapsedMilliseconds -gt 1500) {
            throw "$($mixed.Label) took $($stopwatch.ElapsedMilliseconds) ms; the clock guard did not fire."
        }
    }

    # A ponderhit must always be answered with a bestmove. The controller used to
    # stop the ponder search and return silently when its prediction could not be
    # validated, which leaves the GUI waiting and flags the engine.
    Write-TestProgress 7 8 'ponderhit conversion time bound'
    Send-UciCommand -Session $session -Command 'setoption name Ponder value true'
    Send-UciCommand -Session $session -Command 'position startpos moves e2e4'
    Send-UciCommand -Session $session -Command 'go ponder wtime 2500 btime 2500 winc 0 binc 0'
    $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('info depth ') } `
        -Description 'an info line during the ponder search'
    Send-UciCommand -Session $session -Command 'ponderhit'
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $null = Read-UciUntil -Session $session -Predicate { param($value) $value.StartsWith('bestmove') } `
        -Description 'a bestmove after ponderhit'
    $stopwatch.Stop()
    # The converted search runs against a 2500 ms clock; answering after more
    # than 2 s would already be a flag risk in a real game.
    if ($stopwatch.ElapsedMilliseconds -gt 2000) {
        throw "a ponderhit took $($stopwatch.ElapsedMilliseconds) ms to answer."
    }

    # Simulated Lichess WAN sudden-death stress: 300 ms per-move network RTT
    # deducted on every move from an 8 s sudden-death clock (15 moves = 4500 ms
    # of pure RTT). With Move Overhead 250 + Dynamic Overhead, Koi must learn
    # the WAN RTT, keep per-move budgets tightly tapered, and finish with
    # positive remaining clock and zero time forfeits.
    Write-TestProgress 8 8 'simulated Lichess WAN 300ms RTT sudden-death (15 moves)'
    Send-UciCommand -Session $session -Command 'ucinewgame'
    Send-UciCommand -Session $session -Command 'setoption name Move Overhead value 250'
    Send-UciCommand -Session $session -Command 'setoption name Dynamic Overhead value true'
    Send-UciCommand -Session $session -Command 'isready'
    $null = Read-UciUntil -Session $session -Predicate { param($line) $line -eq 'readyok' } `
        -Description 'readyok after WAN overhead setup'

    $wanRemaining = 8000
    $wanRttMs = 300
    for ($move = 1; $move -le 15; $move++) {
        $result = Invoke-TimedMove -Session $session -RemainingMs $wanRemaining -IncrementMs 0 `
            -Label "WAN 8+0 300ms RTT move $move"
        $wanRemaining = $wanRemaining - $result.ElapsedMs - $wanRttMs
        if ($wanRemaining -le 0) {
            throw ("Simulated WAN 8+0 (300 ms RTT) forfeited on move $move " +
                "(elapsed=$($result.ElapsedMs) ms, remaining=$wanRemaining ms).")
        }
    }

    Write-Output 'Time safety UCI transcript passed.'
}
finally {
    if ($null -ne $session) {
        Stop-UciSession -Session $session
    }
}
