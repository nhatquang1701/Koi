param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Import-Module ([System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '../../support/UciSession.psm1'))) -Force

trap {
    Stop-AllUciSessions
    break
}

$session = Start-UciSession -Executable $EnginePath
try {
    function Read-CompletedPerft($Session, [string]$Label, [int]$ExpectedMoves, [uint64]$ExpectedNodes) {
        $rootMoveCount = 0
        $sumMoveNodes = [uint64]0
        $totalNodes = $null
        while ($null -eq $totalNodes) {
            $line = Read-UciLine $Session "completed $Label perft output"
            if ($line -match '^info string [a-h][1-8][a-h][1-8][nbrq]?: ([0-9]+)$') {
                ++$rootMoveCount
                $sumMoveNodes += [uint64]$Matches[1]
            } elseif ($line -match '^info string Nodes searched: ([0-9]+)$') {
                $totalNodes = [uint64]$Matches[1]
            } elseif ($line -like 'bestmove *') {
                throw 'go perft must not emit bestmove.'
            } else {
                throw "Unexpected $Label perft output: $line"
            }
        }
        if ($rootMoveCount -ne $ExpectedMoves -or $totalNodes -ne $ExpectedNodes -or $sumMoveNodes -ne $ExpectedNodes) {
            throw "$Label perft reported $rootMoveCount root moves, divide sum $sumMoveNodes, total $totalNodes (expected $ExpectedMoves / $ExpectedNodes)."
        }
        $timingLine = Read-UciLine $Session "completed $Label perft timing summary"
        if ($timingLine -notmatch '^info string Time \(ms\): [0-9]+ \| Nodes/second: [0-9]+$') {
            throw "Unexpected $Label perft timing output: $timingLine"
        }
    }

    Write-TestProgress 1 5 'initial handshake and depth-1/depth-2 startpos perft'
    Send-UciCommand $session 'uci'
    while ($true) {
        if ((Read-UciLine $session 'UCI handshake before perft') -ceq 'uciok') {
            break
        }
    }
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'initial readyok before perft') -cne 'readyok') {
        throw 'The engine did not become ready before the perft checks.'
    }

    Send-UciCommand $session 'position startpos'
    Send-UciCommand $session 'go perft 1'
    Read-CompletedPerft $session 'startpos depth 1' 20 20
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'readyok after depth-1 perft') -cne 'readyok') {
        throw 'A completed depth-1 perft did not leave the controller ready.'
    }

    Send-UciCommand $session 'go perft 2'
    Read-CompletedPerft $session 'startpos depth 2' 20 400
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'readyok after depth-2 perft') -cne 'readyok') {
        throw 'A completed depth-2 perft did not leave the controller ready.'
    }

    Write-TestProgress 2 5 'Kiwipete depth-1 perft'
    Send-UciCommand $session 'position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'
    Send-UciCommand $session 'go perft 1'
    Read-CompletedPerft $session 'Kiwipete depth 1' 48 48
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'readyok after Kiwipete perft') -cne 'readyok') {
        throw 'A completed Kiwipete perft did not leave the controller ready.'
    }

    Write-TestProgress 3 5 'invalid standalone perft command arguments ignored safely'
    foreach ($invalidPerft in @('perft 0', 'perft 11', 'perft 1 extra')) {
        Send-UciCommand $session $invalidPerft
        $ignored = Read-UciLine $session "ignored output for $invalidPerft"
        if ($ignored -notlike 'info string perft ignored *') {
            throw "Expected ignored diagnostic for '$invalidPerft', got: $ignored"
        }
    }
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'readyok after invalid perft commands') -cne 'readyok') {
        throw 'Invalid standalone perft commands did not leave the controller ready.'
    }

    Write-TestProgress 4 5 'depth-10 perft responsiveness to isready and stop'
    Send-UciCommand $session 'position startpos'
    Send-UciCommand $session 'go perft 10'
    Send-UciCommand $session 'isready'

    # Depth 10 keeps the perft worker occupied long enough to prove that the
    # protocol loop can still answer readiness. The old inline implementation
    # blocks here; stop the child through the trap if it does.
    $readyTask = $session.Process.StandardOutput.ReadLineAsync()
    if (-not $readyTask.Wait(1500)) {
        throw 'isready was blocked by go perft instead of returning promptly.'
    }
    if ($readyTask.GetAwaiter().GetResult() -cne 'readyok') {
        throw 'Expected readyok while the perft worker was active.'
    }

    Send-UciCommand $session 'stop'
    Send-UciCommand $session 'isready'
    if ((Read-UciLine $session 'readyok after stopping perft') -cne 'readyok') {
        throw 'The controller did not join the stopped perft worker.'
    }

    Write-TestProgress 5 5 'shutdown and perft transcript validation'
    Send-UciCommand $session 'quit'
    $lines = @(Complete-UciSession $session $false)
    if (@($lines | Where-Object { $_ -like 'bestmove *' }).Count -ne 0) {
        throw 'go perft must not emit bestmove.'
    }
    if (@($lines | Where-Object { $_ -like 'info string Nodes searched:*' }).Count -ne 3) {
        throw 'Only the three completed perfts may publish a node total.'
    }
    if (@($lines | Where-Object { $_ -like 'info string Time (ms):*' }).Count -ne 3) {
        throw 'Only the three completed perfts may publish a timing summary.'
    }
    $reportedRootMoves = @($lines | Where-Object {
        $_ -match '^info string [a-h][1-8][a-h][1-8][nbrq]?: [0-9]+$'
    })
    if ($reportedRootMoves.Count -ne 88) {
        throw "A cancelled perft published root-move output; expected 88 completed divide rows (20+20+48), got $($reportedRootMoves.Count)."
    }
    Write-Output 'go perft remained responsive to isready and stop.'
} finally {
    Stop-UciSession $session
}
