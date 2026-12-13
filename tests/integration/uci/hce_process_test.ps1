param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Import-Module ([System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../support/UciSession.psm1'))) -Force

trap {
    Stop-AllUciSessions
    break
}

$previousEvaluator = $env:KOI_EVALUATOR
$previousAutodetect = $env:KOI_NNUE_AUTODETECT
try {
    # Neither a network nor the HCE's old fallback is needed: the explicit
    # development override must boot the clean evaluator and search legally.
    $env:KOI_EVALUATOR = 'hce'
    $env:KOI_NNUE_AUTODETECT = '0'

    $session = Start-UciSession -Executable $EnginePath
    try {
        Write-TestProgress 1 4 'HCE handshake and readiness'
        Send-UciCommand $session 'uci'
        $uciok = Read-UciUntil -Session $session -Description 'uciok' -Predicate { param($line) $line -eq 'uciok' } -ValidateUciOutput
        if ($uciok -ne 'uciok') {
            throw 'HCE engine did not complete the UCI handshake.'
        }
        Send-UciCommand $session 'isready'
        $readyok = Read-UciUntil -Session $session -Description 'readyok' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput
        if ($readyok -ne 'readyok') {
            throw 'HCE engine did not answer isready.'
        }

        Write-TestProgress 2 4 'HCE depth-4 search and scored info lines'
        Send-UciCommand $session 'setoption name Threads value 1'
        Send-UciCommand $session 'isready'
        [void](Read-UciUntil -Session $session -Description 'readyok after Threads=1' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput)
        Send-UciCommand $session 'position startpos'
        Send-UciCommand $session 'go depth 4'
        $bestmove = Read-UciUntil -Session $session -Description 'bestmove' -Predicate {
            param($line) $line -like 'bestmove *'
        } -ValidateUciOutput
        if ($bestmove -notmatch '^bestmove [a-h][1-8][a-h][1-8][qrbn]?( ponder [a-h][1-8][a-h][1-8][qrbn]?)?$') {
            throw "HCE engine returned an illegal or missing bestmove: '$bestmove'."
        }

        Write-TestProgress 3 4 'HCE Threads=1 determinism across repeated searches'
        Send-UciCommand $session 'ucinewgame'
        Send-UciCommand $session 'isready'
        [void](Read-UciUntil -Session $session -Description 'readyok before run 1' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput)
        Send-UciCommand $session 'position startpos moves e2e4 e7e5'
        Send-UciCommand $session 'go depth 3'
        $firstRun = Read-UciUntil -Session $session -Description 'deterministic run 1' -Predicate {
            param($line) $line -like 'bestmove *'
        } -ValidateUciOutput

        Send-UciCommand $session 'ucinewgame'
        Send-UciCommand $session 'isready'
        [void](Read-UciUntil -Session $session -Description 'readyok before run 2' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput)
        Send-UciCommand $session 'position startpos moves e2e4 e7e5'
        Send-UciCommand $session 'go depth 3'
        $secondRun = Read-UciUntil -Session $session -Description 'deterministic run 2' -Predicate {
            param($line) $line -like 'bestmove *'
        } -ValidateUciOutput
        if ($firstRun -cne $secondRun) {
            throw "HCE Threads=1 search was non-deterministic: '$firstRun' vs '$secondRun'."
        }

        Write-TestProgress 4 4 'EvalMode toggling and clean shutdown'
        # Without an EvalFile, requesting NNUE must keep HCE cleanly and still search.
        Send-UciCommand $session 'setoption name EvalMode value nnue'
        $keptHce = Read-UciUntil -Session $session -Description 'EvalMode nnue requires EvalFile' -Predicate {
            param($line) $line -like 'info string EvalMode nnue requires an EvalFile; keeping HCE*'
        } -ValidateUciOutput
        if (-not $keptHce) {
            throw 'Expected EvalMode nnue without EvalFile to keep HCE.'
        }
        if (-not [string]::IsNullOrWhiteSpace($env:KOI_NNUE_PATH) -and
            (Test-Path -LiteralPath $env:KOI_NNUE_PATH -PathType Leaf)) {
            Send-UciCommand $session "setoption name EvalFile value $($env:KOI_NNUE_PATH)"
            Send-UciCommand $session 'setoption name EvalMode value nnue'
            Send-UciCommand $session 'isready'
            [void](Read-UciUntil -Session $session -Description 'readyok after NNUE switch' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput)
            Send-UciCommand $session 'position startpos'
            Send-UciCommand $session 'go depth 2'
            $nnueMove = Read-UciUntil -Session $session -Description 'NNUE search after switch' -Predicate {
                param($line) $line -like 'bestmove *'
            } -ValidateUciOutput
            if ($nnueMove -notmatch '^bestmove [a-h][1-8][a-h][1-8][qrbn]?( ponder [a-h][1-8][a-h][1-8][qrbn]?)?$') {
                throw "NNUE switch returned illegal bestmove: '$nnueMove'."
            }
            Send-UciCommand $session 'setoption name EvalMode value hce'
            Send-UciCommand $session 'isready'
            [void](Read-UciUntil -Session $session -Description 'readyok after HCE restore' -Predicate { param($line) $line -eq 'readyok' } -ValidateUciOutput)
        }
        Send-UciCommand $session 'position startpos'
        Send-UciCommand $session 'go depth 2'
        $finalMove = Read-UciUntil -Session $session -Description 'final HCE bestmove' -Predicate {
            param($line) $line -like 'bestmove *'
        } -ValidateUciOutput
        if ($finalMove -notmatch '^bestmove [a-h][1-8][a-h][1-8][qrbn]?( ponder [a-h][1-8][a-h][1-8][qrbn]?)?$') {
            throw "Final HCE search returned illegal bestmove: '$finalMove'."
        }

        $transcript = Complete-UciSession -Session $session -SendQuit $true
        if ($transcript -notcontains $uciok) {
            throw 'HCE transcript lost the UCI handshake.'
        }
        $scoredInfo = @($transcript | Where-Object { $_ -match '^info depth [1-9].* score (cp|mate) ' })
        if ($scoredInfo.Count -eq 0) {
            throw 'HCE searches must emit scored info depth lines.'
        }
    } finally {
        Stop-UciSession $session
    }
} finally {
    if ($null -eq $previousEvaluator) {
        Remove-Item Env:\KOI_EVALUATOR -ErrorAction SilentlyContinue
    } else {
        $env:KOI_EVALUATOR = $previousEvaluator
    }
    if ($null -eq $previousAutodetect) {
        Remove-Item Env:\KOI_NNUE_AUTODETECT -ErrorAction SilentlyContinue
    } else {
        $env:KOI_NNUE_AUTODETECT = $previousAutodetect
    }
}
