param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

# GUI-disconnect robustness: a crashed GUI closes our stdout while the engine
# is searching.  Protocol writes must fail silently (no SIGPIPE termination on
# POSIX, no crash on Windows), and `stop`/`quit` must still drive a clean exit.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$TimeoutMilliseconds = 15000
$script:Processes = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()

function Stop-ProcessTreeSafely($Process) {
    if ($null -eq $Process) {
        return
    }
    try {
        if (-not $Process.HasExited) {
            if ($env:OS -eq 'Windows_NT') {
                & taskkill.exe /PID $Process.Id /T /F 2>$null | Out-Null
            }
            if (-not $Process.HasExited) {
                try { $Process.Kill($true) } catch {
                    try { $Process.Kill() } catch {}
                }
            }
            $null = $Process.WaitForExit(2000)
        }
    } catch [System.ObjectDisposedException], [System.InvalidOperationException] {
    }
}

trap {
    foreach ($process in $script:Processes) {
        Stop-ProcessTreeSafely $process
        try { $process.Dispose() } catch {}
    }
    break
}

function Start-EngineProcess {
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $EnginePath
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardInput = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    if ($null -ne $startInfo.PSObject.Properties['StandardInputEncoding']) {
        $startInfo.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
    }
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw "unable to start $EnginePath"
    }
    $script:Processes.Add($process)
    return $process
}

function Complete-BrokenPipeCase($Process, [string]$Label) {
    if (-not $Process.WaitForExit($TimeoutMilliseconds)) {
        Stop-ProcessTreeSafely $Process
        throw "$Label did not exit after a closed stdout pipe"
    }
    $diagnostics = $Process.StandardError.ReadToEnd()
    if ($Process.ExitCode -ne 0) {
        throw "$Label exited with $($Process.ExitCode) after the GUI disconnected"
    }
    if ($diagnostics.Length -ne 0) {
        throw "$Label wrote stderr after the GUI disconnected: $diagnostics"
    }
}

Import-Module ([System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '../../support/MatchSupport.psm1'))) -Force

# 1. Mid-search disconnect: wait for the first depth info line so the search
# worker is provably emitting to stdout, then close stdout mid-search.
Write-TestProgress 1 4 'mid-search disconnect'
$midSearch = Start-EngineProcess
$midSearch.StandardInput.WriteLine('uci')
$midSearch.StandardInput.WriteLine('isready')
$midSearch.StandardInput.WriteLine('position startpos')
$midSearch.StandardInput.WriteLine('go infinite')
$midSearch.StandardInput.Flush()
$midDeadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMilliseconds)
$midInfoSeen = $false
while (-not $midInfoSeen) {
    $remainingMs = [int][Math]::Ceiling(($midDeadline - [DateTime]::UtcNow).TotalMilliseconds)
    if ($remainingMs -le 0) {
        Stop-ProcessTreeSafely $midSearch
        throw 'mid-search disconnect did not observe an info depth line before timeout'
    }
    $lineTask = $midSearch.StandardOutput.ReadLineAsync()
    if (-not $lineTask.Wait($remainingMs)) {
        Stop-ProcessTreeSafely $midSearch
        throw 'mid-search disconnect did not observe an info depth line before timeout'
    }
    $line = $lineTask.GetAwaiter().GetResult()
    if ($null -eq $line) {
        throw 'mid-search disconnect reached EOF before observing an info depth line'
    }
    if ($line -match '^info depth [1-9]') {
        $midInfoSeen = $true
    }
}
$midSearch.StandardOutput.Close()
$midSearch.StandardInput.WriteLine('stop')
$midSearch.StandardInput.WriteLine('quit')
$midSearch.StandardInput.Flush()
$midSearch.StandardInput.Close()
Complete-BrokenPipeCase $midSearch 'mid-search disconnect'
$midSearch.Dispose()

# 2. Disconnect before the handshake even completes.
Write-TestProgress 2 4 'early disconnect'
$early = Start-EngineProcess
$early.StandardOutput.Close()
$early.StandardInput.WriteLine('uci')
$early.StandardInput.WriteLine('isready')
$early.StandardInput.WriteLine('quit')
$early.StandardInput.Flush()
$early.StandardInput.Close()
Complete-BrokenPipeCase $early 'early disconnect'
$early.Dispose()

# 3. Closed stderr read end: trigger a diagnostic (invalid FEN) and require a
# clean exit; POSIX SIGPIPE must stay ignored and Windows must fail closed.
Write-TestProgress 3 4 'closed stderr diagnostic'
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $EnginePath
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardInput = $true
$startInfo.RedirectStandardOutput = $false
$startInfo.RedirectStandardError = $true
if ($null -ne $startInfo.PSObject.Properties['StandardInputEncoding']) {
    $startInfo.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
}
$startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
$stderrClosed = [System.Diagnostics.Process]::new()
$stderrClosed.StartInfo = $startInfo
if (-not $stderrClosed.Start()) {
    throw "unable to start $EnginePath for the stderr test"
}
$script:Processes.Add($stderrClosed)
$stderrClosed.StandardError.Close()
$stderrClosed.StandardInput.WriteLine('uci')
$stderrClosed.StandardInput.WriteLine('position fen definitely-not-a-fen')
$stderrClosed.StandardInput.WriteLine('quit')
$stderrClosed.StandardInput.Flush()
$stderrClosed.StandardInput.Close()
if (-not $stderrClosed.WaitForExit($TimeoutMilliseconds)) {
    Stop-ProcessTreeSafely $stderrClosed
    throw 'engine hung after a written diagnostic with stderr closed'
}
if ($stderrClosed.ExitCode -ne 0) {
    throw "engine exited with $($stderrClosed.ExitCode) after a written diagnostic with stderr closed"
}
$stderrClosed.Dispose()

# 4. Slow-consumer backpressure: the GUI does not drain stdout for a few
# seconds while the engine emits high-volume MultiPV analysis; the engine may
# block on the pipe, but must recover after the drain starts and still answer
# stop/quit cleanly with exactly one bestmove and empty stderr.
Write-TestProgress 4 4 'slow-consumer backpressure'
$slowStartInfo = [System.Diagnostics.ProcessStartInfo]::new()
$slowStartInfo.FileName = $EnginePath
$slowStartInfo.UseShellExecute = $false
$slowStartInfo.CreateNoWindow = $true
$slowStartInfo.RedirectStandardInput = $true
$slowStartInfo.RedirectStandardOutput = $true
$slowStartInfo.RedirectStandardError = $true
if ($null -ne $slowStartInfo.PSObject.Properties['StandardInputEncoding']) {
    $slowStartInfo.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
}
$slowStartInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
$slowStartInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
$slow = [System.Diagnostics.Process]::new()
$slow.StartInfo = $slowStartInfo
if (-not $slow.Start()) {
    throw "unable to start $EnginePath for the backpressure test"
}
$script:Processes.Add($slow)
$slowErrTask = $slow.StandardError.ReadToEndAsync()
$slow.StandardInput.WriteLine('uci')
$slow.StandardInput.WriteLine('isready')
$slow.StandardInput.WriteLine('setoption name MultiPV value 20')
$slow.StandardInput.WriteLine('position startpos')
$slow.StandardInput.WriteLine('go infinite')
$slow.StandardInput.Flush()
# Deliberately leave stdout undrained long enough for the pipe to fill.
Start-Sleep -Milliseconds 3000
$slow.StandardInput.WriteLine('stop')
$slow.StandardInput.Flush()
# Drain stdout until stop completes with bestmove before sending quit so a loaded
# CI host cannot race quit ahead of bestmove publication.
$drainDeadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMilliseconds)
$bestmoveSeen = $false
while (-not $bestmoveSeen) {
    $remainingMs = [int][Math]::Ceiling(($drainDeadline - [DateTime]::UtcNow).TotalMilliseconds)
    if ($remainingMs -le 0) {
        Stop-ProcessTreeSafely $slow
        throw 'slow-consumer drain did not produce a legal bestmove before timeout'
    }
    $lineTask = $slow.StandardOutput.ReadLineAsync()
    if (-not $lineTask.Wait($remainingMs)) {
        Stop-ProcessTreeSafely $slow
        throw 'slow-consumer drain did not produce a legal bestmove before timeout'
    }
    $line = $lineTask.GetAwaiter().GetResult()
    if ($null -eq $line) {
        break
    }
    if ($line -match '^bestmove [a-h][1-8][a-h][1-8][nbrq]?( ponder [a-h][1-8][a-h][1-8][nbrq]?)?$') {
        $bestmoveSeen = $true
    }
}
$slow.StandardInput.WriteLine('quit')
$slow.StandardInput.Flush()
$slow.StandardInput.Close()
$null = $slow.StandardOutput.ReadToEndAsync().GetAwaiter().GetResult()
if (-not $slow.WaitForExit($TimeoutMilliseconds)) {
    Stop-ProcessTreeSafely $slow
    throw 'engine hung while a slow consumer drained its stdout'
}
$slowErr = $slowErrTask.GetAwaiter().GetResult()
if ($slow.ExitCode -ne 0) {
    throw "engine exited with $($slow.ExitCode) after slow-consumer drain"
}
if ($slowErr.Length -ne 0) {
    throw "slow-consumer drain produced stderr: $slowErr"
}
if (-not $bestmoveSeen) {
    throw 'slow-consumer drain did not produce a legal bestmove'
}
$slow.Dispose()

Write-Output 'PASS protocol broken pipe'
