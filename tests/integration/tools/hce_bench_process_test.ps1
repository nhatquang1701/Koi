param(
    [Parameter(Mandatory = $true)]
    [string]$BenchPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $BenchPath -PathType Leaf)) {
    throw "koi-bench executable is missing: $BenchPath"
}

$scratchDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("koi-hce-bench-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratchDirectory -Force | Out-Null
try {
$profilePath = Join-Path $scratchDirectory 'hce-profile.json'
$repeatProfilePath = Join-Path $scratchDirectory 'hce-profile-repeat.json'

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

function Invoke-Bench([string[]]$Arguments, [int]$TimeoutMs = 180000) {
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $BenchPath
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    Set-ProcessStartArguments $startInfo $Arguments
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw 'Unable to start koi-bench.'
    }
    try {
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutMs)) {
            try { $process.Kill($true) } catch { try { $process.Kill() } catch {} }
            $null = $process.WaitForExit(2000)
            throw "koi-bench did not exit within $TimeoutMs ms."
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

Write-Output '[1/4] run koi-bench --hce --depth 3'
$run = Invoke-Bench @('--hce', '--depth', '3', '--profile-json', $profilePath)
if ($run.ExitCode -ne 0) {
    throw "koi-bench --hce exited with $($run.ExitCode): $($run.Stderr)"
}
if ($run.Stderr.Length -ne 0) {
    throw "koi-bench --hce wrote stderr: $($run.Stderr)"
}
$stdout = $run.Stdout

# Every built-in position prints `match 0|1`; enforce a regression threshold on
# the deterministic Threads=1 depth-3 suite rather than an exact count.
Write-Output '[2/4] verify HCE tactical match rate and profile JSON schema'
$matchLines = @($stdout -split "`r?`n" | Where-Object { $_ -match ' match [01]$' })
if ($matchLines.Count -lt 64) {
    throw "koi-bench --hce must report a match result for every suite position (got $($matchLines.Count))."
}
$matches = @($matchLines | Where-Object { $_ -match ' match 1$' }).Count
if ($matches -lt 60) {
    throw "HCE depth-3 tactical match rate regressed: $matches/64 (require at least 60)."
}

if (-not (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
    throw 'koi-bench --hce did not write its profile JSON.'
}
$profile = Get-Content -LiteralPath $profilePath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($profile.schema -cne 'koi-bench-profile-v1' -or
    $profile.evaluator -cne 'hce' -or
    $profile.hce.active -ne $true -or
    $profile.threads -ne 1 -or
    $profile.positions.Count -ne 64) {
    throw 'HCE profile must report koi-bench-profile-v1, evaluator=hce, threads=1, and 64 measured positions.'
}
foreach ($pos in $profile.positions) {
    if ([string]::IsNullOrWhiteSpace($pos.id) -or
        [string]::IsNullOrWhiteSpace($pos.fen) -or
        $pos.limits.depth -ne 3 -or
        $pos.nodes -le 0 -or
        $pos.pv.Count -lt 1 -or
        $pos.pv[0] -notmatch '^[a-h][1-8][a-h][1-8][qrbn]?$') {
        throw "Malformed profile position entry for '$($pos.id)'."
    }
}

Write-Output '[3/4] verify Threads=1 determinism across a repeated subset run'
$repeat = Invoke-Bench @('--hce', '--depth', '3', '--limit', '4', '--profile-json', $repeatProfilePath)
if ($repeat.ExitCode -ne 0 -or $repeat.Stderr.Length -ne 0) {
    throw "koi-bench --hce --limit 4 failed ($($repeat.ExitCode)): $($repeat.Stderr)"
}
$repeatProfile = Get-Content -LiteralPath $repeatProfilePath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($repeatProfile.positions.Count -ne 4) {
    throw "Expected 4 positions with --limit 4, got $($repeatProfile.positions.Count)."
}
for ($i = 0; $i -lt 4; $i++) {
    $a = $profile.positions[$i]
    $b = $repeatProfile.positions[$i]
    if ($a.id -cne $b.id -or
        $a.nodes -ne $b.nodes -or
        $a.qnodes -ne $b.qnodes -or
        $a.score_cp -ne $b.score_cp -or
        $a.pv[0] -cne $b.pv[0]) {
        throw "HCE Threads=1 bench non-determinism on $($a.id): nodes $($a.nodes)/$($b.nodes), move $($a.pv[0])/$($b.pv[0])."
    }
}

Write-Output '[4/4] verify invalid CLI flag rejection'
$badDepth = Invoke-Bench @('--hce', '--depth', '0') 30000
if ($badDepth.ExitCode -eq 0) {
    throw 'koi-bench must reject --depth 0 with a non-zero exit code.'
}
$conflict = Invoke-Bench @('--hce', '--nnue', 'missing.nnue') 30000
if ($conflict.ExitCode -eq 0) {
    throw 'koi-bench must reject --hce together with --nnue.'
}
$dirReport = Invoke-Bench @('--hce', '--depth', '1', '--limit', '1', '--report', $scratchDirectory) 30000
if ($dirReport.ExitCode -ne 2 -or $dirReport.Stderr -notmatch 'not a directory') {
    throw "koi-bench must reject directory --report before running (exit=$($dirReport.ExitCode) stderr=$($dirReport.Stderr))."
}
$collidingPath = Join-Path $scratchDirectory 'collide.json'
$sameOutputs = Invoke-Bench @('--hce', '--depth', '1', '--limit', '1', '--profile-json', $collidingPath, '--report', $collidingPath) 30000
if ($sameOutputs.ExitCode -ne 2 -or $sameOutputs.Stderr -notmatch 'distinct files') {
    throw "koi-bench must reject colliding --profile-json/--report paths (exit=$($sameOutputs.ExitCode) stderr=$($sameOutputs.Stderr))."
}
$fenFixture = Join-Path $scratchDirectory 'input.fen'
$fenText = "start | rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`n"
[System.IO.File]::WriteAllText($fenFixture, $fenText, [System.Text.UTF8Encoding]::new($false))
$overwriteFen = Invoke-Bench @('--hce', '--depth', '1', '--fen-file', $fenFixture, '--report', $fenFixture) 30000
if ($overwriteFen.ExitCode -ne 2 -or $overwriteFen.Stderr -notmatch 'overwrite --fen-file') {
    throw "koi-bench must reject --report aliasing --fen-file (exit=$($overwriteFen.ExitCode) stderr=$($overwriteFen.Stderr))."
}
if ((Get-Content -LiteralPath $fenFixture -Raw -Encoding UTF8) -cne $fenText) {
    throw 'koi-bench modified --fen-file when rejecting in-place --report overwrite.'
}
} finally {
    if (Test-Path -LiteralPath $scratchDirectory) {
        Remove-Item -LiteralPath $scratchDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
