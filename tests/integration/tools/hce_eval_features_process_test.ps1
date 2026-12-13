param(
    [Parameter(Mandatory = $true)]
    [string]$ToolPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $ToolPath -PathType Leaf)) {
    throw "koi-eval-features executable is missing: $ToolPath"
}

$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ("koi-hce-eval-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch -Force | Out-Null
try {
$inputPath = Join-Path $scratch 'fens.txt'
$outputPath = Join-Path $scratch 'evals.csv'
$limitOutputPath = Join-Path $scratch 'evals-limit.csv'
@(
    '# comment line ignored',
    '',
    '4k3/8/8/4P3/8/8/8/4K3 w - - 0 1;150;e5e6',
    '4k3/8/8/4p3/8/8/8/4K3 w - - 0 1',
    'r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1',
    '4k3/8/8/8/4P3/8/8/4K3 b - - bm Kd7; id "epd-sample";'
) | Set-Content -LiteralPath $inputPath -Encoding ASCII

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

function Invoke-Tool([string[]]$Arguments) {
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $ToolPath
    Set-ProcessStartArguments $startInfo $Arguments
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) { throw 'Unable to start koi-eval-features.' }
    try {
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(30000)) {
            try { $process.Kill($true) } catch { try { $process.Kill() } catch {} }
            $null = $process.WaitForExit(2000)
            throw 'koi-eval-features did not exit within 30000 ms.'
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

Write-Output '[1/4] run koi-eval-features --hce CSV evaluation across FEN/corpus/EPD inputs'
$result = Invoke-Tool @('--hce', '--input', $inputPath, '--output', $outputPath)
if ($result.ExitCode -ne 0) { throw "koi-eval-features --hce failed: $($result.Stderr)" }
if ($result.Stderr.Length -ne 0) { throw "koi-eval-features --hce wrote stderr: $($result.Stderr)" }
$rows = @(Get-Content -LiteralPath $outputPath -Encoding UTF8)
if ($rows.Count -ne 5 -or $rows[0] -cne 'fen,label_cp,hce_cp') {
    throw "HCE eval CSV is malformed: $($rows -join ' | ')"
}
$firstCols = $rows[1] -split ','
if ($firstCols[1] -cne '150') {
    throw "Expected echoed corpus label_cp '150', got '$($firstCols[1])'."
}
$scores = @($rows | Select-Object -Skip 1 | ForEach-Object { [int](($_ -split ',')[2]) })
if ($scores.Count -ne 4 -or ($scores | ForEach-Object { [Math]::Abs($_) -lt 99000 }).Contains($false)) {
    throw "HCE eval CSV scores are outside the expected range: $($scores -join ', ')"
}
if ($scores[0] -le 0) {
    throw "Expected white extra pawn position to evaluate positive, got $($scores[0])."
}
if ($scores[1] -ge 0) {
    throw "Expected black extra pawn position (White to move) to evaluate negative, got $($scores[1])."
}
if ($scores[3] -ge 0) {
    throw "Expected EPD position (Black to move, White up a pawn) to evaluate negative for side to move, got $($scores[3])."
}

Write-Output '[2/4] verify --limit 1 caps emitted CSV rows'
$limited = Invoke-Tool @('--hce', '--input', $inputPath, '--output', $limitOutputPath, '--limit', '1')
if ($limited.ExitCode -ne 0 -or $limited.Stderr.Length -ne 0) {
    throw "koi-eval-features --limit 1 failed: $($limited.Stderr)"
}
$limitRows = @(Get-Content -LiteralPath $limitOutputPath -Encoding UTF8)
if ($limitRows.Count -ne 2 -or $limitRows[0] -cne 'fen,label_cp,hce_cp') {
    throw "Expected header + 1 row with --limit 1, got $($limitRows.Count) rows."
}

Write-Output '[3/4] verify --help and --version succeed cleanly'
$help = Invoke-Tool @('--help')
$ver = Invoke-Tool @('--version')
if ($help.ExitCode -ne 0 -or $help.Stdout -notmatch 'usage: koi-eval-features') {
    throw "koi-eval-features --help failed ($($help.ExitCode))."
}
if ($ver.ExitCode -ne 0 -or $ver.Stdout -notmatch '^koi-eval-features ') {
    throw "koi-eval-features --version failed ($($ver.ExitCode))."
}

Write-Output '[4/4] verify invalid arguments and missing input file fail closed'
$conflict = Invoke-Tool @('--hce', '--nnue', 'missing.nnue')
if ($conflict.ExitCode -eq 0) {
    throw 'koi-eval-features must reject --hce together with --nnue.'
}
$zeroLimit = Invoke-Tool @('--hce', '--limit', '0')
if ($zeroLimit.ExitCode -eq 0) {
    throw 'koi-eval-features must reject --limit 0.'
}
$missingInput = Invoke-Tool @('--hce', '--input', (Join-Path $scratch 'does-not-exist.txt'))
if ($missingInput.ExitCode -eq 0) {
    throw 'koi-eval-features must exit non-zero for a missing --input file.'
}
$dirInput = Invoke-Tool @('--hce', '--input', $scratch)
if ($dirInput.ExitCode -ne 2 -or $dirInput.Stderr -notmatch 'directory') {
    throw "koi-eval-features must reject a directory as --input (exit=$($dirInput.ExitCode), stderr=$($dirInput.Stderr))."
}
$dirOutput = Invoke-Tool @('--hce', '--input', $inputPath, '--output', $scratch)
if ($dirOutput.ExitCode -ne 2 -or $dirOutput.Stderr -notmatch 'directory') {
    throw "koi-eval-features must reject a directory as --output (exit=$($dirOutput.ExitCode), stderr=$($dirOutput.Stderr))."
}
$beforeInPlace = Get-Content -LiteralPath $inputPath -Raw -Encoding UTF8
$samePath = Invoke-Tool @('--hce', '--input', $inputPath, '--output', $inputPath)
if ($samePath.ExitCode -ne 2 -or $samePath.Stderr -notmatch 'different files') {
    throw "koi-eval-features must reject in-place overwrite (exit=$($samePath.ExitCode), stderr=$($samePath.Stderr))."
}
$afterInPlace = Get-Content -LiteralPath $inputPath -Raw -Encoding UTF8
if ($afterInPlace -cne $beforeInPlace) {
    throw 'koi-eval-features must preserve --input contents when rejecting in-place overwrite.'
}
} finally {
    if (Test-Path -LiteralPath $scratch) {
        Remove-Item -LiteralPath $scratch -Recurse -Force -ErrorAction SilentlyContinue
    }
}
