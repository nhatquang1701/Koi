param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Invoke the match harness with the current PowerShell host instead of a
# hardcoded powershell.exe so the test works on hosts that only ship pwsh.
$powerShellExecutable = (Get-Process -Id $PID).Path

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$matchScript = Join-Path $repositoryRoot 'tools/stability/uci_match.ps1'
$binarySuffix = if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' }
$enginePath = (Resolve-Path -LiteralPath $EnginePath).Path
$fixturePath = Join-Path (Split-Path -Parent $enginePath) "uci_match_fixture$binarySuffix"
$replayPath = Join-Path (Split-Path -Parent $enginePath) "koi-replay$binarySuffix"
$defaultOutputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ('koi-task2-default-strength-' + [guid]::NewGuid().ToString('N'))
$outputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ('koi-task2-strength-' + [guid]::NewGuid().ToString('N'))
$upperOutputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ('koi-task2-upper-strength-' + [guid]::NewGuid().ToString('N'))
$midOutputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ('koi-task2-mid-strength-' + [guid]::NewGuid().ToString('N'))

try {
    if (-not (Test-Path -LiteralPath $fixturePath -PathType Leaf)) {
        throw "UCI fixture executable is missing: $fixturePath"
    }
    if (-not (Test-Path -LiteralPath $replayPath -PathType Leaf)) {
        throw "replay executable is missing: $replayPath"
    }

    Write-Output '[1/4] default match without OpponentElo omits UCI_LimitStrength/UCI_Elo'
    $defaultOutput = & $powerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $enginePath -OpponentPath $fixturePath -ReplayPath $replayPath `
        -Depth 1 -Games 1 -MaxPlies 2 -KoiOwnBook false `
        -OutputDirectory $defaultOutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "default match exited with ${LASTEXITCODE}: $($defaultOutput -join ' | ')"
    }
    $defaultJson = @(Get-ChildItem -LiteralPath $defaultOutputDirectory -Filter '*.json' -File)
    $defaultReport = Get-Content -LiteralPath $defaultJson[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $defaultOpponent = @($defaultReport.engines | Where-Object { $_.label -eq 'Opponent' })[0]
    if (@($defaultOpponent.options | Where-Object { $_ -match '^setoption name UCI_(LimitStrength|Elo) value ' }).Count -ne 0) {
        throw 'omitted opponent strength must not send Stockfish strength options.'
    }

    Write-Output '[2/4] explicit OpponentElo=0 enables UCI_LimitStrength and clamps UCI_Elo to 1320'
    $output = & $powerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $enginePath -OpponentPath $fixturePath -ReplayPath $replayPath `
        -Depth 1 -Games 1 -MaxPlies 2 -KoiOwnBook false -OpponentElo 0 `
        -OutputDirectory $outputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "strength match exited with ${LASTEXITCODE}: $($output -join ' | ')"
    }

    $jsonFiles = @(Get-ChildItem -LiteralPath $outputDirectory -Filter '*.json' -File)
    if ($jsonFiles.Count -ne 1) {
        throw 'strength match must create one JSON report.'
    }
    $report = Get-Content -LiteralPath $jsonFiles[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $opponent = @($report.engines | Where-Object { $_.label -eq 'Opponent' })[0]
    $koi = @($report.engines | Where-Object { $_.label -eq 'Koi' })[0]
    if ($opponent.options -notcontains 'setoption name UCI_LimitStrength value true' -or
        $opponent.options -notcontains 'setoption name UCI_Elo value 1320') {
        throw 'explicit zero opponent strength must enable UCI_LimitStrength and clamp UCI_Elo to the lower bound.'
    }
    if (@($koi.options | Where-Object { $_ -match '^setoption name UCI_(LimitStrength|Elo) value ' }).Count -ne 0) {
        throw 'opponent strength options must not be sent to Koi.'
    }

    Write-Output '[3/4] explicit OpponentElo=9999 clamps UCI_Elo to upper bound 3190'
    $upperOut = & $powerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $enginePath -OpponentPath $fixturePath -ReplayPath $replayPath `
        -Depth 1 -Games 1 -MaxPlies 2 -KoiOwnBook false -OpponentElo 9999 `
        -OutputDirectory $upperOutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "upper-clamp match exited with ${LASTEXITCODE}: $($upperOut -join ' | ')"
    }
    $upperJson = @(Get-ChildItem -LiteralPath $upperOutputDirectory -Filter '*.json' -File)
    $upperReport = Get-Content -LiteralPath $upperJson[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $upperOpponent = @($upperReport.engines | Where-Object { $_.label -eq 'Opponent' })[0]
    if ($upperOpponent.options -notcontains 'setoption name UCI_LimitStrength value true' -or
        $upperOpponent.options -notcontains 'setoption name UCI_Elo value 3190') {
        throw 'excessive opponent strength must clamp UCI_Elo to 3190.'
    }

    Write-Output '[4/4] in-range OpponentElo=2150 forwards exact anchor and records report metadata'
    $midOut = & $powerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $enginePath -OpponentPath $fixturePath -ReplayPath $replayPath `
        -Depth 1 -Games 1 -MaxPlies 2 -KoiOwnBook false -OpponentElo 2150 `
        -OutputDirectory $midOutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "mid-range strength match exited with ${LASTEXITCODE}: $($midOut -join ' | ')"
    }
    $midJson = @(Get-ChildItem -LiteralPath $midOutputDirectory -Filter '*.json' -File)
    $midReport = Get-Content -LiteralPath $midJson[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $midOpponent = @($midReport.engines | Where-Object { $_.label -eq 'Opponent' })[0]
    if ($midOpponent.options -notcontains 'setoption name UCI_Elo value 2150' -or
        $midReport.configuration.opponent_limit_strength -ne $true -or
        $midReport.configuration.opponent_elo -ne 2150) {
        throw 'in-range opponent strength must forward UCI_Elo 2150 and record it in report configuration.'
    }

    Write-Output 'PASS stockfish strength option integration'
}
finally {
    foreach ($dir in @($defaultOutputDirectory, $outputDirectory, $upperOutputDirectory, $midOutputDirectory)) {
        if (Test-Path -LiteralPath $dir) {
            for ($cleanupAttempt = 0; $cleanupAttempt -lt 5; ++$cleanupAttempt) {
                try {
                    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction Stop
                    break
                } catch {
                    if ($cleanupAttempt -eq 4) {
                        Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
                    } else {
                        Start-Sleep -Milliseconds 200
                    }
                }
            }
        }
    }
}
