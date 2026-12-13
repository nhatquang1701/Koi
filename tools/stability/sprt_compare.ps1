param(
    [Parameter(Mandatory = $true)]
    [string]$CandidatePath,
    [Parameter(Mandatory = $true)]
    [string]$BaselinePath,
    [string]$ReplayPath = '',
    [string]$OpeningFile = '',
    [ValidateRange(1, 2147483647)]
    [int]$Nodes = 20000,
    [string]$TimeControl = '',
    # Fixed per-move budget for paired self-play gates (mutually exclusive with
    # -TimeControl; -Nodes is ignored when this is set).
    [ValidateRange(0, 600000)]
    [int]$MovetimeMs = 0,
    [ValidateRange(1, 1000)]
    [int]$Games = 1,
    [int]$MinGames = 20,
    [int]$MaxGames = 32,
    [double]$Elo0 = 0,
    [double]$Elo1 = 5,
    [ValidateRange(1, 64)]
    [int]$Threads = 1,
    [ValidateRange(1, 4096)]
    [int]$Hash = 64,
    [string]$OutputDirectory = 'artifacts/matches/sprt-compare',
    [string]$Label = 'compare',
    [string]$CandidateOptionsJsonPath = '',
    [string]$BaselineOptionsJsonPath = '',
    [string]$NnuePath = '',
    [string]$CandidateNnuePath = '',
    [string]$BaselineNnuePath = '',
    [switch]$Hce,
    [ValidateRange(1, 512)]
    [int]$MaxPlies = 512
)

$binarySuffix = if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' }
if ([string]::IsNullOrWhiteSpace($ReplayPath)) {
    $ReplayPath = Join-Path (Join-Path $PSScriptRoot '../../build/release') "koi-replay$binarySuffix"
}
if ([string]::IsNullOrWhiteSpace($OpeningFile)) {
    $OpeningFile = Join-Path $PSScriptRoot '../../tests/data/openings/openings-curated-32.txt'
}

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Import-Module (Join-Path $PSScriptRoot 'EtaSupport.psm1') -Force

# Combined-bounds LLR thresholds for alpha = beta = 0.05 (the same bounds the
# per-color SPRT runs use), applied to the sum of the two independent colors.
$acceptThreshold = [Math]::Log(19.0)   # ln((1 - beta) / alpha)
$rejectThreshold = -$acceptThreshold

function Get-CombinedSprtResult([double]$WhiteLlr, [double]$BlackLlr,
                                [double]$AcceptThreshold, [double]$RejectThreshold) {
    $llr = $WhiteLlr + $BlackLlr
    $decision = if ($llr -ge $AcceptThreshold) {
        'accept'
    } elseif ($llr -le $RejectThreshold) {
        'reject'
    } else {
        'inconclusive'
    }
    return [pscustomobject]@{ llr = $llr; decision = $decision }
}

function Get-CombinedElo([double]$ScoreRate, [int]$Games) {
    if ($Games -le 0) {
        return 0.0
    }
    if ($ScoreRate -le 0.0) {
        return -3000.0
    }
    if ($ScoreRate -ge 1.0) {
        return 3000.0
    }
    return 400.0 / [Math]::Log(10.0) * [Math]::Log($ScoreRate / (1.0 - $ScoreRate))
}

function Get-MoveSequenceHash {
    param(
        [string]$KoiColor,
        [string[]]$Moves
    )

    if ($Moves.Count -eq 0) {
        return $null
    }
    $payload = "$KoiColor|" + ($Moves -join ' ')
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = $sha256.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($payload))
        return (($digest | ForEach-Object { $_.ToString('x2') }) -join '')
    } finally {
        $sha256.Dispose()
    }
}

function Get-DuplicateGameAnalysis {
    param([object[]]$Games)

    $moveHashes = [System.Collections.Generic.List[string]]::new()
    $emptyMoveGames = 0
    foreach ($game in $Games) {
        if ($null -eq $game.move_hash) {
            ++$emptyMoveGames
        } else {
            $moveHashes.Add([string]$game.move_hash)
        }
    }
    $duplicateGroups = @($moveHashes | Group-Object | Where-Object { $_.Count -gt 1 })
    $distinctGames = @($moveHashes | Sort-Object -Unique).Count + $emptyMoveGames
    return [pscustomobject]@{
        effective_games = $distinctGames
        duplicate_games_detected = ($duplicateGroups.Count -gt 0)
        duplicate_games = ($Games.Count - $distinctGames)
        duplicate_groups = @($duplicateGroups | ForEach-Object {
            [ordered]@{ move_hash = $_.Name; games = $_.Count }
        })
    }
}

function Assert-FileExists([string]$Path, [string]$Description) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description is missing: $Path"
    }
}

Assert-FileExists $CandidatePath 'candidate engine'
Assert-FileExists $BaselinePath 'baseline engine'
Assert-FileExists $ReplayPath 'replay tool'
Assert-FileExists $OpeningFile 'opening file'
if (-not [string]::IsNullOrWhiteSpace($TimeControl) -and $MovetimeMs -gt 0) {
    throw 'Choose -TimeControl or -MovetimeMs, not both.'
}
if (-not [string]::IsNullOrWhiteSpace($TimeControl) -and
    $TimeControl -notmatch '^[1-9][0-9]*\+[0-9]+$') {
    throw "Invalid -TimeControl '$TimeControl'; expected '<minutes>+<increment_sec>' with positive integer minutes (for example '1+0' or '5+3')."
}
if ([string]::IsNullOrWhiteSpace($Label) -or
    $Label -match '[/\\]' -or
    $Label -eq '.' -or $Label -eq '..' -or
    $Label.IndexOfAny([System.IO.Path]::GetInvalidFileNameChars()) -ge 0) {
    throw "Invalid -Label '$Label'; expected a single filename-safe label without path separators."
}
if (Test-Path -LiteralPath $OutputDirectory -PathType Leaf) {
    throw "OutputDirectory points to an existing regular file: $OutputDirectory"
}
if ([double]::IsNaN($Elo0) -or [double]::IsNaN($Elo1) -or
    [double]::IsInfinity($Elo0) -or [double]::IsInfinity($Elo1) -or
    $Elo1 -le $Elo0) {
    throw "SPRT bounds require finite -Elo0 < -Elo1 (got Elo0=$Elo0, Elo1=$Elo1)."
}
if ($Hce -and (-not [string]::IsNullOrWhiteSpace($NnuePath) -or
               -not [string]::IsNullOrWhiteSpace($CandidateNnuePath) -or
               -not [string]::IsNullOrWhiteSpace($BaselineNnuePath))) {
    throw 'Choose -Hce or -NnuePath/-CandidateNnuePath/-BaselineNnuePath, not both.'
}
$effectiveCandidateNnue = if (-not [string]::IsNullOrWhiteSpace($CandidateNnuePath)) { $CandidateNnuePath } else { $NnuePath }
$effectiveBaselineNnue = if (-not [string]::IsNullOrWhiteSpace($BaselineNnuePath)) { $BaselineNnuePath } else { $NnuePath }
if (-not [string]::IsNullOrWhiteSpace($effectiveCandidateNnue)) {
    Assert-FileExists $effectiveCandidateNnue 'candidate NNUE network'
}
if (-not [string]::IsNullOrWhiteSpace($effectiveBaselineNnue)) {
    Assert-FileExists $effectiveBaselineNnue 'baseline NNUE network'
}
$openingCount = @(Get-Content -LiteralPath $OpeningFile -Encoding UTF8 |
    Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' }).Count
if ($openingCount -le 0) {
    throw "Opening file contains no positions: $OpeningFile"
}
$achievablePerColor = $openingCount * $Games
if ($achievablePerColor -ge 2) {
    # Clamp the sequential test into a range where peeking is meaningful; a
    # one-game sample cannot support a sequential decision, so leave the
    # caller's bounds untouched there (the run stays inconclusive).
    if ($MinGames -gt $achievablePerColor) {
        Write-Warning ("MinGames $MinGames exceeds the $achievablePerColor games per colour " +
            "available from $openingCount openings; clamping to the achievable sample.")
        $MinGames = $achievablePerColor
    }
    if ($MaxGames -gt $achievablePerColor) {
        Write-Warning ("MaxGames $MaxGames exceeds the $achievablePerColor games per colour " +
            "available from $openingCount openings; clamping to the achievable sample.")
        $MaxGames = $achievablePerColor
    }
} else {
    Write-Warning ("The opening corpus supplies only $achievablePerColor game(s) per colour; " +
        "the SPRT bounds ($MinGames/$MaxGames) are unreachable and the run can only be inconclusive.")
}
if ($MinGames -lt 2) {
    Write-Warning "MinGames $MinGames is below uci_match.ps1's SprtMinGames minimum (2); clamping to 2."
    $MinGames = 2
}
if ($MaxGames -lt $MinGames) { $MaxGames = $MinGames }
if (-not [string]::IsNullOrWhiteSpace($CandidateOptionsJsonPath)) {
    Assert-FileExists $CandidateOptionsJsonPath 'candidate UCI options JSON'
}
if (-not [string]::IsNullOrWhiteSpace($BaselineOptionsJsonPath)) {
    Assert-FileExists $BaselineOptionsJsonPath 'baseline UCI options JSON'
}

$matchScript = Join-Path $PSScriptRoot 'uci_match.ps1'
Assert-FileExists $matchScript 'match harness'

function Write-SideOptionsJson {
    param(
        [string]$SourceJsonPath,
        [string]$NnueFilePath,
        [string]$DestinationPath,
        [string]$RoleLabel
    )

    if ([string]::IsNullOrWhiteSpace($SourceJsonPath) -and [string]::IsNullOrWhiteSpace($NnueFilePath)) {
        return ''
    }
    $optionsMap = [ordered]@{}
    if (-not [string]::IsNullOrWhiteSpace($SourceJsonPath)) {
        $resolvedSourceJson = (Resolve-Path -LiteralPath $SourceJsonPath).Path
        try {
            $loaded = Get-Content -LiteralPath $resolvedSourceJson -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            throw "${RoleLabel} UCI options JSON is invalid: $resolvedSourceJson ($($_.Exception.Message))"
        }
        if ($null -eq $loaded -or $loaded -isnot [System.Management.Automation.PSCustomObject]) {
            throw "${RoleLabel} UCI options JSON must contain an object: $resolvedSourceJson"
        }
        foreach ($prop in $loaded.PSObject.Properties) {
            if ([string]::IsNullOrWhiteSpace($prop.Name)) {
                throw "${RoleLabel} UCI options JSON contains an empty option name: $resolvedSourceJson"
            }
            $optionsMap[$prop.Name] = $prop.Value
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($NnueFilePath)) {
        $resolvedNnue = (Resolve-Path -LiteralPath $NnueFilePath).Path
        $existingEvalKey = @($optionsMap.Keys | Where-Object { $_ -ieq 'EvalFile' } | Select-Object -First 1)
        if ($existingEvalKey.Count -gt 0) {
            $existingValue = [string]$optionsMap[$existingEvalKey[0]]
            if (-not [string]::IsNullOrWhiteSpace($existingValue) -and $existingValue -ne $resolvedNnue) {
                throw "${RoleLabel} options JSON already specifies EvalFile='$existingValue', conflicting with '$resolvedNnue'."
            }
            $optionsMap.Remove($existingEvalKey[0])
        }
        $optionsMap['EvalFile'] = $resolvedNnue
    }
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    $stage = "$DestinationPath.tmp.$PID.$([guid]::NewGuid().ToString('N'))"
    try {
        [System.IO.File]::WriteAllText($stage, (($optionsMap | ConvertTo-Json -Depth 5) + "`n"), $utf8NoBom)
        Move-Item -LiteralPath $stage -Destination $DestinationPath -Force
    } finally {
        if (Test-Path -LiteralPath $stage -PathType Leaf) {
            Remove-Item -LiteralPath $stage -Force -ErrorAction SilentlyContinue
        }
    }
    return $DestinationPath
}

function Resolve-PsFullPath([string]$Path) {
    return [System.IO.Path]::GetFullPath(
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path))
}

$root = Resolve-PsFullPath (
    Join-Path $OutputDirectory ("{0}-{1}" -f $Label, (Get-Date -Format 'yyyyMMdd-HHmmss-fff')))
New-Item -ItemType Directory -Path $root -Force | Out-Null
$candidateOptionsCopy = Write-SideOptionsJson `
    -SourceJsonPath $CandidateOptionsJsonPath `
    -NnueFilePath $effectiveCandidateNnue `
    -DestinationPath (Join-Path $root 'candidate-options.json') `
    -RoleLabel 'candidate'
$baselineOptionsCopy = Write-SideOptionsJson `
    -SourceJsonPath $BaselineOptionsJsonPath `
    -NnueFilePath $effectiveBaselineNnue `
    -DestinationPath (Join-Path $root 'baseline-options.json') `
    -RoleLabel 'baseline'

function Start-ColorRun([string]$Color) {
    $colorDirectory = Join-Path $root $Color
    # Start-Process joins the argument list with spaces without quoting, so
    # every value is quoted explicitly to survive paths that contain spaces.
    $quote = { param([string]$value) '"' + $value + '"' }
    $arguments = @(
        '-NoProfile', '-File', (& $quote $matchScript),
        '-KoiPath', (& $quote (Resolve-Path -LiteralPath $CandidatePath).Path),
        '-OpponentPath', (& $quote (Resolve-Path -LiteralPath $BaselinePath).Path),
        '-ReplayPath', (& $quote (Resolve-Path -LiteralPath $ReplayPath).Path),
        '-OpeningFile', (& $quote (Resolve-Path -LiteralPath $OpeningFile).Path),
        '-Threads', "$Threads",
        '-Hash', "$Hash",
        '-KoiRandomSeed', '0',
        '-KoiOwnBook', 'false',
        '-OpponentOwnBook', 'false',
        '-MaxPlies', "$MaxPlies",
        '-Games', "$Games",
        '-Sprt', '-SprtElo0', "$Elo0", '-SprtElo1', "$Elo1",
        '-SprtMinGames', "$MinGames", '-SprtMaxGames', "$MaxGames",
        '-RunLabel', 'after', '-KoiColor', $Color,
        '-CompactSearchInfo',
        '-OutputDirectory', (& $quote $colorDirectory)
    )
    if ($TimeControl -ne '') {
        $arguments += @('-TimeControl', (& $quote $TimeControl))
    } elseif ($MovetimeMs -gt 0) {
        $arguments += @('-MovetimeMs', "$MovetimeMs")
    } else {
        $arguments += @('-Nodes', "$Nodes")
    }
    if (-not [string]::IsNullOrWhiteSpace($candidateOptionsCopy)) {
        $arguments += @('-KoiOptionsJsonPath', (& $quote $candidateOptionsCopy))
    }
    if (-not [string]::IsNullOrWhiteSpace($baselineOptionsCopy)) {
        $arguments += @('-OpponentOptionsJsonPath', (& $quote $baselineOptionsCopy))
    }
    $logBase = Join-Path $root $Color
    $powerShellExecutable = (Get-Process -Id $PID).Path
    $startParameters = @{
        FilePath = $powerShellExecutable
        ArgumentList = $arguments
        PassThru = $true
        RedirectStandardOutput = "$logBase.out.log"
        RedirectStandardError = "$logBase.err.log"
    }
    if ($env:OS -eq 'Windows_NT') {
        $startParameters.WindowStyle = 'Hidden'
    }
    return Start-Process @startParameters
}

function Read-ColorResult([string]$Color) {
    $colorDirectory = Join-Path $root $Color
    $json = Get-ChildItem -LiteralPath $colorDirectory -Filter '*.json' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $json) {
        throw "no SPRT result JSON was written for $Color in $colorDirectory"
    }
    $parsed = [System.IO.File]::ReadAllText($json.FullName, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    if ($null -eq $parsed.sprt) {
        throw "SPRT result JSON for $Color has no sprt block: $($json.FullName)"
    }
    return [pscustomobject]@{
        sprt = $parsed.sprt
        games = @($parsed.games)
    }
}

function Read-LatestSprtProgress([string]$LogPath) {
    if (-not (Test-Path -LiteralPath $LogPath -PathType Leaf)) {
        return $null
    }
    try {
        $stream = [System.IO.File]::Open($LogPath, [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            $reader = [System.IO.StreamReader]::new($stream, [System.Text.Encoding]::UTF8)
            $content = $reader.ReadToEnd()
        } finally {
            $stream.Dispose()
        }
        $matches = [regex]::Matches($content, '\[SPRT\] Game (?<games>[0-9]+)/(?<max>[0-9]+) \| \+(?<wins>[0-9]+) =(?<draws>[0-9]+) -(?<losses>[0-9]+) \| Elo: [^\s|]+ \| LLR: (?<llr>-?[0-9]+(?:[.,][0-9]+)?)')
        if ($matches.Count -eq 0) {
            return $null
        }
        $last = $matches[$matches.Count - 1]
        $llrValue = [double]::Parse($last.Groups['llr'].Value.Replace(',', '.'),
            [System.Globalization.CultureInfo]::InvariantCulture)
        return [pscustomobject]@{
            games = [int]$last.Groups['games'].Value
            wins = [int]$last.Groups['wins'].Value
            draws = [int]$last.Groups['draws'].Value
            losses = [int]$last.Groups['losses'].Value
            llr = $llrValue
        }
    } catch {
        return $null
    }
}

Write-Output "sprt-compare: candidate $CandidatePath vs baseline $BaselinePath"
if ($TimeControl -ne '') {
    Write-Output "sprt-compare: fixed time control $TimeControl, $Games game(s) per opening and color"
} elseif ($MovetimeMs -gt 0) {
    Write-Output "sprt-compare: fixed movetime ${MovetimeMs} ms, $Games game(s) per opening and color"
} else {
    Write-Output "sprt-compare: $Nodes nodes, $Games game(s) per opening and color"
}
$whiteProcess = $null
$blackProcess = $null
$hadPreviousEvaluator = Test-Path Env:\KOI_EVALUATOR
$previousEvaluator = $env:KOI_EVALUATOR
try {
    if ($Hce) {
        $env:KOI_EVALUATOR = 'hce'
    }
    $whiteProcess = Start-ColorRun 'white'
    $blackProcess = Start-ColorRun 'black'
    Write-Output "sprt-compare: white pid $($whiteProcess.Id), black pid $($blackProcess.Id)"

    $sprtCompareStartUtc = [DateTime]::UtcNow
    $lastProgressUtc = $sprtCompareStartUtc
    while (-not $whiteProcess.HasExited -or -not $blackProcess.HasExited) {
        if (-not $whiteProcess.HasExited) { [void]$whiteProcess.WaitForExit(250) }
        if (-not $blackProcess.HasExited) { [void]$blackProcess.WaitForExit(250) }
        $now = [DateTime]::UtcNow
        if (($now - $lastProgressUtc).TotalSeconds -ge 15.0 -and (-not $whiteProcess.HasExited -or -not $blackProcess.HasExited)) {
            $lastProgressUtc = $now
            $wp = Read-LatestSprtProgress (Join-Path $root 'white.out.log')
            $bp = Read-LatestSprtProgress (Join-Path $root 'black.out.log')
            if ($null -ne $wp -or $null -ne $bp) {
                $curGames = $(if ($null -ne $wp) { $wp.games } else { 0 }) + $(if ($null -ne $bp) { $bp.games } else { 0 })
                $curWins = $(if ($null -ne $wp) { $wp.wins } else { 0 }) + $(if ($null -ne $bp) { $bp.wins } else { 0 })
                $curDraws = $(if ($null -ne $wp) { $wp.draws } else { 0 }) + $(if ($null -ne $bp) { $bp.draws } else { 0 })
                $curLosses = $(if ($null -ne $wp) { $wp.losses } else { 0 }) + $(if ($null -ne $bp) { $bp.losses } else { 0 })
                $wLlr = if ($null -ne $wp) { $wp.llr } else { 0.0 }
                $bLlr = if ($null -ne $bp) { $bp.llr } else { 0.0 }
                $curCombined = Get-CombinedSprtResult -WhiteLlr $wLlr -BlackLlr $bLlr `
                    -AcceptThreshold $acceptThreshold -RejectThreshold $rejectThreshold
                $curDecision = if ($curGames -ge (2 * $MinGames)) { $curCombined.decision } else { 'running' }
                $curEta = Get-SprtEta -Llr $curCombined.llr -Lower $rejectThreshold -Upper $acceptThreshold `
                    -Games $curGames -MinGames (2 * $MinGames) -MaxGames (2 * $MaxGames) `
                    -ElapsedSeconds ($now - $sprtCompareStartUtc).TotalSeconds -Decision $curDecision
                Write-Output ("sprt-compare: Game {0}/{1} | +{2} ={3} -{4} | LLR {5:F3} [{6:F3}, {7:F3}] | Elapsed {8} | ETA {9}" -f `
                    $curGames, (2 * $MaxGames), $curWins, $curDraws, $curLosses, `
                    $curCombined.llr, $rejectThreshold, $acceptThreshold, $curEta.elapsed_text, $curEta.eta_text)
            }
        }
    }
    $whiteProcess.WaitForExit()
    $blackProcess.WaitForExit()
    if ($whiteProcess.ExitCode -ne 0 -or $blackProcess.ExitCode -ne 0) {
        throw "SPRT color run failed (white exit $($whiteProcess.ExitCode), black exit $($blackProcess.ExitCode)); see $root"
    }
} finally {
    foreach ($proc in @($whiteProcess, $blackProcess)) {
        if ($null -ne $proc) {
            try {
                if (-not $proc.HasExited) {
                    if ($env:OS -eq 'Windows_NT') {
                        & taskkill.exe /PID $proc.Id /T /F 2>$null | Out-Null
                    }
                    if (-not $proc.HasExited) {
                        try { $proc.Kill($true) } catch { try { $proc.Kill() } catch {} }
                    }
                    $null = $proc.WaitForExit(2000)
                }
            } catch {}
            $proc.Dispose()
        }
    }
    if ($Hce) {
        if ($hadPreviousEvaluator) {
            $env:KOI_EVALUATOR = $previousEvaluator
        } else {
            Remove-Item Env:\KOI_EVALUATOR -ErrorAction SilentlyContinue
        }
    }
}

$white = Read-ColorResult 'white'
$black = Read-ColorResult 'black'
$requestedGamesPerOpening = $Games
$combinedGames = [int]$white.sprt.games + [int]$black.sprt.games
$wins = [int]$white.sprt.wins + [int]$black.sprt.wins
$draws = [int]$white.sprt.draws + [int]$black.sprt.draws
$losses = [int]$white.sprt.losses + [int]$black.sprt.losses
$combined = Get-CombinedSprtResult -WhiteLlr ([double]$white.sprt.llr) -BlackLlr ([double]$black.sprt.llr) `
    -AcceptThreshold $acceptThreshold -RejectThreshold $rejectThreshold
$combinedLlr = [double]$combined.llr

# Duplicate-game assertion: a game is identified by the candidate color plus
# the full recorded move sequence, so a color-reversed replay stays a distinct
# game while a repeated (position, color, seed) match collapses to one game.
$gameRecords = [System.Collections.Generic.List[object]]::new()
foreach ($colorResult in @(
    [pscustomobject]@{ color = 'white'; games = $white.games },
    [pscustomobject]@{ color = 'black'; games = $black.games }
)) {
    foreach ($game in @($colorResult.games)) {
        $moves = @($game.moves | ForEach-Object { [string]$_.move })
        $gameRecords.Add([pscustomobject]@{
            koi_color = $colorResult.color
            move_hash = Get-MoveSequenceHash -KoiColor $colorResult.color -Moves $moves
        })
    }
}
$duplicateAnalysis = Get-DuplicateGameAnalysis -Games @($gameRecords)
$playedGames = $gameRecords.Count

Write-Output ("white: {0} games {1}W/{2}D/{3}L elo {4} llr {5} decision {6}" -f `
    $white.sprt.games, $white.sprt.wins, $white.sprt.draws, $white.sprt.losses, $white.sprt.elo, $white.sprt.llr, $white.sprt.decision)
Write-Output ("black: {0} games {1}W/{2}D/{3}L elo {4} llr {5} decision {6}" -f `
    $black.sprt.games, $black.sprt.wins, $black.sprt.draws, $black.sprt.losses, $black.sprt.elo, $black.sprt.llr, $black.sprt.decision)
Write-Output ("sprt-compare: effective_games {0} distinct of {1} played; requested {2} game(s) per opening and color" -f `
    $duplicateAnalysis.effective_games, $playedGames, $requestedGamesPerOpening)
if ($duplicateAnalysis.duplicate_games_detected) {
    Write-Output (("WARNING: duplicate games detected: {0} of {1} games repeat an earlier color+move sequence; " +
        "the combined SPRT evidence is inflated.") -f $duplicateAnalysis.duplicate_games, $playedGames)
    Write-Warning (("sprt-compare: duplicate games detected: {0} of {1} games repeat an earlier color+move sequence; " +
        "effective_games {2}.") -f $duplicateAnalysis.duplicate_games, $playedGames, $duplicateAnalysis.effective_games)
}

$decision = [string]$combined.decision

$score = if ($combinedGames -gt 0) { ([double]$wins + 0.5 * [double]$draws) / [double]$combinedGames } else { 0.0 }
$combinedElo = Get-CombinedElo -ScoreRate $score -Games $combinedGames
Write-Output ("combined: {0} games {1}W/{2}D/{3}L score {4} elo {5} llr {6} decision {7}" -f `
    $combinedGames, $wins, $draws, $losses,
    [Math]::Round($score, 4), [Math]::Round($combinedElo, 1), [Math]::Round($combinedLlr, 3), $decision)
Write-Output "sprt-compare: results under $root"

if ($decision -eq 'accept') { exit 0 }
if ($decision -eq 'reject') { exit 1 }
exit 2
