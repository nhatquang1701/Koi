[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$KoiPath,

    [Parameter(Mandatory = $true)]
    [string]$OpponentPath,

    [string]$ReplayPath,

    [string]$FenFile,

    [string]$OpeningFile,

    [ValidatePattern('^[1-9][0-9]*\+[0-9]+$')]
    [string]$TimeControl,

    [string]$OutputDirectory = '',

    # Long SPRT runs can emit hundreds of info lines per search. Compact mode
    # records only the final parsed evaluation plus semantic info-string
    # diagnostics in each move record.
    [switch]$CompactSearchInfo,

    # Optional release-package provenance. Supply both the extracted
    # package.json and the exact archive from which it came.
    [string]$PackageManifestPath = '',

    [string]$PackageArchivePath = '',

    [ValidateRange(1, 64)]
    [int]$Depth = 4,

    # Games per position. Each game derives its own RandomSeed from the base
    # seed (-KoiRandomSeed, or a KoiOptions RandomSeed) plus the game index.
    [ValidateRange(1, 100000)]
    [int]$Games = 1,

    [ValidateRange(0, 600000)]
    [int]$MovetimeMs = 0,

    [uint64]$Nodes = 0,

    [uint64]$KoiRandomSeed = 1,

    [ValidateSet('true', 'false', '1', '0')]
    [string]$KoiOwnBook = 'false',

    [string]$KoiBookFile = 'book.bin',

    [ValidateRange(0, 40)]
    [int]$KoiBookDepth = 16,

    [ValidateSet('true', 'false', '1', '0')]
    [string]$KoiBookRandom = 'false',

    # Additional Koi setoption lines, e.g. @{ EvalFile = 'C:\nets\koi.nnue' }.
    # Keys are sent sorted so transcripts stay reproducible.
    [hashtable]$KoiOptions = @{},

    [string]$KoiOptionsJsonPath = '',

    # Optional evaluator attestation. For nnue-v4..nnue-v14 pass an existing
    # network with -KoiEvalFile. Existing KoiOptions EvalFile remains supported.
    [ValidateSet('classical', 'nnue-v4', 'nnue-v5', 'nnue-v6', 'nnue-v8', 'nnue-v9', 'nnue-v10', 'nnue-v11', 'nnue-v12', 'nnue-v13', 'nnue-v14')]
    [string]$KoiEvaluatorMode = 'classical',

    [string]$KoiEvalFile = '',

    # Additional opponent setoption lines, e.g. @{ EvalFile = 'C:\nets\koi.nnue' }.
    # Keys are sent sorted so transcripts stay reproducible.
    [hashtable]$OpponentOptions = @{},

    [string]$OpponentOptionsJsonPath = '',

    [ValidatePattern('^(?:true|false|1|0)?$')]
    [string]$OpponentOwnBook = '',

    [ValidateRange(1, 64)]
    [int]$Threads = 1,

    [ValidateRange(1, 4096)]
    [int]$Hash = 16,

    [Alias('StockfishElo')]
    [Nullable[int]]$OpponentElo,

    [ValidateRange(1, 512)]
    [int]$MaxPlies = 512,

    [ValidateRange(1000, 60000)]
    [int]$TimeoutMilliseconds = 5000,

    [ValidateSet('white', 'black')]
    [string]$KoiColor = 'white',

    # Alternate Koi's color between paired games: the second game of each pair
    # plays the opposite color. Every game still derives its own RandomSeed, so
    # repeated games on one position are never byte-identical.
    [switch]$PairedColors,

    [ValidatePattern('^[^\s]+$')]
    [string]$BatchId = 'batch-00',

    [ValidateSet('measurement', 'before', 'after')]
    [string]$RunLabel = 'measurement',

    # Sequential testing. When enabled the match stops as soon as the LLR
    # crosses a bound (or reaches -SprtMaxGames) instead of playing every
    # position. -Games still caps games per position, so set it large enough
    # (or use a single position) for the intended sample.
    [switch]$Sprt,

    [ValidateRange(-1000.0, 1000.0)]
    [double]$SprtElo0 = 0.0,

    [ValidateRange(-1000.0, 1000.0)]
    [double]$SprtElo1 = 5.0,

    [ValidateRange(0.001, 0.5)]
    [double]$SprtAlpha = 0.05,

    [ValidateRange(0.001, 0.5)]
    [double]$SprtBeta = 0.05,

    [ValidateRange(2, 100000)]
    [int]$SprtMinGames = 20,

    [ValidateRange(2, 100000)]
    [int]$SprtMaxGames = 2000
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Import-Module (Join-Path $PSScriptRoot 'EtaSupport.psm1') -Force

function Get-FileSha256Hex([string]$Path) {
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($Path)
        try {
            $digest = $sha256.ComputeHash($stream)
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha256.Dispose()
    }
    return ([System.BitConverter]::ToString($digest) -replace '-', '').ToLowerInvariant()
}

function Merge-UciOptionsJson([string]$Path, [hashtable]$Options, [string]$Label) {
    if ([string]::IsNullOrWhiteSpace($Path)) {
        return
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Label UCI options JSON is missing: $Path"
    }
    try {
        $document = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        throw "$Label UCI options JSON is invalid: $Path ($($_.Exception.Message))"
    }
    if ($null -eq $document -or $document -is [string] -or $document -is [System.Array]) {
        throw "$Label UCI options JSON must contain an object: $Path"
    }
    foreach ($property in $document.PSObject.Properties) {
        if ([string]::IsNullOrWhiteSpace($property.Name)) {
            throw "$Label UCI options JSON contains an empty option name: $Path"
        }
        $value = $property.Value
        if ($null -eq $value) {
            $value = ''
        } elseif ($value -is [bool]) {
            $value = $value.ToString().ToLowerInvariant()
        } elseif ($value -is [System.Collections.IDictionary] -or
                  $value -is [System.Array] -or
                  $value -is [System.Management.Automation.PSCustomObject]) {
            throw "$Label UCI option '$($property.Name)' must have a scalar value: $Path"
        }
        $Options[$property.Name] = [string]$value
    }
}

Merge-UciOptionsJson $KoiOptionsJsonPath $KoiOptions 'Koi'
Merge-UciOptionsJson $OpponentOptionsJsonPath $OpponentOptions 'Opponent'

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $repositoryRoot ('artifacts/matches/run-' +
        (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss-fff'))
}
if (Test-Path -LiteralPath $OutputDirectory -PathType Leaf) {
    throw "OutputDirectory points to an existing regular file: $OutputDirectory"
}
$KoiOwnBookEnabled = $KoiOwnBook -in @('true', '1')
$KoiBookRandomEnabled = $KoiBookRandom -in @('true', '1')
$OpponentOwnBookEnabled = if ($OpponentOwnBook -eq '') { $null } else { $OpponentOwnBook -in @('true', '1') }
$OpponentEloAnchor = $null
if ($null -ne $OpponentElo) {
    $OpponentEloAnchor = [Math]::Max(1320, [Math]::Min(3190, $OpponentElo))
}

if ($MovetimeMs -gt 0 -and $Nodes -gt 0) {
    throw 'Choose at most one of -MovetimeMs and -Nodes.'
}
if (-not [string]::IsNullOrWhiteSpace($TimeControl) -and ($MovetimeMs -gt 0 -or $Nodes -gt 0)) {
    throw 'Choose -TimeControl or one of -MovetimeMs and -Nodes.'
}
if (-not [string]::IsNullOrWhiteSpace($FenFile) -and -not [string]::IsNullOrWhiteSpace($OpeningFile)) {
    throw 'Choose at most one of -FenFile and -OpeningFile.'
}
if ($Sprt -and $SprtElo1 -le $SprtElo0) {
    throw 'SPRT requires -SprtElo1 greater than -SprtElo0.'
}
if ($Sprt -and $SprtMaxGames -lt $SprtMinGames) {
    throw 'SPRT requires -SprtMaxGames greater than or equal to -SprtMinGames.'
}

$KoiEvaluatorMode = $KoiEvaluatorMode.ToLowerInvariant()
$koiEvalFileOption = @($KoiOptions.Keys | Where-Object { ([string]$_) -ieq 'EvalFile' })
if (-not [string]::IsNullOrWhiteSpace($KoiEvalFile)) {
    if ($koiEvalFileOption.Count -gt 0 -and
        [string]$KoiOptions[$koiEvalFileOption[0]] -cne $KoiEvalFile) {
        throw 'Choose one Koi EvalFile value through -KoiEvalFile or -KoiOptions.'
    }
    $KoiOptions['EvalFile'] = $KoiEvalFile
    $koiEvalFileOption = @('EvalFile')
}

$koiEvalFileSha256 = $null
$resolvedKoiEvalFile = $null
$resolvedOpponentEvalFile = $null
$reportedKoiEvaluatorMode = $KoiEvaluatorMode
if ($KoiEvaluatorMode -eq 'classical' -and $koiEvalFileOption.Count -gt 0) {
    # Preserve legacy KoiOptions EvalFile calls without claiming that this
    # optional attestation verified the selected network.
    $reportedKoiEvaluatorMode = 'unattested'
}
$evalFileValue = ''
if ($koiEvalFileOption.Count -eq 1) {
    $evalFileValue = [string]$KoiOptions[$koiEvalFileOption[0]]
}
if ($KoiEvaluatorMode -ne 'classical' -and [string]::IsNullOrWhiteSpace($evalFileValue)) {
    throw "Koi evaluator mode '$KoiEvaluatorMode' requires -KoiEvalFile or -KoiOptions EvalFile."
}
if (-not [string]::IsNullOrWhiteSpace($evalFileValue)) {
    # Resolve and expose the network for the boot environment. Without an NNUE
    # file visible at boot (and without KOI_EVALUATOR=hce), the engine exits 4
    # before UCI options such as `EvalFile` or `EvalMode` can be applied.
    if (-not (Test-Path -LiteralPath $evalFileValue -PathType Leaf)) {
        throw "Koi EvalFile is missing: $evalFileValue"
    }
    $resolvedKoiEvalFile = (Resolve-Path -LiteralPath $evalFileValue).Path
    $KoiOptions['EvalFile'] = $resolvedKoiEvalFile
    if ($KoiEvaluatorMode -ne 'classical') {
        $header = New-Object byte[] 12
        $stream = [System.IO.File]::OpenRead($resolvedKoiEvalFile)
        try {
            $headerBytesRead = $stream.Read($header, 0, $header.Length)
        } finally {
            $stream.Dispose()
        }
        if ($headerBytesRead -lt 12 -or
            [System.Text.Encoding]::ASCII.GetString($header, 0, 8) -cne 'KOI-NNUE') {
            throw "Koi EvalFile is not a Koi NNUE container: $resolvedKoiEvalFile"
        }
        $networkVersion = [System.BitConverter]::ToUInt32($header, 8)
        $expectedNetworkVersion = switch ($KoiEvaluatorMode) {
            'nnue-v4' { 4 }
            'nnue-v5' { 5 }
            'nnue-v6' { 6 }
            'nnue-v8' { 8 }
            'nnue-v9' { 9 }
            'nnue-v10' { 10 }
            'nnue-v11' { 11 }
            'nnue-v12' { 12 }
            'nnue-v13' { 13 }
            'nnue-v14' { 14 }
        }
        if ($networkVersion -ne $expectedNetworkVersion) {
            throw "Koi EvalFile for '$KoiEvaluatorMode' does not contain NNUE v$expectedNetworkVersion."
        }
        $koiEvalFileSha256 = Get-FileSha256Hex $resolvedKoiEvalFile
    }
}
$opponentEvalFileOption = @($OpponentOptions.Keys | Where-Object { ([string]$_) -ieq 'EvalFile' })
if ($opponentEvalFileOption.Count -gt 0 -and
    -not [string]::IsNullOrWhiteSpace([string]$OpponentOptions[$opponentEvalFileOption[0]])) {
    $opponentEvalFileValue = [string]$OpponentOptions[$opponentEvalFileOption[0]]
    if (-not (Test-Path -LiteralPath $opponentEvalFileValue -PathType Leaf)) {
        throw "Opponent EvalFile is missing: $opponentEvalFileValue"
    }
    $resolvedOpponentEvalFile = (Resolve-Path -LiteralPath $opponentEvalFileValue).Path
    $OpponentOptions[$opponentEvalFileOption[0]] = $resolvedOpponentEvalFile
}

$koiRandomSeedOption = @($KoiOptions.Keys | Where-Object { ([string]$_) -ieq 'RandomSeed' })
$koiRandomSeedBase = $KoiRandomSeed
if ($koiRandomSeedOption.Count -gt 0) {
    $parsedRandomSeed = [uint64]0
    if (-not [uint64]::TryParse([string]$KoiOptions[$koiRandomSeedOption[0]], [ref]$parsedRandomSeed)) {
        throw "Koi RandomSeed option must be a non-negative integer: $($KoiOptions[$koiRandomSeedOption[0]])"
    }
    $koiRandomSeedBase = $parsedRandomSeed
}

# Pure sequential-testing state for the logistic SPRT (draw-aware trinomial
# model, sample variance estimated from the game scores). Kept side-effect free
# so the process tests can reason about it directly.
function Get-SprtState {
    param(
        [int]$Wins,
        [int]$Draws,
        [int]$Losses,
        [double]$Elo0,
        [double]$Elo1,
        [double]$Alpha,
        [double]$Beta
    )

    $games = $Wins + $Draws + $Losses
    $score = [double]$Wins + 0.5 * [double]$Draws
    $mu0 = 1.0 / (1.0 + [Math]::Pow(10.0, -$Elo0 / 400.0))
    $mu1 = 1.0 / (1.0 + [Math]::Pow(10.0, -$Elo1 / 400.0))
    $lower = [Math]::Log($Beta / (1.0 - $Alpha))
    $upper = [Math]::Log((1.0 - $Beta) / $Alpha)

    $llr = 0.0
    if ($games -ge 2) {
        $mean = $score / $games
        $variance = (
            $Wins * (1.0 - $mean) * (1.0 - $mean) +
            $Losses * $mean * $mean +
            $Draws * (0.5 - $mean) * (0.5 - $mean)) / ($games - 1)
        # A degenerate sample (for example an all-wins or all-draws match) has
        # an estimated variance of zero, which leaves the normal-approximation
        # LLR undefined. Fall back to the variance implied by the null
        # hypothesis so the test stays well defined and conservative instead of
        # dividing by a floor and manufacturing a decision.
        if ($variance -lt 1e-9) {
            $variance = $mu0 * (1.0 - $mu0)
        }
        $llr = (($mu1 - $mu0) * (2.0 * $score - $games * ($mu0 + $mu1))) / (2.0 * $variance)
    }

    $elo = $null
    if ($games -gt 0) {
        $rate = $score / $games
        if ($rate -le 0.0) {
            $elo = -3000.0
        } elseif ($rate -ge 1.0) {
            $elo = 3000.0
        } else {
            $elo = 400.0 / [Math]::Log(10.0) * [Math]::Log($rate / (1.0 - $rate))
        }
    }

    $decision = 'running'
    if ($llr -ge $upper) {
        $decision = 'accept'
    } elseif ($llr -le $lower) {
        $decision = 'reject'
    }

    return [pscustomobject]@{
        llr = [Math]::Round($llr, 6)
        lower = [Math]::Round($lower, 6)
        upper = [Math]::Round($upper, 6)
        decision = $decision
        games = $games
        wins = $Wins
        draws = $Draws
        losses = $Losses
        score = $score
        elo = $elo
    }
}

function Get-GameRandomSeed([uint64]$BaseSeed, [int]$GameIndex) {
    # Koi's RandomSeed spin option is capped at 2147483647. Adding the game
    # index makes repeated games on one position distinct while wrapping long
    # matches back into the engine's accepted range. Kept side-effect free so
    # the process tests can reason about it directly.
    return ($BaseSeed + [uint64]($GameIndex - 1)) % ([uint64]2147483648)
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

function Resolve-Executable([string]$Path, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "${Label} executable is missing: $Path"
    }
    return (Resolve-Path -LiteralPath $Path).Path
}

function Read-KoiPackageBindingInput {
    if ([string]::IsNullOrWhiteSpace($PackageManifestPath) -and
        [string]::IsNullOrWhiteSpace($PackageArchivePath)) {
        return $null
    }
    if ([string]::IsNullOrWhiteSpace($PackageManifestPath) -or
        [string]::IsNullOrWhiteSpace($PackageArchivePath)) {
        throw 'Package binding requires both -PackageManifestPath and -PackageArchivePath.'
    }

    foreach ($path in @($PackageManifestPath, $PackageArchivePath)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Package binding file is missing: $path"
        }
    }
    $manifestPath = (Resolve-Path -LiteralPath $PackageManifestPath).Path
    $archivePath = (Resolve-Path -LiteralPath $PackageArchivePath).Path
    try {
        $manifest = [System.IO.File]::ReadAllText($manifestPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    } catch {
        throw "Package manifest is not valid JSON: $manifestPath"
    }
    if ($manifest.schema -cnotin @('koi-package-v1', 'koi-engine-package-v1')) {
        throw 'Package manifest has an unsupported schema.'
    }
    $provenance = $manifest.provenance
    if ($null -eq $provenance -or
        [string]$provenance.source_commit -notmatch '^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$') {
        throw 'Package manifest must contain a valid source commit.'
    }
    if ($provenance.source_dirty -isnot [bool] -or $provenance.source_dirty -ne $false) {
        throw 'Package manifest source provenance must be clean.'
    }

    $manifestRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $manifestPath)).Path
    $rootPrefix = $manifestRoot.TrimEnd([char[]]@('\', '/')) + [System.IO.Path]::DirectorySeparatorChar
    $pathComparison = if ($env:OS -eq 'Windows_NT') {
        [System.StringComparison]::OrdinalIgnoreCase
    } else {
        [System.StringComparison]::Ordinal
    }
    if (-not $koiExecutable.StartsWith($rootPrefix, $pathComparison)) {
        throw 'Koi executable must be inside the package-manifest directory.'
    }
    $relativePath = $koiExecutable.Substring($rootPrefix.Length)
    $relativePath = $relativePath.Replace('\', '/')
    $entries = @($manifest.files | Where-Object { ([string]$_.path).Replace('\', '/') -ceq $relativePath })
    if ($entries.Count -ne 1 -or
        [string]$entries[0].sha256 -notmatch '^[0-9a-fA-F]{64}$') {
        throw "Package manifest must contain one SHA-256 entry for Koi executable '$relativePath'."
    }
    $executableSha256 = Get-FileSha256Hex $koiExecutable
    if ([string]$entries[0].sha256 -ine $executableSha256) {
        throw 'Package manifest executable SHA-256 does not match the Koi executable.'
    }

    return [ordered]@{
        package_manifest_path = $manifestPath
        package_manifest_sha256 = Get-FileSha256Hex $manifestPath
        package_archive_path = $archivePath
        package_archive_sha256 = Get-FileSha256Hex $archivePath
        source_commit = ([string]$provenance.source_commit).ToLowerInvariant()
        source_dirty = $false
        executable_package_relative_path = $relativePath
        executable_sha256 = $executableSha256
    }
}

function Read-PositionSpecs {
    if ([string]::IsNullOrWhiteSpace($FenFile)) {
        return @([pscustomobject]@{ Name = 'startpos'; Fen = 'startpos'; Moves = @() })
    }

    if (-not (Test-Path -LiteralPath $FenFile -PathType Leaf)) {
        throw "FEN file is missing: $FenFile"
    }

    $specs = [System.Collections.Generic.List[object]]::new()
    foreach ($line in Get-Content -LiteralPath $FenFile -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ($trimmed.Length -eq 0 -or $trimmed.StartsWith('#')) {
            continue
        }

        $match = [regex]::Match($trimmed, '^(?<name>[^|#\s]+)\s*\|\s*(?<fen>.+)$')
        if (-not $match.Success) {
            throw "Invalid FEN file line. Expected name | FEN: $trimmed"
        }

        $name = $match.Groups['name'].Value
        $fen = $match.Groups['fen'].Value.Trim()
        if ($fen -ne 'startpos' -and ($fen -split '\s+').Count -ne 6) {
            throw "FEN file entry '$name' must contain startpos or six FEN fields."
        }
        $specs.Add([pscustomobject]@{ Name = $name; Fen = $fen; Moves = @() })
    }

    if ($specs.Count -eq 0) {
        throw "FEN file contains no positions: $FenFile"
    }
    return @($specs)
}

function Read-OpeningSpecs {
    if ([string]::IsNullOrWhiteSpace($OpeningFile)) {
        return $null
    }
    if (-not (Test-Path -LiteralPath $OpeningFile -PathType Leaf)) {
        throw "Opening file is missing: $OpeningFile"
    }

    $specs = [System.Collections.Generic.List[object]]::new()
    foreach ($line in Get-Content -LiteralPath $OpeningFile -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ($trimmed.Length -eq 0 -or $trimmed.StartsWith('#')) {
            continue
        }
        $match = [regex]::Match($trimmed, '^(?<name>[^|#\s]+)\s*\|\s*(?<moves>[a-h][1-8][a-h][1-8][nbrq]?(?:\s+[a-h][1-8][a-h][1-8][nbrq]?)*?)\s*$')
        if (-not $match.Success) {
            throw "Invalid opening file line. Expected name | UCI move UCI move: $trimmed"
        }
        $specs.Add([pscustomobject]@{
            Name = $match.Groups['name'].Value
            Fen = 'startpos'
            Moves = @($match.Groups['moves'].Value -split '\s+' | ForEach-Object { $_.ToLowerInvariant() })
        })
    }
    if ($specs.Count -eq 0) {
        throw "Opening file contains no positions: $OpeningFile"
    }
    return @($specs)
}

function Start-UciEngine([string]$Path, [string]$Label, [string]$BootEvalFile = '') {
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Path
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
    if (-not [string]::IsNullOrWhiteSpace($BootEvalFile)) {
        # Default NNUE boot requires seeing a network before UCI `EvalFile`
        # can be applied, unless `KOI_EVALUATOR=hce` is configured.
        $startInfo.EnvironmentVariables['KOI_NNUE_PATH'] = $BootEvalFile
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $previousInputEncoding = $null
    if ($null -eq $startInfo.PSObject.Properties['StandardInputEncoding']) {
        try {
            $currentInputEncoding = [Console]::InputEncoding
            if ($null -ne $currentInputEncoding -and $currentInputEncoding.GetPreamble().Length -gt 0) {
                $previousInputEncoding = $currentInputEncoding
                [Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
            }
        } catch {
            $previousInputEncoding = $null
        }
    }
    try {
        if (-not $process.Start()) {
            throw "Unable to start ${Label} engine."
        }
    } finally {
        if ($null -ne $previousInputEncoding) {
            try { [Console]::InputEncoding = $previousInputEncoding } catch { }
        }
    }

    return [pscustomobject]@{
        Label = $Label
        Path = $Path
        Process = $process
        StderrTask = $process.StandardError.ReadToEndAsync()
        Handshake = [System.Collections.Generic.List[string]]::new()
        Output = [System.Collections.Generic.List[string]]::new()
        SentOptions = [System.Collections.Generic.List[string]]::new()
        Name = $Label
        Retired = $false
        StopResult = $null
    }
}

function Stop-ProcessTree($Process) {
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
            [void]$Process.WaitForExit(2000)
        }
    } catch {
    }
}

function Get-EngineStderrDetail($Engine) {
    $stderr = ''
    try {
        if (-not $Engine.Process.HasExited) {
            [void]$Engine.Process.WaitForExit(1000)
        }
        if (-not $Engine.Process.HasExited) {
            Stop-ProcessTree $Engine.Process
        }
        if ($Engine.StderrTask.Wait(5000)) {
            $stderr = $Engine.StderrTask.GetAwaiter().GetResult()
        }
    } catch {
    }
    if ([string]::IsNullOrWhiteSpace($stderr)) {
        return ''
    }
    $lines = @($stderr -split '\r?\n' | Where-Object { $_.Trim().Length -gt 0 })
    if ($lines.Count -eq 0) {
        return ''
    }
    return ' stderr: ' + ($lines -join ' | ')
}

function Send-UciLine($Engine, [string]$Command) {
    if ($Engine.Process.HasExited) {
        $detail = Get-EngineStderrDetail $Engine
        throw "$($Engine.Label) engine exited before '$Command'.${detail}"
    }
    try {
        $Engine.Process.StandardInput.WriteLine($Command)
        $Engine.Process.StandardInput.Flush()
    } catch {
        # A boot-time rejection can close the pipe between the HasExited check
        # and the write; surface the engine stderr rather than the pipe error.
        $detail = Get-EngineStderrDetail $Engine
        throw "$($Engine.Label) engine stopped accepting input for '$Command'.${detail}"
    }
}

function Stop-UciEngine($Engine, [bool]$KillImmediately = $false) {
    if ($null -eq $Engine) {
        return [pscustomobject]@{ status = 'process exit'; exit_code = $null; stderr = '' }
    }

    $status = 'clean shutdown'
    $exitCode = $null
    $stderr = ''
    try {
        if (-not $Engine.Process.HasExited) {
            if ($KillImmediately) {
                $status = 'timeout'
                Stop-ProcessTree $Engine.Process
            } else {
                try {
                    Send-UciLine $Engine 'quit'
                } catch {
                    $status = 'process exit'
                }
                try {
                    $Engine.Process.StandardInput.Close()
                } catch {
                }
                if (-not $Engine.Process.WaitForExit($TimeoutMilliseconds)) {
                    $status = 'timeout'
                    Stop-ProcessTree $Engine.Process
                }
            }
        }

        if ($Engine.Process.HasExited) {
            $exitCode = $Engine.Process.ExitCode
        }
        if ($status -eq 'clean shutdown' -and $exitCode -ne 0) {
            $status = 'process exit'
        }
        try {
            if ($Engine.StderrTask.Wait(5000)) {
                $stderr = $Engine.StderrTask.GetAwaiter().GetResult()
            }
        } catch {
        }
    } finally {
        try {
            $Engine.Process.Dispose()
        } catch {
        }
    }
    return [pscustomobject]@{ status = $status; exit_code = $exitCode; stderr = $stderr }
}

function Read-UciLine($Engine, [string]$Description, [int]$WaitMilliseconds = $TimeoutMilliseconds) {
    if ($WaitMilliseconds -le 0) {
        throw [System.TimeoutException]::new("Timed out waiting for $($Engine.Label) ${Description}.")
    }
    $readTask = $Engine.Process.StandardOutput.ReadLineAsync()
    if (-not $readTask.Wait($WaitMilliseconds)) {
        throw [System.TimeoutException]::new("Timed out waiting for $($Engine.Label) ${Description}.")
    }

    $line = $readTask.GetAwaiter().GetResult()
    if ($null -eq $line) {
        # A boot-time rejection (for example NNUE is mandatory and the network
        # is unusable) exits before the handshake; surface its stderr so the
        # caller can distinguish the cause instead of a generic pipe error.
        $detail = Get-EngineStderrDetail $Engine
        throw "$($Engine.Label) closed stdout while waiting for ${Description}.${detail}"
    }
    if ($line -match '^info string(?:\s|$)') {
        $Engine.Output.Add($line)
    }
    return $line
}

function Initialize-UciEngine($Engine) {
    Send-UciLine $Engine 'uci'
    while ($true) {
        $line = Read-UciLine $Engine 'uciok'
        $Engine.Handshake.Add($line)
        if ($line -ceq 'uciok') {
            break
        }
    }

    foreach ($option in @(
        "setoption name Hash value $Hash",
        "setoption name Threads value $Threads"
    )) {
        Send-UciLine $Engine $option
        $Engine.SentOptions.Add($option)
    }
    if ($Engine.Label -ceq 'Koi') {
        foreach ($option in @(
            "setoption name RandomSeed value $KoiRandomSeed",
            "setoption name OwnBook value $($KoiOwnBookEnabled.ToString().ToLowerInvariant())",
            "setoption name BookFile value $KoiBookFile",
            "setoption name BookDepth value $KoiBookDepth",
            "setoption name BookRandom value $($KoiBookRandomEnabled.ToString().ToLowerInvariant())"
        )) {
            Send-UciLine $Engine $option
            $Engine.SentOptions.Add($option)
        }
        foreach ($name in @($KoiOptions.Keys | Sort-Object)) {
            $option = "setoption name $name value $($KoiOptions[$name])"
            Send-UciLine $Engine $option
            $Engine.SentOptions.Add($option)
        }
    }
    if ($Engine.Label -ceq 'Opponent' -and $null -ne $OpponentEloAnchor) {
        foreach ($option in @(
            'setoption name UCI_LimitStrength value true',
            "setoption name UCI_Elo value $OpponentEloAnchor"
        )) {
            Send-UciLine $Engine $option
            $Engine.SentOptions.Add($option)
        }
    }
    if ($Engine.Label -ceq 'Opponent') {
        if ($null -ne $OpponentOwnBookEnabled) {
            $option = "setoption name OwnBook value $($OpponentOwnBookEnabled.ToString().ToLowerInvariant())"
            Send-UciLine $Engine $option
            $Engine.SentOptions.Add($option)
        }
        foreach ($name in @($OpponentOptions.Keys | Sort-Object)) {
            $option = "setoption name $name value $($OpponentOptions[$name])"
            Send-UciLine $Engine $option
            $Engine.SentOptions.Add($option)
        }
    }
    Send-UciLine $Engine 'isready'
    # A full-width NNUE v5 network is over 100 MiB. On a loaded Debug host,
    # installing it can exceed the ordinary protocol timeout even though the
    # engine remains responsive and eventually confirms the exact EvalFile.
    # Keep the longer wait local to Koi's NNUE readiness; move deadlines and
    # the opponent's protocol timeout retain their configured limits.
    $readinessWaitMilliseconds = if ($Engine.Label -ceq 'Koi' -and
        $KoiEvaluatorMode -ne 'classical') {
        $minimumReadinessWait = if ((Get-Item -LiteralPath $resolvedKoiEvalFile).Length -ge 64MB) {
            120000
        } else {
            30000
        }
        [Math]::Max($TimeoutMilliseconds, $minimumReadinessWait)
    } else {
        $TimeoutMilliseconds
    }
    while ((Read-UciLine $Engine 'readyok' $readinessWaitMilliseconds) -cne 'readyok') {
    }

    $identity = @($Engine.Handshake | Where-Object { $_ -match '^id name (.+)$' } | Select-Object -First 1)
    if ($identity.Count -eq 1) {
        $Engine.Name = ($identity[0] -replace '^id name ', '').Trim()
    }
}

function Assert-KoiEvalFileAccepted($Engine) {
    if ($KoiEvaluatorMode -eq 'classical') {
        return
    }
    $rejections = @($Engine.Output | Where-Object {
        $_ -match '^info string EvalFile (?:rejected|installation failed)'
    })
    if ($rejections.Count -gt 0) {
        throw "Koi EvalFile rejected: $($rejections -join ' | ')"
    }
    $expectedConfirmation = "info string NNUE enabled from $resolvedKoiEvalFile"
    if (@($Engine.Output | Where-Object { $_ -ceq $expectedConfirmation }).Count -eq 0) {
        throw "Koi did not confirm NNUE enabled from the requested EvalFile '$resolvedKoiEvalFile'."
    }
}

function Get-KoiEvaluatorAttestation($Engine, $StopResult) {
    $stdoutLines = @($Engine.Output)
    $stderrLines = @($StopResult.stderr -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $allLines = @($stdoutLines) + @($stderrLines)
    $confirmations = @($stdoutLines | Where-Object { $_ -match '^info string NNUE enabled from ' })
    $rejections = @($allLines | Where-Object {
        $_ -match 'EvalFile (?:rejected|installation failed)'
    })

    if ($KoiEvaluatorMode -ne 'classical') {
        if ($rejections.Count -gt 0) {
            throw "Koi EvalFile rejection observed during attestation: $($rejections -join ' | ')"
        }
        $expectedConfirmation = "info string NNUE enabled from $resolvedKoiEvalFile"
        if (@($confirmations | Where-Object { $_ -ceq $expectedConfirmation }).Count -eq 0) {
            throw 'Koi NNUE-enabled confirmation was missing from UCI output.'
        }
    }
    return [ordered]@{
        nnue_enabled_confirmation = if ($confirmations.Count -gt 0) { $confirmations[0] } else { $null }
        evalfile_rejections = @($rejections)
    }
}

function Get-EngineEvaluatorEvidence($Engine, $StopResult) {
    # Applies to any UCI engine: EvalFile confirmations/rejections are emitted
    # as `info string` lines, which Read-UciLine keeps in $Engine.Output.
    $lines = @($Engine.Output)
    if ($null -ne $StopResult -and -not [string]::IsNullOrWhiteSpace($StopResult.stderr)) {
        $lines += @($StopResult.stderr -split "`r?`n")
    }
    $confirmations = @($lines | Where-Object { $_ -match '^info string NNUE enabled from ' })
    $rejections = @($lines | Where-Object { $_ -match 'EvalFile (?:rejected|installation failed)' })
    return [ordered]@{
        nnue_enabled_confirmations = @($confirmations)
        evalfile_rejections = @($rejections)
    }
}

function Wait-UciReady($Engine, [string]$Description) {
    Send-UciLine $Engine 'isready'
    while ((Read-UciLine $Engine $Description) -cne 'readyok') {
    }
}

function Format-PositionCommand($Position, $Moves) {
    if ($Position.Fen -ceq 'startpos') {
        $command = 'position startpos'
    } else {
        $command = "position fen $($Position.Fen)"
    }
    if ($Moves.Count -gt 0) {
        $command += ' moves ' + ($Moves -join ' ')
    }
    return $command
}

function Get-GoCommand($Clock) {
    if ($null -ne $Clock) {
        return "go wtime $($Clock.white_ms) btime $($Clock.black_ms) winc $($Clock.increment_ms) binc $($Clock.increment_ms)"
    }
    if ($MovetimeMs -gt 0) {
        return "go movetime $MovetimeMs"
    }
    if ($Nodes -gt 0) {
        return "go nodes $Nodes"
    }
    return "go depth $Depth"
}

function Get-ClockRemainingMilliseconds($Clock, [string]$Side) {
    if ($null -eq $Clock) {
        return $null
    }
    $property = if ($Side -ceq 'w') { 'white_ms' } else { 'black_ms' }
    return [int64]$Clock.$property
}

function Update-Clock($Clock, [string]$Side, [int64]$ElapsedMilliseconds) {
    if ($null -eq $Clock) {
        return
    }
    $property = if ($Side -ceq 'w') { 'white_ms' } else { 'black_ms' }
    $remaining = [int64]$Clock.$property
    if ($ElapsedMilliseconds -gt $remaining) {
        throw [System.TimeoutException]::new("${Side} exceeded its chess clock by $($ElapsedMilliseconds - $remaining) ms.")
    }
    $Clock.$property = ($remaining - $ElapsedMilliseconds) + $Clock.increment_ms
}

function Parse-InfoLine([string]$Line) {
    if ($Line -notmatch '^info(?:\s|$)' -or $Line -match '^info\s+string(?:\s|$)') {
        return $null
    }

    $structured = [regex]::Replace($Line, '(?:^|\s)string(?:\s.*)?$', '')
    $depthMatch = [regex]::Match($structured, '(?:^|\s)depth\s+(-?\d+)')
    $seldepthMatch = [regex]::Match($structured, '(?:^|\s)seldepth\s+(-?\d+)')
    $scoreMatch = [regex]::Match($structured, '(?:^|\s)score\s+(cp|mate)\s+(-?\d+)')
    $nodesMatch = [regex]::Match($structured, '(?:^|\s)nodes\s+(\d+)')
    $npsMatch = [regex]::Match($structured, '(?:^|\s)nps\s+(\d+)')
    $timeMatch = [regex]::Match($structured, '(?:^|\s)time\s+(\d+)')
    $pvMoves = [System.Collections.Generic.List[string]]::new()
    $pvMatch = [regex]::Match($structured, '(?:^|\s)pv\s+(.+)$')
    if ($pvMatch.Success) {
        foreach ($token in ($pvMatch.Groups[1].Value.Trim() -split '\s+')) {
            if ($token -match '^[a-h][1-8][a-h][1-8][nbrq]?$') {
                $pvMoves.Add($token)
            } else {
                break
            }
        }
    }

    return [pscustomobject][ordered]@{
        depth = if ($depthMatch.Success) { [int]$depthMatch.Groups[1].Value } else { $null }
        seldepth = if ($seldepthMatch.Success) { [int]$seldepthMatch.Groups[1].Value } else { $null }
        score_type = if ($scoreMatch.Success) { $scoreMatch.Groups[1].Value } else { $null }
        score = if ($scoreMatch.Success) { [int]$scoreMatch.Groups[2].Value } else { $null }
        nodes = if ($nodesMatch.Success) { [uint64]$nodesMatch.Groups[1].Value } else { $null }
        nps = if ($npsMatch.Success) { [uint64]$npsMatch.Groups[1].Value } else { $null }
        time_ms = if ($timeMatch.Success) { [int64]$timeMatch.Groups[1].Value } else { $null }
        pv = @($pvMoves.ToArray())
        raw = $Line
    }
}

function Search-UciEngine($Engine, $Position, $Moves, $Clock, [string]$Side) {
    $positionCommand = Format-PositionCommand $Position $Moves
    Send-UciLine $Engine $positionCommand
    $goCommand = Get-GoCommand $Clock
    $clockDeadlineMilliseconds = Get-ClockRemainingMilliseconds $Clock $Side
    $started = [System.Diagnostics.Stopwatch]::StartNew()
    Send-UciLine $Engine $goCommand

    $infos = [System.Collections.Generic.List[object]]::new()
    $allInfoLines = [System.Collections.Generic.List[string]]::new()
    $lastInfo = $null
    $bestMove = $null
    $bestMoveLine = $null
    $bookUsed = $false
    $bookMove = $null
    while ($null -eq $bestMove) {
        # Handshakes/readiness remain bounded by the protocol timeout. A clocked
        # search instead waits through its actual chess-clock deadline, which
        # prevents a short protocol timeout from becoming a false move deadline.
        $waitMilliseconds = $TimeoutMilliseconds
        if ($null -ne $clockDeadlineMilliseconds) {
            $remainingMilliseconds = $clockDeadlineMilliseconds - [int64]$started.ElapsedMilliseconds
            if ($remainingMilliseconds -le 0) {
                throw [System.TimeoutException]::new("$($Engine.Label) exceeded its chess clock before bestmove.")
            }
            $waitMilliseconds = [int][Math]::Min([int64][int]::MaxValue, $remainingMilliseconds)
        }
        $line = Read-UciLine $Engine 'bestmove' $waitMilliseconds
        $bookMatch = [regex]::Match($line, '^info string book move\s+([a-h][1-8][a-h][1-8][nbrq]?)\s+depth\s+(\d+)\s*$')
        if ($bookMatch.Success) {
            if ($bookUsed) {
                throw "Engine emitted more than one book marker before bestmove: $line"
            }
            $bookUsed = $true
            $bookMove = $bookMatch.Groups[1].Value.ToLowerInvariant()
            $allInfoLines.Add($line)
            continue
        }
        if ($line -match '^info\s+string(?:\s|$)') {
            $allInfoLines.Add($line)
            continue
        }
        $info = Parse-InfoLine $line
        if ($null -ne $info) {
            if ($CompactSearchInfo) {
                $lastInfo = $info
            } else {
                $infos.Add($info)
                $allInfoLines.Add($line)
            }
            continue
        }
        $bestMatch = [regex]::Match($line, '^bestmove\s+(\S+)')
        if ($bestMatch.Success) {
            $bestMove = $bestMatch.Groups[1].Value.ToLowerInvariant()
            if ($null -ne $clockDeadlineMilliseconds -and [int64]$started.ElapsedMilliseconds -gt $clockDeadlineMilliseconds) {
                throw [System.TimeoutException]::new("$($Engine.Label) exceeded its chess clock before bestmove.")
            }
            if ($bookUsed -and $bestMove -ne $bookMove) {
                throw "Book marker '$bookMove' does not match bestmove '$bestMove'."
            }
            $bestMoveLine = $line
        }
    }
    $started.Stop()

    if (-not $CompactSearchInfo -and $infos.Count -gt 0) {
        $lastInfo = $infos[$infos.Count - 1]
    }
    return [pscustomobject]@{
        move = $bestMove
        go_command = $goCommand
        elapsed_ms = [int64]$started.ElapsedMilliseconds
        evaluation = $lastInfo
        infos = if ($CompactSearchInfo) {
            if ($null -eq $lastInfo) { @() } else { @($lastInfo) }
        } else {
            @($infos)
        }
        all_info_lines = @($allInfoLines)
        bestmove_line = $bestMoveLine
        book_used = $bookUsed
        book_move = $bookMove
    }
}

function Invoke-KoiReplay([string]$Fen, [string[]]$Moves = @()) {
    [string[]]$replayArguments = if ($Fen -ceq 'startpos') { @('startpos') } else { @('fen', $Fen) }
    if ($Moves.Count -gt 0) {
        $replayArguments += 'moves'
        $replayArguments += $Moves
    }
    $output = & $replayExecutable @replayArguments
    if ($LASTEXITCODE -ne 0) {
        throw "koi-replay exited with ${LASTEXITCODE}: $($output -join ' | ')"
    }

    $fields = @{}
    foreach ($line in @($output)) {
        $parts = $line -split ' ', 2
        if ($parts.Count -eq 2) {
            $fields[$parts[0]] = $parts[1]
        }
    }
    foreach ($field in @('legal', 'result', 'termination', 'fen')) {
        if (-not $fields.ContainsKey($field)) {
            throw "koi-replay omitted '$field': $($output -join ' | ')"
        }
    }
    if ($fields.legal -notin @('0', '1')) {
        throw "koi-replay returned invalid legality '$($fields.legal)'."
    }
    return [pscustomobject]@{
        legal = ($fields.legal -eq '1')
        result = $fields.result
        termination = $fields.termination
        fen = $fields.fen
    }
}

function Get-SideFromFen([string]$Fen) {
    return ($Fen -split '\s+')[1]
}

function Get-Winner([string]$Result) {
    if ($Result -ceq '1-0') {
        return 'white'
    }
    if ($Result -ceq '0-1') {
        return 'black'
    }
    return $null
}

function Set-EngineProcessStatus($Status, $Engine, [string]$Value) {
    if ($Engine.Label -ceq 'Koi') {
        $Status.koi = $Value
    } else {
        $Status.opponent = $Value
    }
}

function Get-PgnHeaderValue([string]$Value) {
    return $Value.Replace('"', '')
}

function Get-EngineVersion([string]$Name) {
    $match = [regex]::Match($Name, '\b(?:v)?(\d+(?:\.\d+)+[-+._A-Za-z0-9]*)\b')
    if ($match.Success) {
        return $match.Groups[1].Value
    }
    return 'unknown'
}

function Get-EngineSha256([string]$Path) {
    $hashAlgorithm = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        return (($hashAlgorithm.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) -join '')
    } finally {
        $stream.Dispose()
        $hashAlgorithm.Dispose()
    }
}

function Get-HardwareMetadata {
    return [ordered]@{
        os = [Environment]::OSVersion.VersionString
        machine = if ([string]::IsNullOrWhiteSpace($env:PROCESSOR_ARCHITECTURE)) { 'unknown' } else { $env:PROCESSOR_ARCHITECTURE }
        processor = if ([string]::IsNullOrWhiteSpace($env:PROCESSOR_IDENTIFIER)) { 'unknown' } else { $env:PROCESSOR_IDENTIFIER }
        cpu_count = [Environment]::ProcessorCount
        powershell_version = $PSVersionTable.PSVersion.ToString()
    }
}

function Get-PositionClassification([string]$Fen, [int]$Ply) {
    $fields = if ($Fen -ceq 'startpos') { @('start', 'w', 'KQkq', '-') } else { $Fen -split '\s+' }
    $placement = [string]$fields[0]
    $pieceCount = 0
    $nonPawnNonKingCount = 0
    foreach ($character in $placement.ToCharArray()) {
        if ($character -match '[prnbqkPRNBQK]') {
            ++$pieceCount
        }
        if ($character -match '[rnbqRNBQ]') {
            ++$nonPawnNonKingCount
        }
    }
    $phase = if ($Ply -le 20) { 'opening' } elseif ($pieceCount -le 10 -or $nonPawnNonKingCount -le 4) { 'endgame' } else { 'middlegame' }
    return [ordered]@{
        phase = $phase
        side_to_move = if ([string]$fields[1] -ceq 'w') { 'white' } else { 'black' }
        piece_count = $pieceCount
        non_pawn_non_king_count = $nonPawnNonKingCount
        castling_rights = [string]$fields[2]
        en_passant = [string]$fields[3]
    }
}

function Get-TimeControlMetadata {
    if (-not [string]::IsNullOrWhiteSpace($TimeControl)) {
        $parts = $TimeControl -split '\+'
        return [ordered]@{ kind = 'clock'; value = $TimeControl; initial_minutes = [int]$parts[0]; increment_seconds = [int]$parts[1] }
    }
    if ($MovetimeMs -gt 0) {
        return [ordered]@{ kind = 'movetime'; value = "movetime $MovetimeMs"; movetime_ms = $MovetimeMs }
    }
    if ($Nodes -gt 0) {
        return [ordered]@{ kind = 'nodes'; value = "nodes $Nodes"; nodes = [uint64]$Nodes }
    }
    return [ordered]@{ kind = 'depth'; value = "depth $Depth"; depth = $Depth }
}

function Format-Pgn($Position, $Game, [string]$WhiteName, [string]$BlackName, [string]$TimeControl) {
    $headers = [System.Collections.Generic.List[string]]::new()
    $headers.Add('[Event "Koi UCI match"]')
    $headers.Add('[Site "local"]')
    $headers.Add(('[Date "{0}"]' -f (Get-Date).ToUniversalTime().ToString('yyyy.MM.dd')))
    $headers.Add(('[Round "{0}"]' -f $Game.round))
    $headers.Add(('[White "{0}"]' -f (Get-PgnHeaderValue $WhiteName)))
    $headers.Add(('[Black "{0}"]' -f (Get-PgnHeaderValue $BlackName)))
    $headers.Add(('[Result "{0}"]' -f $Game.result))
    $headers.Add('[MoveFormat "UCI coordinate notation"]')
    # PGN's TimeControl tag uses seconds, while this harness' CLI takes
    # <minutes>+<increment>; convert at the boundary so PGN consumers see the
    # intended clock (and tools sharing the literal do not silently diverge).
    $pgnTimeControl = $TimeControl
    if ($TimeControl -match '^(\d+)\+(\d+)$') {
        $pgnTimeControl = ('{0}+{1}' -f ([int]$Matches[1] * 60), [int]$Matches[2])
    }
    $headers.Add(('[TimeControl "{0}"]' -f (Get-PgnHeaderValue $pgnTimeControl)))
    if ($Position.Fen -cne 'startpos') {
        $headers.Add('[SetUp "1"]')
        $headers.Add(('[FEN "{0}"]' -f (Get-PgnHeaderValue $Position.Fen)))
    }

    $fenFields = if ($Position.Fen -ceq 'startpos') { @('start', 'w', '-', '-', '0', '1') } else {
        $Position.Fen -split '\s+'
    }
    $moveNumber = if ($Position.Fen -ceq 'startpos') { 1 } else { [int]$fenFields[5] }
    $previousSide = $null
    $moveTokens = [System.Collections.Generic.List[string]]::new()
    foreach ($move in @($Game.moves | Where-Object { $_.replay_legal })) {
        if ($move.side -ceq 'w') {
            $moveTokens.Add("$moveNumber. $($move.move)")
        } elseif ($previousSide -ne 'w') {
            $moveTokens.Add("$moveNumber... $($move.move)")
        } else {
            $moveTokens.Add($move.move)
        }
        if ($move.side -ceq 'b') {
            ++$moveNumber
        }
        $previousSide = $move.side
    }
    $moveTokens.Add($Game.result)
    return (($headers -join "`r`n") + "`r`n`r`n" + ($moveTokens -join ' ') + "`r`n")
}

$koiExecutable = Resolve-Executable $KoiPath 'Koi'
$opponentExecutable = Resolve-Executable $OpponentPath 'opponent'
$binarySuffix = if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' }
$defaultReplayPath = Join-Path (Split-Path -Parent $koiExecutable) "koi-replay$binarySuffix"
$replayExecutable = Resolve-Executable $(if ([string]::IsNullOrWhiteSpace($ReplayPath)) { $defaultReplayPath } else { $ReplayPath }) 'koi-replay'
$packageBindingInput = Read-KoiPackageBindingInput
$positions = Read-OpeningSpecs
if ($null -eq $positions) {
    $positions = Read-PositionSpecs
}
$KoiColor = $KoiColor.ToLowerInvariant()
$maximumThreads = [Math]::Max(1, [Math]::Min(64, [Environment]::ProcessorCount))
$Threads = [Math]::Max(1, [Math]::Min($Threads, $maximumThreads))
$pgnTimeControl = if (-not [string]::IsNullOrWhiteSpace($TimeControl)) { $TimeControl } elseif ($MovetimeMs -gt 0) { "movetime $MovetimeMs" } elseif ($Nodes -gt 0) {
    "nodes $Nodes"
} else {
    "depth $Depth"
}
$clockParts = if (-not [string]::IsNullOrWhiteSpace($TimeControl)) { $TimeControl -split '\+' } else { $null }
$clockInitialMilliseconds = if ($null -ne $clockParts) { [int64]$clockParts[0] * 60000 } else { [int64]0 }
$clockIncrementMilliseconds = if ($null -ne $clockParts) { [int64]$clockParts[1] * 1000 } else { [int64]0 }

foreach ($position in $positions) {
    if ($position.Moves.Count -gt 0) {
        $openingReplay = Invoke-KoiReplay $position.Fen $position.Moves
        if (-not $openingReplay.legal) {
            throw "Opening '$($position.Name)' contains an illegal move sequence."
        }
    }
}

$koiEngine = $null
$opponentEngine = $null
$koiStop = [pscustomobject]@{ status = 'process exit'; exit_code = $null; stderr = '' }
$opponentStop = [pscustomobject]@{ status = 'process exit'; exit_code = $null; stderr = '' }
$gameRecords = [System.Collections.Generic.List[object]]::new()
$pgnGames = [System.Collections.Generic.List[string]]::new()
$sprtWins = 0
$sprtDraws = 0
$sprtLosses = 0
$sprtAborted = 0

try {
    $koiEngine = Start-UciEngine $koiExecutable 'Koi' ([string]$resolvedKoiEvalFile)
    $opponentEngine = Start-UciEngine $opponentExecutable 'Opponent' ([string]$resolvedOpponentEvalFile)
    Initialize-UciEngine $koiEngine
    Assert-KoiEvalFileAccepted $koiEngine
    Initialize-UciEngine $opponentEngine
    $stopMatches = $false
    # Initialize-UciEngine already sent the base RandomSeed; only a game whose
    # derived seed differs from the last sent value needs a new setoption line.
    $lastSentKoiRandomSeed = $koiRandomSeedBase
    $matchStartedUtc = [DateTime]::UtcNow

    foreach ($position in $positions) {
        if ($stopMatches) {
            break
        }
        for ($gameIndex = 1; $gameIndex -le $Games; ++$gameIndex) {
            if ($stopMatches) {
                break
            }
            $gameKoiColor = if ($PairedColors -and ($gameIndex % 2) -eq 0) {
                if ($KoiColor -ceq 'white') { 'black' } else { 'white' }
            } else {
                $KoiColor
            }
            $gameKoiRandomSeed = Get-GameRandomSeed -BaseSeed $koiRandomSeedBase -GameIndex $gameIndex
            if ($gameKoiRandomSeed -ne $lastSentKoiRandomSeed) {
                $randomSeedOption = "setoption name RandomSeed value $gameKoiRandomSeed"
                Send-UciLine $koiEngine $randomSeedOption
                $koiEngine.SentOptions.Add($randomSeedOption)
                $lastSentKoiRandomSeed = $gameKoiRandomSeed
            }
            Send-UciLine $koiEngine 'ucinewgame'
            Send-UciLine $opponentEngine 'ucinewgame'
            Wait-UciReady $koiEngine 'new-game readyok'
            Wait-UciReady $opponentEngine 'new-game readyok'

            $moveRecords = [System.Collections.Generic.List[object]]::new()
            $moves = [System.Collections.Generic.List[string]]::new()
            $replay = Invoke-KoiReplay $position.Fen
            $rootFen = $replay.fen
            $result = $replay.result
            $termination = if ($result -ne '*') { $replay.termination } else { $null }
            $processStatus = [pscustomobject][ordered]@{ koi = 'running'; opponent = 'running' }
            $clock = if ($null -ne $clockParts) {
                [pscustomobject]@{ white_ms = $clockInitialMilliseconds; black_ms = $clockInitialMilliseconds; increment_ms = $clockIncrementMilliseconds }
            } else { $null }

            foreach ($openingMove in $position.Moves) {
                $side = Get-SideFromFen $rootFen
                [string[]]$candidateMoves = @($moves) + @($openingMove)
                $openingMoveReplay = Invoke-KoiReplay $position.Fen $candidateMoves
                $moveRecords.Add([pscustomobject][ordered]@{
                    ply = $moveRecords.Count + 1
                    root_fen = $rootFen
                    side = $side
                    engine = 'opening'
                    engine_label = 'opening'
                    position_command = Format-PositionCommand $position $moves
                    go_command = $null
                    move = $openingMove
                    replay_legal = $openingMoveReplay.legal
                    elapsed_ms = [int64]0
                    final_info = $null
                    evaluation = $null
                    all_info_lines = @()
                    infos = @()
                    bestmove_line = $null
                    book_used = $false
                    book_move = $null
                    position_classification = Get-PositionClassification $rootFen ($moveRecords.Count + 1)
                })
                $moves.Add($openingMove)
                $rootFen = $openingMoveReplay.fen
                $result = $openingMoveReplay.result
                if ($result -ne '*') {
                    $termination = $openingMoveReplay.termination
                }
            }

            for ($ply = 0; $ply -lt $MaxPlies; ++$ply) {
                if ($null -ne $termination) {
                    break
                }
                $side = Get-SideFromFen $rootFen
                $koiTurn = ($side -ceq 'w' -and $gameKoiColor -ceq 'white') -or
                    ($side -ceq 'b' -and $gameKoiColor -ceq 'black')
                $engine = if ($koiTurn) { $koiEngine } else { $opponentEngine }
                $positionCommand = Format-PositionCommand $position $moves
                try {
                    $search = Search-UciEngine $engine $position $moves $clock $side
                    Update-Clock $clock $side $search.elapsed_ms
                } catch {
                    $termination = if ($_.Exception -is [System.TimeoutException]) { 'timeout' } else { 'process exit' }
                    $result = '*'
                    Set-EngineProcessStatus $processStatus $engine $termination
                    $engine.StopResult = Stop-UciEngine $engine ($termination -eq 'timeout')
                    $engine.Retired = $true
                    $stopMatches = $true
                    break
                }
                $record = [ordered]@{
                    ply = $moveRecords.Count + 1
                    root_fen = $rootFen
                    side = $side
                    engine = $engine.Name
                    engine_label = $engine.Label
                    position_command = $positionCommand
                    go_command = $search.go_command
                    move = $search.move
                    replay_legal = $false
                    elapsed_ms = $search.elapsed_ms
                    final_info = $search.evaluation
                    evaluation = $search.evaluation
                    all_info_lines = $search.all_info_lines
                    infos = $search.infos
                    bestmove_line = $search.bestmove_line
                    book_used = $search.book_used
                    book_move = $search.book_move
                    position_classification = Get-PositionClassification $rootFen ($moveRecords.Count + 1)
                }

                if ($search.move -ceq '0000') {
                    $termination = 'illegal move'
                    $result = '*'
                    $moveRecords.Add([pscustomobject]$record)
                    break
                }
                try {
                    [string[]]$candidateMoves = @($moves) + @($search.move)
                    $moveReplay = Invoke-KoiReplay $position.Fen $candidateMoves
                } catch {
                    $termination = 'process exit'
                    $result = '*'
                    $moveRecords.Add([pscustomobject]$record)
                    break
                }
                $record.replay_legal = $moveReplay.legal
                $moveRecords.Add([pscustomobject]$record)
                if (-not $moveReplay.legal) {
                    $termination = 'illegal move'
                    $result = '*'
                    break
                }

                $moves.Add($search.move)
                $rootFen = $moveReplay.fen
                $result = $moveReplay.result
                if ($result -ne '*') {
                    $termination = $moveReplay.termination
                }
            }

            if ($null -eq $termination) {
                $termination = 'max plies'
                $result = '*'
            }

            $whiteName = if ($gameKoiColor -ceq 'white') { $koiEngine.Name } else { $opponentEngine.Name }
            $blackName = if ($gameKoiColor -ceq 'black') { $koiEngine.Name } else { $opponentEngine.Name }
            $game = [ordered]@{
                position = $position.Name
                initial_fen = $position.Fen
                round = $gameIndex
                koi_color = $gameKoiColor
                koi_random_seed = $gameKoiRandomSeed
                result = $result
                winner = Get-Winner $result
                termination = $termination
                book_used = (@($moveRecords | Where-Object { $_.book_used }).Count -gt 0)
                process_status = $processStatus
                moves = @($moveRecords)
            }
            $gameObject = [pscustomobject]$game
            $gameRecords.Add($gameObject)
            $pgnGames.Add((Format-Pgn $position $gameObject $whiteName $blackName $pgnTimeControl))

            $elapsedSeconds = ([DateTime]::UtcNow - $matchStartedUtc).TotalSeconds
            if ($Sprt) {
                # Sequential testing needs a decisive or drawn score for every
                # game. Games that simply run into the ply cap are adjudicated
                # as draws; only process failures, timeouts, and illegal moves
                # stay outside the score (and the match aborts on those).
                if ($result -ceq '1/2-1/2' -or
                    ($result -ceq '*' -and ($termination -ceq 'max plies' -or $termination -ceq 'rule draw'))) {
                    ++$sprtDraws
                } elseif ($result -ceq '1-0' -or $result -ceq '0-1') {
                    $koiWon = ($result -ceq '1-0' -and $gameKoiColor -ceq 'white') -or
                        ($result -ceq '0-1' -and $gameKoiColor -ceq 'black')
                    if ($koiWon) {
                        ++$sprtWins
                    } else {
                        ++$sprtLosses
                    }
                } else {
                    ++$sprtAborted
                }
                $scoredGames = $sprtWins + $sprtDraws + $sprtLosses
                $sprtState = Get-SprtState -Wins $sprtWins -Draws $sprtDraws -Losses $sprtLosses `
                    -Elo0 $SprtElo0 -Elo1 $SprtElo1 -Alpha $SprtAlpha -Beta $SprtBeta
                $effectiveDecision = if ($scoredGames -ge $SprtMinGames) { $sprtState.decision } else { 'running' }
                $effectiveMaxGames = [Math]::Min($SprtMaxGames, $positions.Count * $Games)
                $sprtEta = Get-SprtEta -Llr $sprtState.llr -Lower $sprtState.lower -Upper $sprtState.upper `
                    -Games $scoredGames -MinGames $SprtMinGames -MaxGames $effectiveMaxGames `
                    -ElapsedSeconds $elapsedSeconds -Decision $effectiveDecision
                Write-Host ("[SPRT] Game {0}/{1} | +{2} ={3} -{4} | Elo: {5} | LLR: {6:F3} [{7:F3}, {8:F3}] | {9} ({10}) | Elapsed {11} | ETA {12}" -f `
                    $scoredGames, $effectiveMaxGames, $sprtWins, $sprtDraws, $sprtLosses, `
                    $(if ($null -ne $sprtState.elo) { "{0:+0.0;-0.0;0.0}" -f $sprtState.elo } else { "n/a" }), `
                    $sprtState.llr, $sprtState.lower, $sprtState.upper, $result, $termination, `
                    $sprtEta.elapsed_text, $sprtEta.eta_text)
                if ($scoredGames -ge $SprtMinGames) {
                    if ($sprtState.decision -ne 'running') {
                        $stopMatches = $true
                    }
                }
                if ($scoredGames -ge $SprtMaxGames) {
                    $stopMatches = $true
                }
            } else {
                $totalPlanned = $positions.Count * $Games
                $matchEta = Get-LinearEta -Completed $gameRecords.Count -Total $totalPlanned -ElapsedSeconds $elapsedSeconds
                Write-Host ("[Match] Game {0}/{1} | {2} ({3}, {4}) | Elapsed {5} | ETA {6}" -f `
                    $gameRecords.Count, $totalPlanned, $result, $gameKoiColor, $termination, `
                    $matchEta.elapsed_text, $matchEta.eta_text)
            }
        }
    }
}
finally {
    $koiStop = if ($null -ne $koiEngine -and $koiEngine.Retired -and $null -ne $koiEngine.StopResult) {
        $koiEngine.StopResult
    } else {
        Stop-UciEngine $koiEngine
    }
    $opponentStop = if ($null -ne $opponentEngine -and $opponentEngine.Retired -and $null -ne $opponentEngine.StopResult) {
        $opponentEngine.StopResult
    } else {
        Stop-UciEngine $opponentEngine
    }
    foreach ($game in $gameRecords) {
        if ($game.process_status.koi -eq 'running') {
            $game.process_status.koi = $koiStop.status
        }
        if ($game.process_status.opponent -eq 'running') {
            $game.process_status.opponent = $opponentStop.status
        }
    }
}

# Distinct games actually played. Koi's RandomSeed only seeds opening-book
# choice, so seeds cannot make two deterministic games distinct; the identity
# is the recorded move sequence (with the Koi color), exactly as net_match.ps1
# and sprt_compare.ps1 compute it. Identical sequences flag the report invalid.
$gameMoveHashes = [System.Collections.Generic.List[object]]::new()
foreach ($game in $gameRecords) {
    $gameMoves = @($game.moves | ForEach-Object { [string]$_.move })
    $gameMoveHashes.Add([pscustomobject]@{
        move_hash = Get-MoveSequenceHash -KoiColor $game.koi_color -Moves $gameMoves
    })
}
$duplicateAnalysis = Get-DuplicateGameAnalysis -Games @($gameMoveHashes)
$effectiveGames = $duplicateAnalysis.effective_games
$duplicateGamesDetected = $duplicateAnalysis.duplicate_games_detected

$koiEvaluatorAttestation = Get-KoiEvaluatorAttestation $koiEngine $koiStop

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$resolvedOutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$stamp = ((Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss-fff')) + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$basePath = Join-Path $resolvedOutputDirectory "koi-uci-match-$stamp"

$engineSummary = @(
    [ordered]@{
        label = 'Koi'
        path = $koiExecutable
        name = $koiEngine.Name
        version = Get-EngineVersion $koiEngine.Name
        hashes = [ordered]@{ executable_sha256 = Get-EngineSha256 $koiExecutable }
        identity = @($koiEngine.Handshake | Where-Object { $_ -match '^id ' })
        handshake = @($koiEngine.Handshake)
        options = @($koiEngine.SentOptions)
        process_status = $koiStop.status
        exit_code = $koiStop.exit_code
        stderr = $koiStop.stderr
        evaluator_evidence = Get-EngineEvaluatorEvidence $koiEngine $koiStop
    },
    [ordered]@{
        label = 'Opponent'
        path = $opponentExecutable
        name = $opponentEngine.Name
        version = Get-EngineVersion $opponentEngine.Name
        hashes = [ordered]@{ executable_sha256 = Get-EngineSha256 $opponentExecutable }
        identity = @($opponentEngine.Handshake | Where-Object { $_ -match '^id ' })
        handshake = @($opponentEngine.Handshake)
        options = @($opponentEngine.SentOptions)
        process_status = $opponentStop.status
        exit_code = $opponentStop.exit_code
        stderr = $opponentStop.stderr
        evaluator_evidence = Get-EngineEvaluatorEvidence $opponentEngine $opponentStop
    }
)

$packageBinding = if ($null -eq $packageBindingInput) {
    $null
} else {
    [ordered]@{
        schema = 'koi-package-binding-v1'
        package_manifest_filename = [System.IO.Path]::GetFileName($packageBindingInput.package_manifest_path)
        package_manifest_sha256 = $packageBindingInput.package_manifest_sha256
        package_archive_filename = [System.IO.Path]::GetFileName($packageBindingInput.package_archive_path)
        package_archive_sha256 = $packageBindingInput.package_archive_sha256
        source_commit = $packageBindingInput.source_commit
        source_dirty = $packageBindingInput.source_dirty
        executable_identity = [ordered]@{
            path = $engineSummary[0].path
            package_relative_path = $packageBindingInput.executable_package_relative_path
            name = $engineSummary[0].name
            version = $engineSummary[0].version
            sha256 = $packageBindingInput.executable_sha256
        }
    }
}

# Book policy is a configuration claim; observed usage is the evidence.
$koiBookGames = @($gameRecords | Where-Object {
    @($_.moves | Where-Object { $_.engine_label -ceq 'Koi' -and $_.book_used }).Count -gt 0
}).Count
$book = [ordered]@{
    enabled = $KoiOwnBookEnabled
    state = if ($KoiOwnBookEnabled) {
        if ($koiBookGames -gt 0) { 'active-observed' } else { 'configured-not-observed' }
    } else { 'disabled' }
    path = if ($KoiOwnBookEnabled) { $KoiBookFile } else { $null }
    random = $KoiBookRandomEnabled
    games_with_book = $koiBookGames
}

$measurement = [ordered]@{
    network = [ordered]@{
        enabled = $false
        state = 'disabled'
        reason = 'the local UCI match harness performs no network access'
    }
    book = $book
    tablebase = [ordered]@{
        enabled = $false
        state = 'disabled'
        path = $null
    }
    hardware = Get-HardwareMetadata
    time_control = Get-TimeControlMetadata
}

$sprtSummary = if ($Sprt) {
    $finalState = Get-SprtState -Wins $sprtWins -Draws $sprtDraws -Losses $sprtLosses `
        -Elo0 $SprtElo0 -Elo1 $SprtElo1 -Alpha $SprtAlpha -Beta $SprtBeta
    [ordered]@{
        enabled = $true
        elo0 = $SprtElo0
        elo1 = $SprtElo1
        alpha = $SprtAlpha
        beta = $SprtBeta
        min_games = $SprtMinGames
        max_games = $SprtMaxGames
        llr = $finalState.llr
        lower = $finalState.lower
        upper = $finalState.upper
        decision = if ($finalState.decision -eq 'running' -or $finalState.games -lt $SprtMinGames) { 'inconclusive' } else { $finalState.decision }
        games = $finalState.games
        wins = $finalState.wins
        draws = $finalState.draws
        losses = $finalState.losses
        aborted = $sprtAborted
        elo = $finalState.elo
    }
} else {
    [ordered]@{
        enabled = $false
        decision = 'disabled'
    }
}

$report = [ordered]@{
    schema = 'koi-uci-match-v2'
    generated_utc = (Get-Date).ToUniversalTime().ToString('o')
    hardware = $measurement.hardware
    measurement = $measurement
    configuration = [ordered]@{
        depth = $Depth
        movetime_ms = $MovetimeMs
        nodes = $Nodes
        threads = $Threads
        speed = 100
        hash_mb = $Hash
        max_plies = $MaxPlies
        timeout_ms = $TimeoutMilliseconds
        protocol_timeout_ms = $TimeoutMilliseconds
        games_per_position = $Games
        effective_games = $effectiveGames
        duplicate_games_detected = $duplicateGamesDetected
        report_valid = -not $duplicateGamesDetected
        duplicate_game_groups = @($duplicateAnalysis.duplicate_groups)
        paired_colors = [bool]$PairedColors
        koi_color = $KoiColor
        time_control = $pgnTimeControl
        koi_random_seed = $KoiRandomSeed
        koi_random_seed_base = $koiRandomSeedBase
        koi_own_book = $KoiOwnBookEnabled
        koi_book_file = $KoiBookFile
        koi_book_depth = $KoiBookDepth
        koi_book_random = $KoiBookRandomEnabled
        opponent_own_book = $OpponentOwnBookEnabled
        opponent_limit_strength = ($null -ne $OpponentEloAnchor)
        opponent_elo = $OpponentEloAnchor
        compact_search_info = [bool]$CompactSearchInfo
        batch_id = $BatchId
        run_label = $RunLabel
        koi_evaluator_mode = $reportedKoiEvaluatorMode
        koi_evalfile_path = $resolvedKoiEvalFile
        koi_evalfile_sha256 = $koiEvalFileSha256
        koi_evaluator_attestation = $koiEvaluatorAttestation
        time_control_metadata = $measurement.time_control
    }
    engines = $engineSummary
    package_binding = $packageBinding
    positions = @($positions)
    games = @($gameRecords)
    sprt = $sprtSummary
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$jsonPath = "$basePath.json"
$pgnPath = "$basePath.pgn"
foreach ($artifact in @(
    @{ Path = $jsonPath; Content = (($report | ConvertTo-Json -Depth 12) + "`n") },
    @{ Path = $pgnPath; Content = (($pgnGames -join "`r`n") + "`r`n") }
)) {
    $stage = "$($artifact.Path).tmp.$PID.$([guid]::NewGuid().ToString('N'))"
    try {
        [System.IO.File]::WriteAllText($stage, $artifact.Content, $utf8NoBom)
        Move-Item -LiteralPath $stage -Destination $artifact.Path -Force
    } finally {
        if (Test-Path -LiteralPath $stage -PathType Leaf) {
            Remove-Item -LiteralPath $stage -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Output "json $jsonPath"
Write-Output "pgn $pgnPath"
