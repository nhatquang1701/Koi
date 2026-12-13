param(
    [Parameter(Mandatory = $true)]
    [string]$EnginePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $EnginePath -PathType Leaf)) {
    throw "engine executable is missing: $EnginePath"
}

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$matchScript = Join-Path $repositoryRoot 'tools/stability/uci_match.ps1'
$openingFile = Join-Path $repositoryRoot 'tests/data/openings/openings-basic.txt'
$binarySuffix = if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' }
if (-not (Test-Path -LiteralPath $matchScript -PathType Leaf)) {
    throw "UCI match script is missing: $matchScript"
}
if (-not (Test-Path -LiteralPath $openingFile -PathType Leaf)) {
    throw "Opening suite is missing: $openingFile"
}

$replayPath = Join-Path (Split-Path -Parent $EnginePath) "koi-replay$binarySuffix"
if (-not (Test-Path -LiteralPath $replayPath -PathType Leaf)) {
    throw "replay executable is missing: $replayPath"
}

$fixturePath = Join-Path (Split-Path -Parent $EnginePath) "uci_match_fixture$binarySuffix"
if (-not (Test-Path -LiteralPath $fixturePath -PathType Leaf)) {
    throw "UCI match fixture executable is missing: $fixturePath"
}

Import-Module ([System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../support/MatchSupport.psm1'))) -Force

$PowerShellExecutable = Get-PowerShellExecutable

function Invoke-CapturedPowerShell([string[]]$Arguments) {
    $previousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = @(& $PowerShellExecutable @Arguments 2>&1 | ForEach-Object { $_.ToString() })
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    return [pscustomobject]@{ exit_code = $exitCode; output = $output }
}

function Invoke-ScriptedMatch([string]$KoiPath, [string]$OpponentPath, [string]$OutputDirectory,
                               [int]$Games, [int]$MaxPlies, [int]$TimeoutMilliseconds = 5000,
                               [string]$OpeningFile = '', [string]$TimeControl = '',
                               [string]$KoiColor = 'white', [uint64]$KoiRandomSeed = 1,
                               [bool]$KoiOwnBook = $false, [string]$KoiBookFile = 'book.bin',
                               [int]$KoiBookDepth = 16, [string]$OpponentOwnBook = '',
                               [string]$PackageManifestPath = '', [string]$PackageArchivePath = '',
                                [switch]$Sprt, [int]$SprtMinGames = 20, [int]$SprtMaxGames = 2000,
                                [double]$SprtElo1 = 5.0,
                                [string]$KoiOptionsJsonPath = '', [string]$OpponentOptionsJsonPath = '',
                                [switch]$CompactSearchInfo, [switch]$PairedColors) {
    $optionalArguments = @()
    if (-not [string]::IsNullOrWhiteSpace($OpeningFile)) {
        $optionalArguments += @('-OpeningFile', $OpeningFile)
    }
    if (-not [string]::IsNullOrWhiteSpace($TimeControl)) {
        $optionalArguments += @('-TimeControl', $TimeControl)
    }
    if ($Sprt) {
        $optionalArguments += @('-Sprt', '-SprtMinGames', $SprtMinGames, '-SprtMaxGames', $SprtMaxGames,
            '-SprtElo1', $SprtElo1)
    }
    if ($PairedColors) {
        $optionalArguments += '-PairedColors'
    }
    if (-not [string]::IsNullOrWhiteSpace($OpponentOwnBook)) {
        $optionalArguments += @('-OpponentOwnBook', $OpponentOwnBook)
    }
    if (-not [string]::IsNullOrWhiteSpace($PackageManifestPath)) {
        $optionalArguments += @('-PackageManifestPath', $PackageManifestPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($PackageArchivePath)) {
        $optionalArguments += @('-PackageArchivePath', $PackageArchivePath)
    }
    if (-not [string]::IsNullOrWhiteSpace($KoiOptionsJsonPath)) {
        $optionalArguments += @('-KoiOptionsJsonPath', $KoiOptionsJsonPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($OpponentOptionsJsonPath)) {
        $optionalArguments += @('-OpponentOptionsJsonPath', $OpponentOptionsJsonPath)
    }
    if ($CompactSearchInfo) {
        $optionalArguments += '-CompactSearchInfo'
    }
    $matchArgs = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $matchScript,
        '-KoiPath', $KoiPath, '-OpponentPath', $OpponentPath, '-ReplayPath', $replayPath,
        '-KoiColor', $KoiColor, '-Depth', '1', '-Games', "$Games", '-MaxPlies', "$MaxPlies",
        '-TimeoutMilliseconds', "$TimeoutMilliseconds", '-OutputDirectory', $OutputDirectory,
        '-KoiRandomSeed', "$KoiRandomSeed", '-KoiOwnBook', $KoiOwnBook.ToString().ToLowerInvariant(),
        '-KoiBookFile', $KoiBookFile, '-KoiBookDepth', "$KoiBookDepth"
    ) + @($optionalArguments | ForEach-Object { "$_" })
    $captured = Invoke-CapturedPowerShell $matchArgs
    if ($captured.exit_code -ne 0) {
        throw "scripted UCI match exited with $($captured.exit_code): $($captured.output -join ' | ')"
    }
    $jsonFiles = @(Get-ChildItem -LiteralPath $OutputDirectory -Filter '*.json' -File)
    $pgnFiles = @(Get-ChildItem -LiteralPath $OutputDirectory -Filter '*.pgn' -File)
    if ($jsonFiles.Count -ne 1 -or $pgnFiles.Count -ne 1) {
        throw 'scripted UCI match must create one JSON and one PGN artifact.'
    }
    return [pscustomobject]@{
        report = Get-Content -LiteralPath $jsonFiles[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
        pgn = Get-Content -LiteralPath $pgnFiles[0].FullName -Raw -Encoding UTF8
    }
}

function Write-PackageBindingInputs([string]$PackageEnginePath, [string]$ManifestPath, [string]$ArchivePath,
                                    $SourceDirty = $false,
                                    [string]$ManifestExecutableHash = '') {
    $engineHash = (Get-FileHash -LiteralPath $PackageEnginePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($ManifestExecutableHash)) {
        $ManifestExecutableHash = $engineHash
    }
    $manifest = [ordered]@{
        schema = 'koi-package-v1'
        files = @(@{
            path = [System.IO.Path]::GetFileName($PackageEnginePath)
            size_bytes = (Get-Item -LiteralPath $PackageEnginePath).Length
            sha256 = $ManifestExecutableHash
        })
        provenance = @{
            source_commit = '0123456789abcdef0123456789abcdef01234567'
            source_dirty = $SourceDirty
        }
    }
    [System.IO.File]::WriteAllText($ManifestPath, ($manifest | ConvertTo-Json -Depth 5), [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText($ArchivePath, 'package archive fixture')
    return [pscustomobject]@{ executable_sha256 = $engineHash }
}

function Invoke-EvaluatorMatch([string]$Mode, [string]$EvalFile, [string]$OutputDirectory,
                              [int]$Threads = 1) {
    $arguments = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $matchScript,
        '-KoiPath', $EnginePath, '-OpponentPath', $EnginePath, '-ReplayPath', $replayPath,
        '-KoiEvaluatorMode', $Mode, '-Threads', "$Threads", '-Depth', '1', '-Games', '1',
        '-MaxPlies', '1', '-TimeoutMilliseconds', '30000', '-OutputDirectory', $OutputDirectory
    )
    if (-not [string]::IsNullOrWhiteSpace($EvalFile)) {
        $arguments += @('-KoiEvalFile', $EvalFile)
    }
    $captured = Invoke-CapturedPowerShell $arguments
    $output = $captured.output
    $exitCode = $captured.exit_code
    $reports = @(Get-ChildItem -LiteralPath $OutputDirectory -Filter '*.json' -File -ErrorAction SilentlyContinue)
    $report = if ($reports.Count -eq 1) {
        Get-Content -LiteralPath $reports[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    } else {
        $null
    }
    return [pscustomobject]@{ exit_code = $exitCode; output = $output; report = $report }
}

$outputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("koi-match-test-" + [guid]::NewGuid().ToString('N'))
$fenFile = Join-Path $outputDirectory 'terminal.fen'
try {
    Write-TestProgress 1 11 'baseline v2 UCI match report and PGN'
    $output = & $PowerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $EnginePath -OpponentPath $EnginePath -Depth 1 -Games 1 `
        -MaxPlies 2 -OutputDirectory $outputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "UCI match script exited with ${LASTEXITCODE}: $($output -join ' | ')"
    }

    $jsonFiles = @(Get-ChildItem -LiteralPath $outputDirectory -Filter '*.json' -File)
    $pgnFiles = @(Get-ChildItem -LiteralPath $outputDirectory -Filter '*.pgn' -File)
    if ($jsonFiles.Count -ne 1 -or $pgnFiles.Count -ne 1) {
        throw "UCI match script must create one JSON and one PGN artifact. Output: $($output -join ' | ')"
    }

    $report = Get-Content -LiteralPath $jsonFiles[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($report.schema -ne 'koi-uci-match-v2' -or $report.games.Count -ne 1) {
        throw 'UCI match JSON must identify its v2 schema and contain one game.'
    }
    $game = $report.games[0]
    if ($game.moves.Count -ne 2 -or
        $report.games[0].moves[0].move -notmatch '^[a-h][1-8][a-h][1-8][nbrq]?$') {
        throw 'UCI match JSON must record at least one legal-looking coordinate move.'
    }
    if ($game.result -ne '*' -or $game.winner -ne $null -or $game.termination -ne 'max plies') {
        throw 'A non-terminal max-ply match must remain unfinished in the v2 report.'
    }
    if ($game.process_status.koi -ne 'clean shutdown' -or
        $game.process_status.opponent -ne 'clean shutdown') {
        throw 'UCI match JSON must record clean process shutdown for both engines.'
    }
    if ($report.configuration.koi_own_book -ne $false -or
        $report.measurement.network.state -ne 'disabled' -or
        $report.measurement.book.state -ne 'disabled' -or
        $report.measurement.tablebase.state -ne 'disabled' -or
        $report.configuration.koi_evaluator_mode -ne 'classical' -or
        $null -ne $report.configuration.koi_evalfile_sha256 -or
        $report.hardware.cpu_count -lt 1 -or
        $report.configuration.run_label -ne 'measurement') {
        throw 'UCI match JSON must preserve classical defaults and record disabled measurement state and run metadata.'
    }
    $koiEngine = @($report.engines | Where-Object { $_.label -eq 'Koi' })[0]
    if ($koiEngine.options -notcontains 'setoption name OwnBook value false') {
        throw 'The default match harness must send OwnBook=false to Koi.'
    }
    foreach ($engine in @($report.engines)) {
        if ([string]::IsNullOrWhiteSpace($engine.version) -or
            [string]::IsNullOrWhiteSpace($engine.hashes.executable_sha256)) {
            throw 'UCI match JSON must record engine version and executable hash metadata.'
        }
    }
    $firstPly = $game.moves[0]
    $secondPly = $game.moves[1]
    if ($firstPly.root_fen -eq $secondPly.root_fen -or
        $firstPly.root_fen -notmatch ' w KQkq - 0 1$' -or
        $secondPly.root_fen -notmatch ' [wb] ' -or
        $firstPly.replay_legal -ne $true -or $secondPly.replay_legal -ne $true) {
        throw 'UCI match JSON must record changing actual root FENs and replay legality for every ply.'
    }
    foreach ($ply in @($firstPly, $secondPly)) {
        if ([string]::IsNullOrWhiteSpace($ply.position_command) -or
            [string]::IsNullOrWhiteSpace($ply.go_command) -or
            [string]::IsNullOrWhiteSpace($ply.engine) -or
            [string]::IsNullOrWhiteSpace($ply.engine_label) -or
            [string]::IsNullOrWhiteSpace($ply.bestmove_line) -or
            @($ply.all_info_lines).Count -lt 1) {
            throw 'UCI match JSON must preserve reproducible v2 per-ply command and engine fields.'
        }
        if ($null -eq $ply.position_classification -or
            [string]::IsNullOrWhiteSpace($ply.position_classification.phase) -or
            $ply.position_classification.side_to_move -notin @('white', 'black')) {
            throw 'UCI match JSON must classify every recorded root position.'
        }
        if ($ply.book_used) {
            if ([string]::IsNullOrWhiteSpace($ply.book_move) -or
                @($ply.infos).Count -ne 0 -or $null -ne $ply.final_info -or
                $ply.bestmove_line -notmatch ('^bestmove ' + [regex]::Escape($ply.book_move) + '$')) {
                throw 'UCI match JSON must keep book-backed plies separate from search PV fields.'
            }
        } elseif (@($ply.infos).Count -lt 1 -or $null -eq $ply.final_info -or
                  @($ply.final_info.pv).Count -lt 1) {
            throw 'UCI match JSON must preserve search info and a final PV for non-book plies.'
        }
    }
    if ($firstPly.evaluation -eq $null) {
        throw 'UCI match JSON must record the final per-move evaluation.'
    }

    Write-TestProgress 2 11 'compact search info and JSON UCI option snapshots'
    $chatterDirectory = Join-Path $outputDirectory 'compact-search-info'
    New-Item -ItemType Directory -Path $chatterDirectory -Force | Out-Null
    $chatterKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $chatterDirectory 'info-chatter-koi'
    $chatterOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $chatterDirectory 'info-chatter-opponent'
    $fullInfoMatch = Invoke-ScriptedMatch $chatterKoi.path $chatterOpponent.path `
        (Join-Path $chatterDirectory 'full') 1 2
    $compactInfoMatch = Invoke-ScriptedMatch $chatterKoi.path $chatterOpponent.path `
        (Join-Path $chatterDirectory 'compact') 1 2 -CompactSearchInfo
    $fullInfoPly = $fullInfoMatch.report.games[0].moves[0]
    $compactInfoPly = $compactInfoMatch.report.games[0].moves[0]
    if (@($fullInfoPly.all_info_lines).Count -ne 128 -or
        @($fullInfoPly.infos).Count -ne 128 -or
        $fullInfoPly.evaluation.depth -ne 128) {
        throw 'Full UCI match reports must preserve every search info line and the final evaluation.'
    }
    if ($compactInfoMatch.report.configuration.compact_search_info -ne $true -or
        @($compactInfoPly.all_info_lines).Count -ne 0 -or
        @($compactInfoPly.infos).Count -ne 1 -or
        $compactInfoPly.evaluation.depth -ne 128 -or
        [string]$compactInfoPly.evaluation.pv -ne 'e2e4') {
        throw 'Compact UCI match reports must retain the final evaluation without retaining the full info stream.'
    }

    $pgn = Get-Content -LiteralPath $pgnFiles[0].FullName -Raw -Encoding UTF8
    if ($pgn -notmatch '\[Event "Koi UCI match"\]' -or
        $pgn -notmatch '\[Result "\*"\]' -or
        $pgn -notmatch '\[MoveFormat "UCI coordinate notation"\]') {
        throw 'UCI match PGN must contain reproducibility headers.'
    }

    $jsonOptionsDirectory = Join-Path $outputDirectory 'json-options'
    $jsonOptionsMatchDirectory = Join-Path $outputDirectory 'json-options-match'
    New-Item -ItemType Directory -Path $jsonOptionsDirectory -Force | Out-Null
    $koiOptionsJsonPath = Join-Path $jsonOptionsDirectory 'koi-options.json'
    $opponentOptionsJsonPath = Join-Path $jsonOptionsDirectory 'opponent-options.json'
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($koiOptionsJsonPath, (@{ RandomSeed = '42' } | ConvertTo-Json -Compress), $utf8NoBom)
    [System.IO.File]::WriteAllText($opponentOptionsJsonPath, (@{ Contempt = '20' } | ConvertTo-Json -Compress), $utf8NoBom)
    $jsonOptionsMatch = Invoke-ScriptedMatch $EnginePath $EnginePath $jsonOptionsMatchDirectory `
        1 2 -KoiOptionsJsonPath $koiOptionsJsonPath -OpponentOptionsJsonPath $opponentOptionsJsonPath
    $jsonKoiEngine = @($jsonOptionsMatch.report.engines | Where-Object { $_.label -eq 'Koi' })[0]
    $jsonOpponentEngine = @($jsonOptionsMatch.report.engines | Where-Object { $_.label -eq 'Opponent' })[0]
    if ($jsonKoiEngine.options -notcontains 'setoption name RandomSeed value 42' -or
        $jsonOpponentEngine.options -notcontains 'setoption name Contempt value 20') {
        throw 'JSON UCI options must be applied to the selected engine role and recorded in match provenance.'
    }

    Write-TestProgress 3 11 'SPRT comparison color runs and option forwarding'
    $sprtCompareScript = Join-Path $repositoryRoot 'tools/stability/sprt_compare.ps1'
    $sprtOpeningPath = Join-Path $jsonOptionsDirectory 'sprt-opening.txt'
    [System.IO.File]::WriteAllText(
        $sprtOpeningPath, "sprt-smoke | e2e4`n", [System.Text.UTF8Encoding]::new($false))
    $sprtOutputDirectory = Join-Path $outputDirectory 'sprt-json-options'
    $sprtCompareRun = Invoke-CapturedPowerShell @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $sprtCompareScript,
        '-CandidatePath', $EnginePath, '-BaselinePath', $EnginePath, '-ReplayPath', $replayPath,
        '-OpeningFile', $sprtOpeningPath, '-Nodes', '1', '-Games', '1', '-MinGames', '2', '-MaxGames', '2',
        '-MaxPlies', '2', '-Elo0', '0', '-Elo1', '10', '-Threads', '1', '-Hash', '16',
        '-CandidateOptionsJsonPath', $koiOptionsJsonPath,
        '-BaselineOptionsJsonPath', $opponentOptionsJsonPath,
        '-OutputDirectory', $sprtOutputDirectory, '-Label', 'options-smoke'
    )
    $sprtCompareOutput = $sprtCompareRun.output
    $sprtCompareExitCode = $sprtCompareRun.exit_code
    if ($sprtCompareExitCode -ne 2) {
        throw "A one-opening SPRT smoke must be inconclusive (exit 2), got ${sprtCompareExitCode}: $($sprtCompareOutput -join ' | ')"
    }
    $sprtRoot = Get-ChildItem -LiteralPath $sprtOutputDirectory -Directory | Select-Object -First 1
    if ($null -eq $sprtRoot -or
        -not (Test-Path -LiteralPath (Join-Path $sprtRoot.FullName 'candidate-options.json')) -or
        -not (Test-Path -LiteralPath (Join-Path $sprtRoot.FullName 'baseline-options.json'))) {
        throw 'SPRT comparison must preserve candidate and baseline option snapshots.'
    }
    $sprtReports = @(Get-ChildItem -LiteralPath $sprtRoot.FullName -Filter '*.json' -File -Recurse |
        Where-Object { $_.Directory.Name -in @('white', 'black') })
    if ($sprtReports.Count -ne 2) {
        throw 'SPRT comparison must emit one match report for each color.'
    }
    foreach ($sprtReportFile in $sprtReports) {
        $sprtReport = Get-Content -LiteralPath $sprtReportFile.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
        $candidateEngine = @($sprtReport.engines | Where-Object { $_.label -eq 'Koi' })[0]
        $baselineEngine = @($sprtReport.engines | Where-Object { $_.label -eq 'Opponent' })[0]
        if ($candidateEngine.options -notcontains 'setoption name RandomSeed value 42' -or
            $baselineEngine.options -notcontains 'setoption name Contempt value 20' -or
            $sprtReport.configuration.compact_search_info -ne $true -or
            @($sprtReport.games[0].moves | Where-Object { @($_.infos).Count -gt 1 }).Count -gt 0) {
            throw 'SPRT color runs must apply and record the candidate/baseline UCI option snapshots.'
        }
    }

    Write-TestProgress 4 11 'NNUE v4/v5 evaluator attestation and rejection checks'
    $nnueDirectory = Join-Path $outputDirectory 'nnue-attestation'
    New-Item -ItemType Directory -Path $nnueDirectory -Force | Out-Null
    $nnueFixturePath = Join-Path (Split-Path -Parent $EnginePath) "koi-nnue-fixture$binarySuffix"
    if (-not (Test-Path -LiteralPath $nnueFixturePath -PathType Leaf)) {
        throw "NNUE fixture generator is missing: $nnueFixturePath"
    }
    $v4Path = Join-Path $nnueDirectory 'fixture-v4.nnue'
    $v5Path = Join-Path $nnueDirectory 'fixture-v5.nnue'
    & $nnueFixturePath --arch v4 --output $v4Path
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not generate the v4 NNUE process-test fixture.'
    }
    & $nnueFixturePath --arch v5 --output $v5Path
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not generate the v5 NNUE process-test fixture.'
    }

    $missingEvalFile = Invoke-EvaluatorMatch 'nnue-v4' '' (Join-Path $nnueDirectory 'missing-file')
    if ($missingEvalFile.exit_code -eq 0 -or
        ($missingEvalFile.output -join ' ') -notmatch 'requires -KoiEvalFile') {
        throw 'A nonclassical evaluator mode must require an EvalFile argument.'
    }
    $absentEvalFile = Invoke-EvaluatorMatch 'nnue-v4' `
        (Join-Path $nnueDirectory 'absent.nnue') (Join-Path $nnueDirectory 'absent-file')
    if ($absentEvalFile.exit_code -eq 0 -or
        ($absentEvalFile.output -join ' ') -notmatch 'Koi EvalFile is missing') {
        throw 'A nonclassical evaluator mode must reject a missing EvalFile path.'
    }

    foreach ($modeCase in @(
        @{ mode = 'nnue-v4'; path = $v4Path },
        @{ mode = 'nnue-v5'; path = $v5Path }
    )) {
        $modeDirectory = Join-Path $nnueDirectory $modeCase.mode
        $modeMatch = Invoke-EvaluatorMatch $modeCase.mode $modeCase.path $modeDirectory
        if ($modeMatch.exit_code -ne 0 -or $null -eq $modeMatch.report) {
            throw "Attested $($modeCase.mode) match failed: $($modeMatch.output -join ' | ')"
        }
        $configuration = $modeMatch.report.configuration
        $evidence = $configuration.koi_evaluator_attestation
        $expectedHash = (Get-FileHash -LiteralPath $modeCase.path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($configuration.koi_evaluator_mode -ne $modeCase.mode -or
            $configuration.koi_evalfile_sha256 -ne $expectedHash -or
            $evidence.nnue_enabled_confirmation -notmatch '^info string NNUE enabled from ' -or
            @($evidence.evalfile_rejections).Count -ne 0) {
            throw "Attested $($modeCase.mode) report must bind the selected mode and EvalFile hash to engine confirmation."
        }
    }

    Write-TestProgress 5 11 'package archive and clean-source manifest binding'
    $boundDirectory = Join-Path $outputDirectory 'package-bound'
    New-Item -ItemType Directory -Path $boundDirectory -Force | Out-Null
    $packageEnginePath = Join-Path $boundDirectory ([System.IO.Path]::GetFileName($EnginePath))
    Copy-Item -LiteralPath $EnginePath -Destination $packageEnginePath
    Copy-Item -LiteralPath $replayPath -Destination (Join-Path $boundDirectory ([System.IO.Path]::GetFileName($replayPath)))
    $boundManifestPath = Join-Path $boundDirectory 'package.json'
    $boundArchivePath = Join-Path $boundDirectory 'candidate.zip'
    $boundInputs = Write-PackageBindingInputs $packageEnginePath $boundManifestPath $boundArchivePath
    $boundMatch = Invoke-ScriptedMatch -KoiPath $packageEnginePath -OpponentPath $EnginePath `
        -OutputDirectory (Join-Path $boundDirectory 'valid') -Games 1 -MaxPlies 2 `
        -PackageManifestPath $boundManifestPath -PackageArchivePath $boundArchivePath
    $boundReport = $boundMatch.report
    $expectedArchiveHash = (Get-FileHash -LiteralPath $boundArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($boundReport.package_binding.source_dirty -ne $false -or
        $boundReport.package_binding.source_commit -ne '0123456789abcdef0123456789abcdef01234567' -or
        $boundReport.package_binding.package_archive_sha256 -ne $expectedArchiveHash -or
        $boundReport.package_binding.executable_identity.sha256 -ne $boundInputs.executable_sha256 -or
        $boundReport.package_binding.executable_identity.package_relative_path -ne [System.IO.Path]::GetFileName($packageEnginePath)) {
        throw 'UCI match JSON must bind the package archive and clean source manifest to the actual Koi executable.'
    }

    foreach ($case in @(
        @{ name = 'dirty provenance'; dirty = $true; hash = ''; expected_error = 'source provenance must be clean' },
        @{ name = 'non-Boolean dirty provenance'; dirty = 'false'; hash = ''; expected_error = 'source provenance must be clean' },
        @{ name = 'executable manifest mismatch'; dirty = $false; hash = ('f' * 64); expected_error = 'executable SHA-256 does not match' }
    )) {
        $caseDirectory = Join-Path $boundDirectory ($case.name -replace '\s+', '-')
        New-Item -ItemType Directory -Path $caseDirectory -Force | Out-Null
        $caseEnginePath = Join-Path $caseDirectory ([System.IO.Path]::GetFileName($EnginePath))
        Copy-Item -LiteralPath $EnginePath -Destination $caseEnginePath
        Copy-Item -LiteralPath $replayPath -Destination (Join-Path $caseDirectory ([System.IO.Path]::GetFileName($replayPath)))
        $caseManifest = Join-Path $caseDirectory 'package.json'
        $caseArchive = Join-Path $caseDirectory 'candidate.zip'
        [void](Write-PackageBindingInputs $caseEnginePath $caseManifest $caseArchive $case.dirty $case.hash)
        if ($case.dirty -is [string]) {
            $writtenManifest = Get-Content -LiteralPath $caseManifest -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($writtenManifest.provenance.source_dirty -isnot [string]) {
                throw 'The non-Boolean provenance test input must remain a JSON string.'
            }
        }
        $failed = $false
        $failureMessage = ''
        try {
            [void](Invoke-ScriptedMatch -KoiPath $caseEnginePath -OpponentPath $EnginePath `
                -OutputDirectory (Join-Path $caseDirectory 'output') -Games 1 -MaxPlies 2 `
                -PackageManifestPath $caseManifest -PackageArchivePath $caseArchive)
        } catch {
            $failed = $true
            $failureMessage = $_.Exception.Message
        }
        if (-not $failed) {
            throw "UCI match harness must reject $($case.name)."
        }
        if ($failureMessage -notmatch [regex]::Escape($case.expected_error)) {
            throw "UCI match harness rejected $($case.name) for an unexpected reason: $failureMessage"
        }
    }

    $wrongModeDirectory = Join-Path $nnueDirectory 'wrong-mode'
    $wrongModeMatch = Invoke-EvaluatorMatch 'nnue-v5' $v4Path $wrongModeDirectory
    if ($wrongModeMatch.exit_code -eq 0 -or
        ($wrongModeMatch.output -join ' ') -notmatch 'does not contain NNUE v5') {
        throw 'An NNUE v4 file must be rejected when v5 attestation was requested.'
    }

    $truncatedPath = Join-Path $nnueDirectory 'truncated-v4.nnue'
    $v4Bytes = [System.IO.File]::ReadAllBytes($v4Path)
    [System.IO.File]::WriteAllBytes($truncatedPath, [byte[]]$v4Bytes[0..11])
    $rejectedDirectory = Join-Path $nnueDirectory 'rejected-file'
    $rejectedMatch = Invoke-EvaluatorMatch 'nnue-v4' $truncatedPath $rejectedDirectory
    if ($rejectedMatch.exit_code -eq 0 -or
        ($rejectedMatch.output -join ' ') -notmatch 'no usable NNUE network|EvalFile rejected') {
        throw ("An EvalFile rejection must fail the attested match instead of silently falling back " +
            "(exit=$($rejectedMatch.exit_code), output=$($rejectedMatch.output -join ' | ')).")
    }

    Write-TestProgress 6 11 'terminal checkmate, threefold repetition, and illegal move adjudication'
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    [System.IO.File]::WriteAllText($fenFile, "forced-mate | 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1`n", [System.Text.UTF8Encoding]::new($false))
    $terminalOutputDirectory = Join-Path $outputDirectory 'terminal'
    $terminalOutput = & $PowerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $EnginePath -OpponentPath $EnginePath -Depth 1 -Games 1 `
        -FenFile $fenFile -OutputDirectory $terminalOutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "terminal UCI match script exited with ${LASTEXITCODE}: $($terminalOutput -join ' | ')"
    }
    $terminalJson = @(Get-ChildItem -LiteralPath $terminalOutputDirectory -Filter '*.json' -File)
    $terminalPgn = @(Get-ChildItem -LiteralPath $terminalOutputDirectory -Filter '*.pgn' -File)
    if ($terminalJson.Count -ne 1 -or $terminalPgn.Count -ne 1) {
        throw 'Terminal UCI match must create one JSON and one PGN artifact.'
    }
    $terminalReport = Get-Content -LiteralPath $terminalJson[0].FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $terminalGame = $terminalReport.games[0]
    if ($terminalGame.result -ne '1-0' -or $terminalGame.winner -ne 'white' -or
        $terminalGame.termination -ne 'checkmate' -or $terminalGame.moves.Count -ne 0) {
        throw 'Terminal UCI match must classify checkmate without asking an engine for a move.'
    }
    $terminalPgnContents = Get-Content -LiteralPath $terminalPgn[0].FullName -Raw -Encoding UTF8
    if ($terminalPgnContents -notmatch '\[Result "1-0"\]' -or $terminalPgnContents -notmatch '1-0\s*$') {
        throw 'Terminal UCI match PGN result must match the adjudicated checkmate result.'
    }

    $repetitionDirectory = Join-Path $outputDirectory 'repetition'
    New-Item -ItemType Directory -Path $repetitionDirectory -Force | Out-Null
    $whiteRepeater = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $repetitionDirectory 'white-repeater'
    $blackRepeater = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $repetitionDirectory 'black-repeater'
    $repetitionMatch = Invoke-ScriptedMatch $whiteRepeater.path $blackRepeater.path $repetitionDirectory 1 8
    $repetitionGame = $repetitionMatch.report.games[0]
    if ($repetitionGame.result -ne '1/2-1/2' -or $repetitionGame.termination -ne 'rule draw' -or
        $repetitionGame.moves.Count -ne 8) {
        throw 'Replay validation must retain the full move history when adjudicating threefold repetition.'
    }

    $illegalDirectory = Join-Path $outputDirectory 'illegal-move'
    New-Item -ItemType Directory -Path $illegalDirectory -Force | Out-Null
    $illegalKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $illegalDirectory 'illegal-koi'
    $unusedOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $illegalDirectory 'unused-opponent'
    $illegalMatch = Invoke-ScriptedMatch $illegalKoi.path $unusedOpponent.path $illegalDirectory 1 2
    $illegalGame = $illegalMatch.report.games[0]
    if ($illegalGame.termination -ne 'illegal move' -or $illegalGame.moves.Count -ne 1 -or
        $illegalGame.moves[0].move -ne '0000' -or $illegalGame.moves[0].replay_legal -ne $false) {
        throw 'An illegal bestmove must remain in the JSON diagnostic record.'
    }
    if ($illegalMatch.pgn -match '\b0000\b') {
        throw 'Rejected moves must not be serialized into PGN movetext.'
    }

    Write-TestProgress 7 11 'opening suite, 5+3 clock accounting, and invalid-opening preflight'
    $openingDirectory = Join-Path $outputDirectory 'opening-clock-book'
    New-Item -ItemType Directory -Path $openingDirectory -Force | Out-Null
    $bookKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $openingDirectory 'book-koi'
    $openingOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $openingDirectory 'opening-opponent'
    $openingMatch = Invoke-ScriptedMatch $bookKoi.path $openingOpponent.path $openingDirectory `
        1 1 5000 $openingFile '1+0' 'black' 29 $false 'fixtures\elo-book.bin' 7
    $openingReport = $openingMatch.report
    if ($openingReport.schema -ne 'koi-uci-match-v2' -or $openingReport.games.Count -ne 8 -or
        $openingReport.configuration.time_control -ne '1+0' -or
        $openingReport.configuration.koi_color -ne 'black' -or
        $openingReport.configuration.koi_random_seed -ne 29 -or
        $openingReport.configuration.koi_own_book -ne $false -or
        $openingReport.configuration.koi_book_file -ne 'fixtures\elo-book.bin' -or
        $openingReport.configuration.koi_book_depth -ne 7) {
        throw 'Opening matches must preserve the v2 report while replaying every named opening with Koi as Black.'
    }
    $expectedOpenings = @{
        e4 = @{ moves = @('e2e4'); side = 'b'; engine = 'Koi' }
        d4 = @{ moves = @('d2d4'); side = 'b'; engine = 'Koi' }
        english = @{ moves = @('c2c4'); side = 'b'; engine = 'Koi' }
        scandinavian = @{ moves = @('e2e4', 'd7d5'); side = 'w'; engine = 'Opponent' }
        french = @{ moves = @('e2e4', 'e7e6'); side = 'w'; engine = 'Opponent' }
        'caro-kann' = @{ moves = @('e2e4', 'c7c6'); side = 'w'; engine = 'Opponent' }
        sicilian = @{ moves = @('e2e4', 'c7c5'); side = 'w'; engine = 'Opponent' }
        'queens-gambit' = @{ moves = @('d2d4', 'd7d5', 'c2c4'); side = 'b'; engine = 'Koi' }
    }
    foreach ($name in $expectedOpenings.Keys) {
        $expected = $expectedOpenings[$name]
        $game = @($openingReport.games | Where-Object { $_.position -eq $name })[0]
        $expectedCommand = 'position startpos moves ' + ($expected.moves -join ' ')
        $openingMoves = @($game.moves | Select-Object -First $expected.moves.Count)
        if ($null -eq $game -or $game.koi_color -ne 'black' -or
            $game.moves.Count -ne ($expected.moves.Count + 1) -or
            (@($openingMoves.move) -join ' ') -ne ($expected.moves -join ' ') -or
            @($openingMoves | Where-Object { $_.replay_legal -ne $true }).Count -ne 0 -or
            $game.moves[$expected.moves.Count].side -ne $expected.side -or
            $game.moves[$expected.moves.Count].engine_label -ne $expected.engine -or
            $game.moves[$expected.moves.Count].position_command -ne $expectedCommand) {
            throw "Opening '$name' must replay its exact legal sequence and assign the next side to the correct engine."
        }
    }
    $e4Game = @($openingReport.games | Where-Object { $_.position -eq 'e4' })[0]
    $clockCommand = $e4Game.moves[1].go_command
    if ($clockCommand -notmatch '^go wtime 60000 btime 60000 winc 0 binc 0$') {
        throw "Clock matches must send both clocks and increments on every search. Actual: $clockCommand"
    }
    $koiOptions = @($openingReport.engines | Where-Object { $_.label -eq 'Koi' })[0].options
    foreach ($option in @(
        'setoption name RandomSeed value 29',
        'setoption name OwnBook value false',
        'setoption name BookFile value fixtures\elo-book.bin',
        'setoption name BookDepth value 7'
    )) {
        if ($koiOptions -notcontains $option) {
            throw "Koi opening-book match configuration must send '$option'."
        }
    }
    $opponentOptions = @($openingReport.engines | Where-Object { $_.label -eq 'Opponent' })[0].options
    if (@($opponentOptions | Where-Object { $_ -match '^setoption name (RandomSeed|OwnBook|BookFile|BookDepth) value ' }).Count -ne 0) {
        throw 'Koi-specific seed and book options must not be sent to the opponent.'
    }
    $equalOptionsDirectory = Join-Path $outputDirectory 'equal-baseline-options'
    New-Item -ItemType Directory -Path $equalOptionsDirectory -Force | Out-Null
    $equalOptionsMatch = Invoke-ScriptedMatch $EnginePath $EnginePath $equalOptionsDirectory 1 2 `
        -KoiRandomSeed 0 -KoiOwnBook $false -OpponentOwnBook 'false'
    $equalOpponentOptions = @($equalOptionsMatch.report.engines | Where-Object { $_.label -eq 'Opponent' })[0].options
    if ($equalOpponentOptions -notcontains 'setoption name OwnBook value false' -or
        $equalOptionsMatch.report.configuration.opponent_own_book -ne $false) {
        throw 'Explicit baseline book setting must be sent to the opponent.'
    }
    if ($e4Game.moves[1].book_used -ne $true -or $e4Game.moves[1].book_move -ne 'e7e5' -or
        $e4Game.book_used -ne $true -or
        $e4Game.moves[1].final_info -ne $null -or
        $e4Game.moves[1].all_info_lines -notcontains 'info string book move e7e5 depth 1' -or
        $openingReport.measurement.book.state -ne 'disabled' -or
        $openingReport.measurement.book.games_with_book -ne 4) {
        throw 'Book diagnostics must be recorded at move, game, and measurement levels separately from search PV information.'
    }
    $activeBookDirectory = Join-Path $outputDirectory 'active-book-observed'
    New-Item -ItemType Directory -Path $activeBookDirectory -Force | Out-Null
    $activeBookMatch = Invoke-ScriptedMatch $bookKoi.path $openingOpponent.path $activeBookDirectory `
        1 1 5000 $openingFile '1+0' 'black' 29 $true 'fixtures\elo-book.bin' 7
    if ($activeBookMatch.report.measurement.book.enabled -ne $true -or
        $activeBookMatch.report.measurement.book.state -ne 'active-observed' -or
        $activeBookMatch.report.measurement.book.games_with_book -ne 4) {
        throw 'Observed Koi book moves with OwnBook enabled must report active-observed and exact games_with_book.'
    }

    $clockDirectory = Join-Path $outputDirectory 'five-plus-three-clock'
    New-Item -ItemType Directory -Path $clockDirectory -Force | Out-Null
    $clockKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $clockDirectory 'clock-koi'
    $clockOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $clockDirectory 'clock-opponent'
    $clockMatch = Invoke-ScriptedMatch $clockKoi.path $clockOpponent.path $clockDirectory 1 3 5000 '' '5+3' 'white'
    $clockGame = $clockMatch.report.games[0]
    if ($clockMatch.report.configuration.time_control -ne '5+3' -or $clockGame.moves.Count -ne 3) {
        throw 'Clock matches must accept 5+3 and play enough plies to observe post-move accounting.'
    }
    $firstClockPly = $clockGame.moves[0]
    $secondClockPly = $clockGame.moves[1]
    $thirdClockPly = $clockGame.moves[2]
    if ($firstClockPly.elapsed_ms -le 0 -or $secondClockPly.elapsed_ms -le 0 -or
        $firstClockPly.go_command -ne 'go wtime 300000 btime 300000 winc 3000 binc 3000' -or
        $thirdClockPly.go_command -ne ("go wtime {0} btime {1} winc 3000 binc 3000" -f
            (303000 - $firstClockPly.elapsed_ms), (303000 - $secondClockPly.elapsed_ms))) {
        throw 'A 5+3 match must subtract measured move time and then add the increment before the next clock command.'
    }

    $invalidOpeningDirectory = Join-Path $outputDirectory 'invalid-opening'
    New-Item -ItemType Directory -Path $invalidOpeningDirectory -Force | Out-Null
    $invalidOpeningFile = Join-Path $invalidOpeningDirectory 'invalid-openings.txt'
    [System.IO.File]::WriteAllText($invalidOpeningFile, "illegal | e2e5`n", [System.Text.UTF8Encoding]::new($false))
    $preflightKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $invalidOpeningDirectory 'preflight-koi'
    $preflightOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $invalidOpeningDirectory 'preflight-opponent'
    $invalidOutput = & $PowerShellExecutable -NoProfile -ExecutionPolicy Bypass -File $matchScript `
        -KoiPath $preflightKoi.path -OpponentPath $preflightOpponent.path -ReplayPath $replayPath `
        -OpeningFile $invalidOpeningFile -OutputDirectory $invalidOpeningDirectory
    if ($LASTEXITCODE -eq 0 -or (Test-Path -LiteralPath $preflightKoi.log) -or
        (Test-Path -LiteralPath $preflightOpponent.log)) {
        throw 'Illegal opening moves must fail replay validation before either engine begins a game.'
    }

    Write-TestProgress 8 11 'engine timeout retirement and SPRT win/lose/balanced stopping'
    $timeoutDirectory = Join-Path $outputDirectory 'timeout'
    New-Item -ItemType Directory -Path $timeoutDirectory -Force | Out-Null
    $slowKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $timeoutDirectory 'slow-koi'
    $idleOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $timeoutDirectory 'idle-opponent'
    $timeoutMatch = Invoke-ScriptedMatch $slowKoi.path $idleOpponent.path $timeoutDirectory 2 2 1000
    $timeoutGame = $timeoutMatch.report.games[0]
    if ($timeoutMatch.report.games.Count -ne 1 -or $timeoutGame.termination -ne 'timeout' -or
        $timeoutGame.process_status.koi -ne 'timeout') {
        throw 'A timed-out engine must be retired before subsequent games can reuse it.'
    }
    $newGameCommands = @(Get-Content -LiteralPath $slowKoi.log -Encoding UTF8 | Where-Object { $_ -ceq 'ucinewgame' })
    if ($newGameCommands.Count -ne 1) {
        throw 'A timed-out engine must not receive a later-game ucinewgame command.'
    }

    # The forced-result cases use elo1=200 so a 100% score produces a decisive
    # LLR quickly; with the default elo1=5 a perfect score only gains about
    # 0.014 per game, which is correct SPRT behaviour but would not stop inside
    # a 100-game cap.
    $sprtWinDirectory = Join-Path $outputDirectory 'sprt-win'
    New-Item -ItemType Directory -Path $sprtWinDirectory -Force | Out-Null
    $mateWhite = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtWinDirectory 'mate-white'
    $passiveBlack = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtWinDirectory 'passive-black'
    $sprtWinMatch = Invoke-ScriptedMatch $mateWhite.path $passiveBlack.path $sprtWinDirectory `
        200 16 5000 '' '' 'white' 1 $false 'book.bin' 16 -Sprt -SprtMinGames 10 -SprtMaxGames 100 `
        -SprtElo1 200
    $sprtWinReport = $sprtWinMatch.report
    if ($sprtWinReport.sprt.enabled -ne $true -or $sprtWinReport.sprt.decision -ne 'accept' -or
        $sprtWinReport.sprt.games -lt 10 -or $sprtWinReport.sprt.games -ge 100 -or
        $sprtWinReport.sprt.llr -lt $sprtWinReport.sprt.upper -or
        $sprtWinReport.sprt.wins -ne $sprtWinReport.sprt.games -or
        $sprtWinReport.games.Count -ne $sprtWinReport.sprt.games) {
        throw 'An always-winning candidate must accept the SPRT alternative at the first legal stop.'
    }

    $sprtBelowMinDirectory = Join-Path $outputDirectory 'sprt-below-min-games'
    New-Item -ItemType Directory -Path $sprtBelowMinDirectory -Force | Out-Null
    $sprtBelowMinMatch = Invoke-ScriptedMatch $mateWhite.path $passiveBlack.path $sprtBelowMinDirectory `
        8 16 5000 '' '' 'white' 1 $false 'book.bin' 16 -Sprt -SprtMinGames 12 -SprtMaxGames 100 `
        -SprtElo1 200
    $sprtBelowMinReport = $sprtBelowMinMatch.report
    if ($sprtBelowMinReport.sprt.games -ne 8 -or
        $sprtBelowMinReport.sprt.llr -lt $sprtBelowMinReport.sprt.upper -or
        $sprtBelowMinReport.sprt.decision -ne 'inconclusive') {
        throw 'An SPRT run finishing below SprtMinGames must remain inconclusive even when LLR crosses a bound.'
    }

    $sprtLoseDirectory = Join-Path $outputDirectory 'sprt-lose'
    New-Item -ItemType Directory -Path $sprtLoseDirectory -Force | Out-Null
    $passiveBlackLose = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtLoseDirectory 'passive-black'
    $mateWhiteLose = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtLoseDirectory 'mate-white'
    $sprtLoseMatch = Invoke-ScriptedMatch $passiveBlackLose.path $mateWhiteLose.path $sprtLoseDirectory `
        200 16 5000 '' '' 'black' 1 $false 'book.bin' 16 -Sprt -SprtMinGames 10 -SprtMaxGames 100 `
        -SprtElo1 200
    $sprtLoseReport = $sprtLoseMatch.report
    if ($sprtLoseReport.sprt.decision -ne 'reject' -or
        $sprtLoseReport.sprt.games -lt 10 -or $sprtLoseReport.sprt.games -ge 100 -or
        $sprtLoseReport.sprt.llr -gt $sprtLoseReport.sprt.lower -or
        $sprtLoseReport.sprt.losses -ne $sprtLoseReport.sprt.games) {
        throw 'An always-losing candidate must reject the SPRT alternative at the first legal stop.'
    }

    $sprtBalancedDirectory = Join-Path $outputDirectory 'sprt-balanced'
    New-Item -ItemType Directory -Path $sprtBalancedDirectory -Force | Out-Null
    $alternatorWhite = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtBalancedDirectory 'sprt-alternator-white'
    $alternatorBlack = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtBalancedDirectory 'sprt-alternator-black'
    $sprtBalancedMatch = Invoke-ScriptedMatch $alternatorWhite.path $alternatorBlack.path $sprtBalancedDirectory `
        40 16 5000 '' '' 'white' 1 $false 'book.bin' 16 -Sprt -SprtMinGames 10 -SprtMaxGames 30
    $sprtBalancedReport = $sprtBalancedMatch.report
    if ($sprtBalancedReport.sprt.decision -ne 'inconclusive' -or
        $sprtBalancedReport.sprt.games -ne 30 -or
        $sprtBalancedReport.sprt.wins -ne 15 -or $sprtBalancedReport.sprt.losses -ne 15 -or
        $sprtBalancedReport.sprt.draws -ne 0 -or
        [Math]::Abs([double]$sprtBalancedReport.sprt.llr) -gt 0.5 -or
        $sprtBalancedReport.games.Count -ne 30) {
        throw 'A balanced candidate must run to the SPRT game cap and report inconclusive.'
    }

    # The old harness replayed -Games copies of one position with a single
    # fixed color and RandomSeed, so repeated games were byte-identical.
    # Paired games must now alternate Koi's color and every game must carry
    # its own derived RandomSeed.
    Write-TestProgress 9 11 'paired-color seed derivation and duplicate-game detection'
    $pairedDirectory = Join-Path $outputDirectory 'paired-colors'
    New-Item -ItemType Directory -Path $pairedDirectory -Force | Out-Null
    $pairedKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $pairedDirectory 'mate-white'
    $pairedOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $pairedDirectory 'passive-black'
    $pairedMatch = Invoke-ScriptedMatch $pairedKoi.path $pairedOpponent.path $pairedDirectory `
        2 16 5000 '' '' 'white' 1 $false 'book.bin' 16 -PairedColors
    $pairedReport = $pairedMatch.report
    $pairedGames = @($pairedReport.games)
    if ($pairedGames.Count -ne 2 -or
        $pairedGames[0].koi_color -ne 'white' -or $pairedGames[1].koi_color -ne 'black' -or
        $pairedGames[0].koi_random_seed -ne 1 -or $pairedGames[1].koi_random_seed -ne 2 -or
        $pairedReport.configuration.paired_colors -ne $true -or
        $pairedReport.configuration.koi_random_seed_base -ne 1 -or
        $pairedReport.configuration.effective_games -ne 2 -or
        $pairedReport.configuration.duplicate_games_detected -ne $false -or
        $pairedReport.configuration.report_valid -ne $true) {
        throw 'Paired games must alternate Koi colors and derive a distinct RandomSeed per game.'
    }
    $pairedKoiOptions = @($pairedReport.engines | Where-Object { $_.label -eq 'Koi' })[0].options
    if ($pairedKoiOptions -notcontains 'setoption name RandomSeed value 1' -or
        $pairedKoiOptions -notcontains 'setoption name RandomSeed value 2') {
        throw 'The second game of a pair must send its own derived RandomSeed to Koi.'
    }

    # Distinct seeds do not make deterministic games distinct: Koi's
    # RandomSeed only seeds opening-book choice, so two identical replays must
    # collapse into one effective game and flag the report invalid.
    $duplicateSeedDirectory = Join-Path $outputDirectory 'duplicate-play'
    New-Item -ItemType Directory -Path $duplicateSeedDirectory -Force | Out-Null
    $duplicateSeedKoi = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $duplicateSeedDirectory 'mate-white'
    $duplicateSeedOpponent = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $duplicateSeedDirectory 'passive-black'
    $duplicateSeedMatch = Invoke-ScriptedMatch $duplicateSeedKoi.path $duplicateSeedOpponent.path $duplicateSeedDirectory 2 16
    $duplicateSeedGames = @($duplicateSeedMatch.report.games)
    $duplicateSeedConfiguration = $duplicateSeedMatch.report.configuration
    if ($duplicateSeedGames.Count -ne 2 -or
        $duplicateSeedGames[0].koi_color -ne 'white' -or $duplicateSeedGames[1].koi_color -ne 'white' -or
        $duplicateSeedGames[0].koi_random_seed -eq $duplicateSeedGames[1].koi_random_seed -or
        $duplicateSeedConfiguration.paired_colors -ne $false -or
        $duplicateSeedConfiguration.effective_games -ne 1 -or
        $duplicateSeedConfiguration.duplicate_games_detected -ne $true -or
        $duplicateSeedConfiguration.report_valid -ne $false -or
        @($duplicateSeedConfiguration.duplicate_game_groups).Count -ne 1) {
        throw 'Identical deterministic play with distinct seeds must be flagged as a duplicate game, not counted twice.'
    }

    Write-TestProgress 10 11 'net_match.ps1 clean and duplicate-opening attestation'
    $netMatchScript = Join-Path $repositoryRoot 'tools/nnue/net_match.ps1'
    if (-not (Test-Path -LiteralPath $netMatchScript -PathType Leaf)) {
        throw "net match script is missing: $netMatchScript"
    }
    $netMatchDirectory = Join-Path $outputDirectory 'net-match'
    New-Item -ItemType Directory -Path $netMatchDirectory -Force | Out-Null
    # net_match.ps1 now attests the candidate container through
    # uci_match.ps1 -KoiEvalFile/-KoiEvaluatorMode, so the scenario needs a
    # real v4 NNUE fixture instead of a dummy file.
    $netNetPath = Join-Path $netMatchDirectory 'fixture-v4.nnue'
    & $nnueFixturePath --arch v4 --output $netNetPath
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not generate the v4 NNUE net-match fixture.'
    }
    $netNetSha256 = (Get-FileHash -LiteralPath $netNetPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $terminalOpeningFile = Join-Path $netMatchDirectory 'terminal-openings.txt'
    [System.IO.File]::WriteAllText($terminalOpeningFile,
        "fool-mate | f2f3 e7e5 g2g4 d8h4`nscholar-mate | e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7`n",
        [System.Text.UTF8Encoding]::new($false))
    $duplicateOpeningFile = Join-Path $netMatchDirectory 'duplicate-openings.txt'
    [System.IO.File]::WriteAllText($duplicateOpeningFile,
        "fool-mate-a | f2f3 e7e5 g2g4 d8h4`nfool-mate-b | f2f3 e7e5 g2g4 d8h4`n",
        [System.Text.UTF8Encoding]::new($false))

    $cleanNetMatchRun = Invoke-CapturedPowerShell @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $netMatchScript,
        '-NnueNet', $netNetPath, '-OpponentNet', $netNetPath, '-EnginePath', $EnginePath,
        '-Games', '4', '-Nodes', '1', '-OpeningFile', $terminalOpeningFile,
        '-OutputDirectory', (Join-Path $netMatchDirectory 'clean')
    )
    $cleanNetMatchOutput = $cleanNetMatchRun.output
    if ($cleanNetMatchRun.exit_code -ne 0) {
        throw "net_match.ps1 clean run exited with $($cleanNetMatchRun.exit_code): $($cleanNetMatchOutput -join ' | ')"
    }
    $cleanNetReport = Get-Content -LiteralPath (Join-Path (Join-Path $netMatchDirectory 'clean') 'net-match.json') `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cleanNetReport.effective_games -ne 4 -or $cleanNetReport.requested_games -ne 4 -or
        $cleanNetReport.duplicate_games_detected -ne $false -or $cleanNetReport.report_valid -ne $true -or
        $cleanNetReport.opening_file -ne (Resolve-Path -LiteralPath $terminalOpeningFile).Path -or
        $cleanNetReport.verdict -ne 'inconclusive' -or
        $cleanNetReport.koi_evaluator_mode -ne 'nnue-v4' -or
        $cleanNetReport.nnue_container_version -ne 4 -or
        $cleanNetReport.nnue_sha256 -ne $netNetSha256 -or
        $cleanNetReport.opponent_sha256 -ne $netNetSha256 -or
        $cleanNetReport.sprt.enabled -ne $true -or $cleanNetReport.sprt.elo0 -ne 0 -or
        $cleanNetReport.sprt.elo1 -ne 10 -or $cleanNetReport.sprt.alpha -ne 0.05 -or
        $cleanNetReport.sprt.beta -ne 0.05 -or $cleanNetReport.sprt.target_effective_games -ne 200 -or
        $cleanNetReport.sprt.target_met -ne $false -or $cleanNetReport.sprt.decision -ne 'inconclusive' -or
        @($cleanNetReport.game_results | Where-Object { $null -eq $_.move_hash }).Count -ne 0) {
        throw 'A distinct-opening net match must report four effective games, attested v4 containers, and an inconclusive SPRT verdict.'
    }
    if (($cleanNetMatchOutput -join ' ') -notmatch ('openings 2 ' + [regex]::Escape($terminalOpeningFile))) {
        throw 'net_match.ps1 must print the opening file it used.'
    }

    $duplicateNetMatchRun = Invoke-CapturedPowerShell @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $netMatchScript,
        '-NnueNet', $netNetPath, '-OpponentNet', $netNetPath, '-EnginePath', $EnginePath,
        '-Games', '4', '-Nodes', '1', '-OpeningFile', $duplicateOpeningFile,
        '-OutputDirectory', (Join-Path $netMatchDirectory 'duplicate')
    )
    $duplicateNetMatchOutput = $duplicateNetMatchRun.output
    if ($duplicateNetMatchRun.exit_code -ne 0) {
        throw "net_match.ps1 duplicate run exited with $($duplicateNetMatchRun.exit_code): $($duplicateNetMatchOutput -join ' | ')"
    }
    $duplicateNetReport = Get-Content -LiteralPath (Join-Path (Join-Path $netMatchDirectory 'duplicate') 'net-match.json') `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($duplicateNetReport.duplicate_games_detected -ne $true -or
        $duplicateNetReport.report_valid -ne $false -or
        $duplicateNetReport.verdict -ne 'invalid' -or
        $duplicateNetReport.effective_games -ne 2 -or
        $duplicateNetReport.requested_games -ne 4 -or
        $duplicateNetReport.games -ne 4 -or
        @($duplicateNetReport.duplicate_game_groups).Count -ne 2 -or
        @($duplicateNetReport.game_results | Where-Object { $_.move_hash } |
            ForEach-Object { $_.move_hash } | Sort-Object -Unique).Count -ne 2) {
        throw 'A net match that repeats an opening must mark the report invalid and count distinct effective games.'
    }
    if (($duplicateNetMatchOutput -join ' ') -notmatch 'duplicate games detected: 2 of 4 games' -or
        ($duplicateNetMatchOutput -join ' ') -match '\{[0-9]\}') {
        throw 'A net match with repeated move sequences must warn loudly about duplicate games with real counts.'
    }

    Write-TestProgress 11 11 'net_match.ps1 opening resolver, verdict matrix, and SPRT duplicate check'
    $netMatchTokens = $null
    $netMatchParseErrors = $null
    $netMatchAst = [System.Management.Automation.Language.Parser]::ParseFile(
        $netMatchScript, [ref]$netMatchTokens, [ref]$netMatchParseErrors)
    if ($netMatchParseErrors.Count -ne 0) {
        throw "Could not parse net_match.ps1: $($netMatchParseErrors -join '; ')"
    }
    $resolveOpeningFunction = $netMatchAst.Find({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
            $node.Name -eq 'Resolve-OpeningFile'
        }, $true)
    if ($null -eq $resolveOpeningFunction) {
        throw 'net_match.ps1 must expose Resolve-OpeningFile.'
    }
    . ([scriptblock]::Create($resolveOpeningFunction.Extent.Text))
    $resolverRoot = Join-Path $netMatchDirectory 'resolver'
    $releaseResolverRoot = Join-Path $resolverRoot 'release'
    $fallbackResolverRoot = Join-Path $resolverRoot 'fallback'
    $emptyResolverRoot = Join-Path $resolverRoot 'empty'
    $releaseOpeningDirectory = Join-Path $releaseResolverRoot 'tests/data/openings'
    $fallbackOpeningDirectory = Join-Path $fallbackResolverRoot 'tests/data/openings'
    New-Item -ItemType Directory -Path $releaseOpeningDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $fallbackOpeningDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $emptyResolverRoot -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $releaseOpeningDirectory 'openings-release-strength-160.txt'), "a | e2e4`n")
    [System.IO.File]::WriteAllText((Join-Path $releaseOpeningDirectory 'openings-curated-32.txt'), "b | d2d4`n")
    [System.IO.File]::WriteAllText((Join-Path $fallbackOpeningDirectory 'openings-curated-32.txt'), "b | d2d4`n")
    $preferredOpening = Resolve-OpeningFile -RequestedPath '' -Root $releaseResolverRoot
    $fallbackOpening = Resolve-OpeningFile -RequestedPath '' -Root $fallbackResolverRoot
    if ([System.IO.Path]::GetFileName($preferredOpening) -ne 'openings-release-strength-160.txt' -or
        [System.IO.Path]::GetFileName($fallbackOpening) -ne 'openings-curated-32.txt') {
        throw 'net_match.ps1 must prefer the 160-opening corpus and fall back to the curated book only when it is absent.'
    }
    $missingOpeningFailed = $false
    try {
        [void](Resolve-OpeningFile -RequestedPath '' -Root $emptyResolverRoot)
    } catch {
        $missingOpeningFailed = $true
    }
    if (-not $missingOpeningFailed) {
        throw 'net_match.ps1 must fail when no opening corpus is available.'
    }

    # I1: an SPRT accept below the 200-effective-game target is evidence, not a
    # promotion, so it must not report candidate-stronger.
    $verdictFunction = $netMatchAst.Find({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
            $node.Name -eq 'Get-NetMatchVerdict'
        }, $true)
    if ($null -eq $verdictFunction) {
        throw 'net_match.ps1 must expose Get-NetMatchVerdict.'
    }
    . ([scriptblock]::Create($verdictFunction.Extent.Text))
    $belowTargetVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 120 -RequestedGames 120 `
        -DuplicateGamesDetected $false -SprtDecision 'accept' -TargetMet $false
    $promotionVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 200 -RequestedGames 200 `
        -DuplicateGamesDetected $false -SprtDecision 'accept' -TargetMet $true
    $rejectVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 200 -RequestedGames 200 `
        -DuplicateGamesDetected $false -SprtDecision 'reject' -TargetMet $true
    $runningVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 40 -RequestedGames 40 `
        -DuplicateGamesDetected $false -SprtDecision 'inconclusive' -TargetMet $false
    $duplicateVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 4 -RequestedGames 4 `
        -DuplicateGamesDetected $true -SprtDecision 'accept' -TargetMet $false
    $incompleteVerdict = Get-NetMatchVerdict -Aborted 1 -Decided 3 -RequestedGames 4 `
        -DuplicateGamesDetected $false -SprtDecision 'accept' -TargetMet $false
    $bookUsedVerdict = Get-NetMatchVerdict -Aborted 0 -Decided 200 -RequestedGames 200 `
        -DuplicateGamesDetected $false -SprtDecision 'accept' -TargetMet $true -BookUsedDetected $true
    if ($belowTargetVerdict -ne 'accepted-below-target' -or
        $promotionVerdict -ne 'candidate-stronger' -or
        $rejectVerdict -ne 'candidate-weaker' -or
        $runningVerdict -ne 'inconclusive' -or
        $duplicateVerdict -ne 'invalid' -or
        $incompleteVerdict -ne 'incomplete' -or
        $bookUsedVerdict -ne 'invalid') {
        throw 'An SPRT accept below the effective-games target or with book usage must not report candidate-stronger.'
    }

    $sprtDuplicateDirectory = Join-Path $outputDirectory 'sprt-duplicate'
    New-Item -ItemType Directory -Path $sprtDuplicateDirectory -Force | Out-Null
    $duplicateCandidate = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtDuplicateDirectory 'mate-white'
    $duplicateBaseline = New-ScriptedUciEngine -FixturePath $fixturePath -Directory $sprtDuplicateDirectory 'passive-black'
    $sprtDuplicateOpeningPath = Join-Path $sprtDuplicateDirectory 'openings.txt'
    [System.IO.File]::WriteAllText($sprtDuplicateOpeningPath, "duplicate | e2e4`n", [System.Text.UTF8Encoding]::new($false))
    $sprtDuplicateRun = Invoke-CapturedPowerShell @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $sprtCompareScript,
        '-CandidatePath', $duplicateCandidate.path, '-BaselinePath', $duplicateBaseline.path, '-ReplayPath', $replayPath,
        '-OpeningFile', $sprtDuplicateOpeningPath, '-Nodes', '1', '-Games', '2', '-MinGames', '4', '-MaxGames', '4',
        '-MaxPlies', '8', '-Elo0', '0', '-Elo1', '10', '-Threads', '1', '-Hash', '16',
        '-OutputDirectory', $sprtDuplicateDirectory, '-Label', 'duplicate-smoke'
    )
    $sprtDuplicateOutput = $sprtDuplicateRun.output
    if ($sprtDuplicateRun.exit_code -ne 2) {
        throw "A duplicated-game SPRT comparison must stay inconclusive (exit 2), got $($sprtDuplicateRun.exit_code): $($sprtDuplicateOutput -join ' | ')"
    }
    if (($sprtDuplicateOutput -join ' ') -notmatch 'effective_games 2' -or
        ($sprtDuplicateOutput -join ' ') -notmatch 'requested 2 game\(s\) per opening and color' -or
        ($sprtDuplicateOutput -join ' ') -notmatch 'duplicate games detected: 2 of 4 games' -or
        ($sprtDuplicateOutput -join ' ') -match '\{[0-9]\}') {
        throw 'A color-paired SPRT run with repeated deterministic games must report distinct effective games, the requested per-opening count, and a duplicate warning with real counts.'
    }

    # Verify uci_match.ps1 Parse-InfoLine (stops PV at trailing fields like tbhits,
    # ignores info-string lines) and Merge-UciOptionsJson (normalizes JSON booleans).
    $uciMatchTokens = $null
    $uciMatchParseErrors = $null
    $uciMatchAst = [System.Management.Automation.Language.Parser]::ParseFile(
        $matchScript, [ref]$uciMatchTokens, [ref]$uciMatchParseErrors)
    if ($uciMatchParseErrors.Count -ne 0) {
        throw "Could not parse uci_match.ps1: $($uciMatchParseErrors -join '; ')"
    }
    foreach ($fnName in @('Parse-InfoLine', 'Merge-UciOptionsJson')) {
        $fnAst = $uciMatchAst.Find({
                param($node)
                $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                $node.Name -eq $fnName
            }, $true)
        if ($null -eq $fnAst) {
            throw "uci_match.ps1 must expose $fnName."
        }
        . ([scriptblock]::Create($fnAst.Extent.Text))
    }
    if ($null -ne (Parse-InfoLine 'info string depth 99 score cp -500 pv a2a3')) {
        throw 'Parse-InfoLine must ignore info string diagnostic lines.'
    }
    $parsedWithTbhits = Parse-InfoLine 'info depth 8 seldepth 11 score cp 24 nodes 1234 nps 500000 time 12 pv e2e4 e7e5 g1f3 tbhits 0'
    if ($null -eq $parsedWithTbhits -or $parsedWithTbhits.depth -ne 8 -or $parsedWithTbhits.score -ne 24 -or
        ($parsedWithTbhits.pv -join ' ') -cne 'e2e4 e7e5 g1f3') {
        throw "Parse-InfoLine must stop PV scanning before trailing tokens like tbhits; got pv='$($parsedWithTbhits.pv -join ' ')'"
    }
    $parsedWithStringTail = Parse-InfoLine 'info depth 6 score cp 12 pv e2e4 string depth 99 score cp -500'
    if ($null -eq $parsedWithStringTail -or $parsedWithStringTail.depth -ne 6 -or $parsedWithStringTail.score -ne 12 -or
        ($parsedWithStringTail.pv -join ' ') -cne 'e2e4') {
        throw 'Parse-InfoLine must ignore fields after an inline string token.'
    }
    $boolOptionsJson = Join-Path $outputDirectory 'bool-options.json'
    [System.IO.File]::WriteAllText($boolOptionsJson, '{"OwnBook": false, "UCI_ShowWDL": true, "Hash": 32}', [System.Text.UTF8Encoding]::new($false))
    $mergedOptions = @{}
    Merge-UciOptionsJson $boolOptionsJson $mergedOptions 'Test'
    if ($mergedOptions['OwnBook'] -cne 'false' -or $mergedOptions['UCI_ShowWDL'] -cne 'true' -or $mergedOptions['Hash'] -cne '32') {
        throw "Merge-UciOptionsJson must serialize JSON booleans in lowercase UCI form; got OwnBook=$($mergedOptions['OwnBook']) UCI_ShowWDL=$($mergedOptions['UCI_ShowWDL'])."
    }
}
finally {
    if (Test-Path -LiteralPath $outputDirectory) {
        for ($cleanupAttempt = 0; $cleanupAttempt -lt 5; ++$cleanupAttempt) {
            try {
                Remove-Item -LiteralPath $outputDirectory -Recurse -Force -ErrorAction Stop
                break
            } catch {
                if ($cleanupAttempt -eq 4) {
                    Remove-Item -LiteralPath $outputDirectory -Recurse -Force -ErrorAction SilentlyContinue
                } else {
                    Start-Sleep -Milliseconds 200
                }
            }
        }
    }
}
