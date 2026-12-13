#!/usr/bin/env pwsh
# Architecture-boundary regression for the 1.0.0 baseline.
#
# This test freezes the architecture that should stay valid until 2.0.0:
#  * SearchService's public header must not expose transposition-table internals;
#  * public headers may only include an allow-listed set of detail/ utilities;
#  * only the UCI controller (plus main.cpp) may include the controller header;
#  * engine core sources must not contain tooling/test data or dead modules;
#  * reliability fuzzers live in the test tree, not artifacts;
#  * the architecture contract is documented.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptDirectory '../../..'))
$failures = [System.Collections.Generic.List[string]]::new()

function Fail([string]$Message) {
    $script:failures.Add($Message)
}

function Read-RepositoryFile([string]$RelativePath) {
    return Get-Content -LiteralPath (Join-Path $repositoryRoot $RelativePath) -Raw -Encoding UTF8
}

$script:repoPrefix = $repositoryRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
$script:pathComparison = if ($env:OS -eq 'Windows_NT') {
    [System.StringComparison]::OrdinalIgnoreCase
} else {
    [System.StringComparison]::Ordinal
}

function Get-RepoRelativePath([string]$FullPath) {
    $normalized = [System.IO.Path]::GetFullPath($FullPath)
    if ($normalized.StartsWith($script:repoPrefix, $script:pathComparison)) {
        return $normalized.Substring($script:repoPrefix.Length).Replace('\', '/')
    }
    return $normalized.Replace('\', '/')
}

# 0a. Public value headers stay light: search_types forward-declares the rules
# facade instead of pulling the whole GameState header.
Write-Output '[1/4] check public headers, protocol writer purity, and detail include allowlist'
$searchTypesHeader = Read-RepositoryFile 'src/koi/search_types.hpp'
if ($searchTypesHeader -match '#include\s+"koi/game_state\.hpp"') {
    Fail 'search_types.hpp must forward-declare GameState instead of including game_state.hpp'
}
if ($searchTypesHeader -notmatch 'class GameState;') {
    Fail 'search_types.hpp must forward-declare GameState'
}

# 0. The embedding service header must not pull private detail headers.
$serviceHeader = Read-RepositoryFile 'src/koi/search_service.hpp'
if ($serviceHeader -match '#include\s+"koi/detail/') {
    Fail 'search_service.hpp must not include private detail headers'
}

# 0b. Single protocol writer: only the UCI controller may contain protocol
# output literals.  Diagnostics in engine code go through stderr/info strings
# emitted by the controller, never by formatting bestmove/uciok/readyok.
$protocolLiterals = @('"bestmove ', '"uciok', '"readyok', '"info string')
$engineSources = Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'src/koi') -Recurse -File |
    Where-Object { $_.Extension -in '.cpp', '.hpp' }
foreach ($source in $engineSources) {
    $relative = Get-RepoRelativePath $source.FullName
    if ($relative -eq 'src/koi/uci_controller.cpp') { continue }
    $content = Get-Content -LiteralPath $source.FullName -Raw -Encoding UTF8
    foreach ($literal in $protocolLiterals) {
        if ($content.Contains($literal)) {
            Fail "protocol literal $literal found outside uci_controller.cpp in $relative"
        }
    }
}

# 0c. Public headers stay lightweight: no heavy implementation/vendor includes.
$heavyPublicIncludes = @('<fstream>', '<iostream>', '"chess.hpp"', '"tbprobe.h"')
foreach ($header in Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'src/koi') -File -Filter '*.hpp') {
    $relative = Get-RepoRelativePath $header.FullName
    $content = Get-Content -LiteralPath $header.FullName -Raw -Encoding UTF8
    foreach ($include in $heavyPublicIncludes) {
        if ($content.Contains("#include $include")) {
            Fail "public header $relative must not include $include"
        }
    }
}

# 1. SearchService must not leak the transposition-table definition.
if ((Read-RepositoryFile 'src/koi/search_service.hpp') -match '#include\s+"koi/transposition_table\.hpp"') {
    Fail 'search_service.hpp must not include transposition_table.hpp (use hash_types.hpp)'
}

# 2. Public headers may only include allow-listed detail/ utilities.
$allowedDetailIncludes = @{
    'src/koi/game_state.hpp' = @('koi/detail/no_init_array.hpp')
    'src/koi/search_service.hpp' = @('koi/detail/search_constants.hpp')
}
$publicHeaders = Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'src/koi') -File -Filter '*.hpp'
foreach ($header in $publicHeaders) {
    $relative = Get-RepoRelativePath $header.FullName
    $content = Get-Content -LiteralPath $header.FullName -Raw -Encoding UTF8
    foreach ($match in [regex]::Matches($content, '#include\s+"(koi/detail/[^"]+)"')) {
        $include = $match.Groups[1].Value
        $allowed = $allowedDetailIncludes.ContainsKey($relative) -and
            $allowedDetailIncludes[$relative] -contains $include
        if (-not $allowed) {
            Fail "public header $relative includes private detail header $include"
        }
    }
}

# 3. Only the UCI controller itself may include its header within src/.
Write-Output '[2/4] check UCI controller firewall, option catalog, and test-support separation'
$controllerIncludes = Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'src') -Recurse -File |
    Where-Object { $_.Extension -in '.hpp', '.cpp' } |
    Where-Object { (Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8) -match '#include\s+"koi/uci_controller\.hpp"' }
foreach ($file in $controllerIncludes) {
    $relative = Get-RepoRelativePath $file.FullName
    if ($relative -notin @('src/koi/uci_controller.cpp', 'src/main.cpp')) {
        Fail "unexpected include of uci_controller.hpp in $relative"
    }
}

# 3b. The UCI controller header is compile-firewalled: debug logging and the
# Syzygy implementation must not be pulled in; both are behind forward
# declarations held by the controller implementation.
$uciHeader = Read-RepositoryFile 'src/koi/uci_controller.hpp'
if ($uciHeader -match '#include\s*<fstream>') {
    Fail 'uci_controller.hpp must not include <fstream> (debug log is detail::DebugLog)'
}
if ($uciHeader -match '#include\s+"koi/syzygy_tablebase\.hpp"') {
    Fail 'uci_controller.hpp must forward-declare SyzygyTablebase instead of including its header'
}
if ($uciHeader -notmatch 'class DebugLog;') {
    Fail 'uci_controller.hpp must forward-declare detail::DebugLog'
}

# 3b2. Shared option bounds live in one place; the catalog and service consume
# them rather than redefining the numbers.
$sharedBounds = Read-RepositoryFile 'src/koi/detail/search_constants.hpp'
if ($sharedBounds -notmatch 'kMaximumMultiPv') {
    Fail 'search_constants.hpp must own the shared option bounds'
}
$optionTableBounds = Read-RepositoryFile 'src/koi/detail/uci_option_table.hpp'
if (-not $optionTableBounds.Contains('#include "koi/detail/search_constants.hpp"')) {
    Fail 'uci_option_table.hpp must consume the shared option bounds'
}
if ($optionTableBounds -match 'kMaximumMultiPv\s*=') {
    Fail 'uci_option_table.hpp must not redefine the shared MultiPV bound'
}
$serviceBounds = Read-RepositoryFile 'src/koi/search_service.cpp'
if (-not $serviceBounds.Contains('#include "koi/detail/search_constants.hpp"')) {
    Fail 'search_service.cpp must consume the shared option bounds'
}

# 3c. The UCI option catalog is private detail data; the controller consumes it
# instead of defining its own copy.
$optionTablePath = Join-Path $repositoryRoot 'src/koi/detail/uci_option_table.hpp'
if (-not (Test-Path -LiteralPath $optionTablePath)) {
    Fail 'src/koi/detail/uci_option_table.hpp is missing'
} else {
    $optionTable = Get-Content -LiteralPath $optionTablePath -Raw -Encoding UTF8
    if ($optionTable -notmatch 'array<UciOptionDescriptor, 28>') {
        Fail 'the option catalog must declare the 28-entry table'
    }
    $kUciOptionsMatch = [regex]::Match($optionTable, '(?s)kUciOptions\{\{(.*?)\}\};')
    if (-not $kUciOptionsMatch.Success) {
        Fail 'could not parse kUciOptions entries in src/koi/detail/uci_option_table.hpp'
    } else {
        $entryPattern = '(?s)\{\s*"([^"]+)"\s*,\s*UciOptionKind::\w+\s*,\s*UciOptionId::\w+\s*,[^}]*?,\s*(true|false)\s*,\s*"[^"]*"\s*\}'
        $advertisedOptions = [System.Collections.Generic.List[string]]::new()
        foreach ($entry in [regex]::Matches($kUciOptionsMatch.Groups[1].Value, $entryPattern)) {
            if ($entry.Groups[2].Value -eq 'true') {
                $advertisedOptions.Add($entry.Groups[1].Value)
            }
        }
        $handshakeFixture = Read-RepositoryFile 'tests/data/uci/handshake.txt'
        $handshakeOptions = [System.Collections.Generic.List[string]]::new()
        foreach ($line in ($handshakeFixture -split "`r?`n")) {
            if ($line -match '^option name (.+?) type ') {
                $handshakeOptions.Add($Matches[1])
            }
        }
        if ($advertisedOptions.Count -eq 0 -or
            ($advertisedOptions -join ',') -cne ($handshakeOptions -join ',')) {
            Fail "advertised kUciOptions ($($advertisedOptions -join ', ')) drifted from tests/data/uci/handshake.txt ($($handshakeOptions -join ', '))"
        }
        $optionFuzzSource = Read-RepositoryFile 'tests/python/reliability/option_fuzz.py'
        $safeNamesMatch = [regex]::Match($optionFuzzSource, '(?s)SAFE_NAMES\s*=\s*\[(.*?)\]')
        if (-not $safeNamesMatch.Success) {
            Fail 'tests/python/reliability/option_fuzz.py must define SAFE_NAMES'
        } else {
            $fuzzNames = [System.Collections.Generic.HashSet[string]]::new()
            foreach ($nameMatch in [regex]::Matches($safeNamesMatch.Groups[1].Value, '"([^"]+)"')) {
                $null = $fuzzNames.Add($nameMatch.Groups[1].Value)
            }
            $missingInFuzzer = @($advertisedOptions | Where-Object { -not $fuzzNames.Contains($_) })
            if ($missingInFuzzer.Count -ne 0) {
                Fail "option_fuzz.py SAFE_NAMES is missing advertised UCI options: $($missingInFuzzer -join ', ')"
            }
        }
    }
    $controllerSource = Read-RepositoryFile 'src/koi/uci_controller.cpp'
    if ($controllerSource -match 'enum class UciOptionKind') {
        Fail 'uci_controller.cpp must not redefine the option catalog enums'
    }
    if ($controllerSource -match 'kUciOptions\s*\{\{') {
        Fail 'uci_controller.cpp must not define the option table itself'
    }
}

# 3c2. Test-only controller construction stays out of the shipped header.
$controllerHeader = Read-RepositoryFile 'src/koi/uci_controller.hpp'
if ($controllerHeader -match 'UciController\(std::istream& input, std::ostream& output,\s*std::ostream& diagnostics\);') {
    Fail 'uci_controller.hpp must not declare the test-only three-argument constructor'
}
foreach ($required in @('tests/support/uci_controller_test_support.hpp',
                        'tests/support/uci_controller_test_constructor.cpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}

# 3d. Synthetic NNUE fixtures are test support, not engine code.
$nnueSource = Read-RepositoryFile 'src/koi/nnue.cpp'
if ($nnueSource -match 'NnueNetwork::synthetic') {
    Fail 'src/koi/nnue.cpp must not define synthetic NNUE fixture factories'
}
$nnueHeader = Read-RepositoryFile 'src/koi/nnue.hpp'
if ($nnueHeader -match 'NnueNetwork::synthetic|static NnueNetwork synthetic') {
    Fail 'src/koi/nnue.hpp must not declare synthetic NNUE fixture factories'
}
foreach ($required in @('tests/support/nnue_synthetic.cpp', 'tests/support/nnue_synthetic.hpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required (synthetic fixtures) is missing"
    }
}

# 3e. The bounded root-fallback policy is its own detail unit; the driver owns
# flow and must not reintroduce the scanners inline.
Write-Output '[3/4] check detail units (root fallback, GameState impl, FEN validation, worker pools)'
foreach ($required in @('src/koi/detail/root_fallback.hpp', 'src/koi/detail/root_fallback.cpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$runnerSource = Read-RepositoryFile 'src/koi/detail/search_runner.cpp'
if ($runnerSource -match 'int short_fallback_evaluate\(') {
    Fail 'search_runner.cpp must not define the fallback evaluation helpers'
}
if ($runnerSource -notmatch '#include "koi/detail/root_fallback\.hpp"') {
    Fail 'search_runner.cpp must include detail/root_fallback.hpp'
}

# 3f2. GameState's implementation and diagnostic builder live in detail units.
foreach ($required in @('src/koi/detail/consistency.cpp',
                        'src/koi/detail/game_state_impl.hpp',
                        'src/koi/detail/native_check_probe.hpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$gameStateSourceForImpl = Read-RepositoryFile 'src/koi/game_state.cpp'
if ($gameStateSourceForImpl -match 'class GameState::Impl') {
    Fail 'game_state.cpp must not define GameState::Impl directly'
}

# 3f. Stateless FEN syntax validation is its own detail unit.
foreach ($required in @('src/koi/detail/fen_validation.hpp', 'src/koi/detail/fen_validation.cpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$gameStateSource = Read-RepositoryFile 'src/koi/game_state.cpp'
if ($gameStateSource -match 'bool valid_piece_placement\(') {
    Fail 'game_state.cpp must not define FEN syntax helpers'
}
if ($gameStateSource -notmatch '#include "koi/detail/fen_validation\.hpp"') {
    Fail 'game_state.cpp must include detail/fen_validation.hpp'
}

# 3g. Worker-pool ownership is its own detail unit; the driver only orchestrates.
foreach ($required in @('src/koi/detail/search_worker_pools.hpp',
                        'src/koi/detail/search_stats_support.hpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$runnerPools = Read-RepositoryFile 'src/koi/detail/search_runner.cpp'
foreach ($forbidden in @('class LazySmpPool', 'class RootWorkerPool', 'void accumulate_stats(')) {
    if ($runnerPools -match [regex]::Escape($forbidden)) {
        Fail "search_runner.cpp must not define $forbidden"
    }
}

# 3h. Header-defined helpers must be inline and carry their own includes.
$poolHeader = Read-RepositoryFile 'src/koi/detail/search_worker_pools.hpp'
foreach ($include in @('<condition_variable>', '<chrono>', '<functional>', '<optional>', '<algorithm>')) {
    if (-not $poolHeader.Contains("#include $include")) {
        Fail "search_worker_pools.hpp must include $include directly"
    }
}
foreach ($helper in @('safely_report_info', 'publish_iteration_lines', 'maybe_publish_interim')) {
    if (-not $poolHeader.Contains("inline void $helper(")) {
        Fail "search_worker_pools.hpp helper $helper must be inline"
    }
}
$statsHeader = Read-RepositoryFile 'src/koi/detail/search_stats_support.hpp'
if (-not $statsHeader.Contains('#include <algorithm>')) {
    Fail 'search_stats_support.hpp must include <algorithm> directly'
}
if ($statsHeader -notmatch '(?:inline|constexpr)\s+void\s+accumulate_stats\(') {
    Fail 'search_stats_support.hpp accumulate_stats must be inline or constexpr'
}

# 3i. UCI parsing/formatting helpers and NNUE container I/O stay separated
# from controller orchestration and SIMD inference kernels.
foreach ($required in @('src/koi/detail/uci_support.hpp',
                        'src/koi/detail/uci_format_helpers.hpp',
                        'src/koi/detail/uci_support.cpp',
                        'src/koi/detail/uci_formatting.cpp',
                        'src/koi/detail/uci_san_debug.cpp',
                        'src/koi/detail/classical_eval_tables.hpp',
                        'src/koi/detail/cli_flag.hpp',
                        'src/koi/detail/env_var.hpp',
                        'src/koi/detail/path_utf8.hpp',
                        'src/koi/detail/sha256.hpp',
                        'src/koi/detail/syzygy_validation.cpp',
                        'src/koi/detail/nnue_manifest.hpp',
                        'src/koi/detail/nnue_manifest.cpp',
                        'src/koi/detail/nnue_io.cpp',
                        'src/koi/detail/nnue_kernels.hpp',
                        'src/koi/detail/nnue_kernels_accumulate.hpp',
                        'src/koi/detail/nnue_kernels_v4_v9.hpp',
                        'src/koi/detail/nnue_kernels_v10_common.hpp',
                        'src/koi/detail/nnue_kernels_v10_neon.hpp',
                        'src/koi/detail/nnue_kernels_v10_avx2.hpp',
                        'src/koi/detail/nnue_kernels_v5_delta.hpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$controllerImpl = Read-RepositoryFile 'src/koi/uci_controller.cpp'
if (-not $controllerImpl.Contains('#include "koi/detail/uci_support.hpp"')) {
    Fail 'uci_controller.cpp must include detail/uci_support.hpp'
}
if ($controllerImpl -match '#include\s*<sstream>|\bstd::[io]?stringstream\b') {
    Fail 'uci_controller.cpp must parse commands via zero-copy detail/uci_support tokenizers instead of <sstream>'
}
foreach ($koiFile in $engineSources) {
    $koiRel = Get-RepoRelativePath $koiFile.FullName
    $koiText = Get-Content -LiteralPath $koiFile.FullName -Raw -Encoding UTF8
    if ($koiText -match '#include\s*<(?:sstream|iomanip)>|\bstd::[io]?stringstream\b') {
        Fail "$koiRel must use locale-independent <charconv>/string formatting instead of <sstream>/<iomanip>"
    }
}
if ($controllerImpl -match 'BoundedLineRead read_bounded_protocol_line\(|std::string format_ascii_board\(|std::string format_key_info\(|std::string format_legal_moves\(|std::string format_legal_moves_san\(|std::string format_book_entries\(|std::string format_syzygy_probe\(|std::string format_eval_summary\(|std::string format_nnue_info\(|std::string format_options_summary\(|std::vector<std::string>\s+format_perft_divide_lines\(|PerftSuiteReport\s+run_perft_suite\(|std::string format_bench_summary\(|std::string format_speedtest_summary\(|std::string format_see_result\(|std::optional<std::string>\s+move_to_san\(|std::optional<Move>\s+parse_san_move\(|std::optional<Move>\s+parse_move_uci_or_san\(|std::string format_move_history\(|std::string format_pgn\(|std::string format_epd\(|std::string format_position_debug_json\(|std::string format_hash_resize_debug_json\(|std::string format_go_debug_json\(|std::string format_search_completion_debug_json\(|std::string format_book_completion_debug_json\(|std::string format_search_move_debug_json\(|std::string format_book_move_debug_json\(|std::optional<std::string> flip_position_fen\(|std::optional<ParsedCliPosition>\s+parse_cli_position_with_history\(|std::optional<GameState>\s+parse_cli_position_spec\(|std::optional<ParsedEpdPrefix>\s+parse_epd_prefix\(|std::optional<std::pair<std::string, std::string>>\s+parse_xboard_option_assignment\(|std::optional<std::chrono::milliseconds>\s+parse_xboard_centiseconds_ms\(|bool is_bare_coordinate_move_token\(') {
    Fail 'uci_controller.cpp must not redefine extracted detail/uci_support helpers'
}
$nnueImpl = Read-RepositoryFile 'src/koi/nnue.cpp'
if (-not $nnueImpl.Contains('#include "koi/detail/nnue_manifest.hpp"') -or
    -not $nnueImpl.Contains('#include "koi/detail/nnue_kernels.hpp"')) {
    Fail 'nnue.cpp must include detail/nnue_manifest.hpp and detail/nnue_kernels.hpp'
}
if ($nnueImpl -match 'class Sha256|NnueLoader::serialize\(|accumulate_hidden_scalar\(') {
    Fail 'nnue.cpp must not redefine extracted detail/nnue_io container I/O or detail/nnue_kernels math kernels'
}
$nnueIoImpl = Read-RepositoryFile 'src/koi/detail/nnue_io.cpp'
if ($nnueIoImpl -match 'validate_nnue_manifest\(|compute_tensor_layout\(') {
    # nnue_io.cpp calls them via detail::, never defines them locally.
    if ($nnueIoImpl -match '(?m)^(?:std::optional<NnueError>|NnueTensorLayout)\s+(?:detail::)?(?:validate_nnue_manifest|compute_tensor_layout)\(') {
        Fail 'detail/nnue_io.cpp must not redefine extracted detail/nnue_manifest.cpp validation helpers'
    }
}

# 3j. Pre-boot CLI parsing and zero-network command handlers stay isolated from
# controller internals and wire protocol emission literals.
foreach ($required in @('src/cli_support.hpp', 'src/cli_support.cpp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot $required))) {
        Fail "$required is missing"
    }
}
$cmakeCli = Read-RepositoryFile 'CMakeLists.txt'
if ($cmakeCli -notmatch [regex]::Escape('src/cli_support.cpp')) {
    Fail 'CMakeLists.txt must register src/cli_support.cpp'
}
foreach ($cliFile in @('src/cli_support.hpp', 'src/cli_support.cpp')) {
    $cliContent = Read-RepositoryFile $cliFile
    if ($cliContent.Contains('koi/uci_controller.hpp')) {
        Fail "$cliFile must not include koi/uci_controller.hpp"
    }
    foreach ($forbiddenLiteral in @('"uciok', '"readyok', '"bestmove ')) {
        if ($cliContent.Contains($forbiddenLiteral)) {
            Fail "$cliFile must not emit protocol literal $forbiddenLiteral"
        }
    }
}
$mainSource = Read-RepositoryFile 'src/main.cpp'
if ($mainSource -notmatch 'resolve_boot_nnue_path\(' -or $mainSource -match 'discover_nnue_network\(') {
    Fail 'src/main.cpp must delegate NNUE discovery to resolve_boot_nnue_path() instead of calling discover_nnue_network() directly'
}
$cliSupportImpl = Read-RepositoryFile 'src/cli_support.cpp'
if ($cliSupportImpl -notmatch 'discover_opening_book\(' -or $cliSupportImpl.Contains('"koi.bin"')) {
    Fail 'src/cli_support.cpp must delegate book discovery to discover_opening_book() instead of hardcoding candidate paths'
}

# 3k. Production engine and CLI tool sources stay locale-independent (no <cctype>),
# read environment variables through detail/env_var.hpp (no raw std::getenv), avoid
# legacy shell/ANSI C file APIs, avoid Windows-unsafe path::string() outside POSIX
# branches, and guard every <windows.h> include with WIN32_LEAN_AND_MEAN + NOMINMAX.
$cctypePattern = '#include\s*<cctype>|\b(?:std::)?(?:is(?:space|upper|lower|digit|alpha|alnum|xdigit|print|cntrl|punct|graph)|to(?:upper|lower))\s*\('
$unsafeLegacyIoPattern = '(?<![.\w>])(?:std::)?(?:_?popen|_?sopen_s|fopen|system)\s*\('
$posixPathStringAllowlist = @(
    'src/koi/cpu_variant_selector.cpp',
    'src/koi/syzygy_tablebase.cpp'
)
foreach ($scanRoot in @('src', 'tools/engine')) {
    $cppFiles = Get-ChildItem -LiteralPath (Join-Path $repositoryRoot $scanRoot) -Recurse -File -Include '*.cpp','*.hpp'
    foreach ($cppFile in $cppFiles) {
        $cppContent = Get-Content -LiteralPath $cppFile.FullName -Raw -Encoding UTF8
        $rel = $cppFile.FullName.Substring($repositoryRoot.Length + 1).Replace('\', '/')
        if ($cppContent -match $cctypePattern) {
            Fail "$rel must not depend on locale-sensitive <cctype> functions"
        }
        if ($rel -ne 'src/koi/detail/env_var.hpp' -and $cppContent -match '\b(?:(?:std::)?getenv|_dupenv_s|_wdupenv_s|_putenv_s|_wputenv_s|setenv|unsetenv)\s*\(') {
            Fail "$rel must access environment variables via koi/detail/env_var.hpp instead of raw getenv/_dupenv_s/_wdupenv_s/_putenv_s/_wputenv_s/setenv/unsetenv"
        }
        if ($cppContent -match $unsafeLegacyIoPattern) {
            Fail "$rel must not call legacy shell/ANSI C I/O (_popen/popen/_sopen_s/fopen/system)"
        }
        if ($rel -notin $posixPathStringAllowlist -and $cppContent -match '\.string\s*\(\s*\)') {
            Fail "$rel calls .string() (use koi::detail::path_to_utf8 on std::filesystem::path for Windows UTF-8 safety)"
        }
    }
}
foreach ($winScanRoot in @('src', 'tools/engine', 'tests')) {
    $winCppFiles = Get-ChildItem -LiteralPath (Join-Path $repositoryRoot $winScanRoot) -Recurse -File -Include '*.cpp','*.hpp'
    foreach ($cppFile in $winCppFiles) {
        $cppContent = Get-Content -LiteralPath $cppFile.FullName -Raw -Encoding UTF8
        $winMatch = [regex]::Match($cppContent, '(?i)#include\s*<windows\.h>')
        if ($winMatch.Success) {
            $rel = $cppFile.FullName.Substring($repositoryRoot.Length + 1).Replace('\', '/')
            $beforeInclude = $cppContent.Substring(0, $winMatch.Index)
            if ($beforeInclude -notmatch '#define\s+WIN32_LEAN_AND_MEAN\b') {
                Fail "$rel includes <windows.h> without defining WIN32_LEAN_AND_MEAN first"
            }
            if ($beforeInclude -notmatch '#define\s+NOMINMAX\b') {
                Fail "$rel includes <windows.h> without defining NOMINMAX first"
            }
        }
    }
}

# 4. Engine core sources must not contain dead/tooling translation units.
Write-Output '[4/4] check CMake core sources, reliability fuzzer location, and architecture docs'
$cmake = Read-RepositoryFile 'CMakeLists.txt'
$coreMatch = [regex]::Match($cmake, '(?s)set\(KOI_CORE_SOURCES(.*?)\n\)')
if (-not $coreMatch.Success) {
    Fail 'could not find KOI_CORE_SOURCES in CMakeLists.txt'
} else {
    $coreSources = $coreMatch.Groups[1].Value
    if ($coreSources -notmatch 'detail/debug_log\.cpp') {
        Fail 'KOI_CORE_SOURCES must contain detail/debug_log.cpp'
    }
    foreach ($requiredSource in @('detail/uci_support.cpp', 'detail/uci_formatting.cpp', 'detail/uci_san_debug.cpp', 'detail/syzygy_validation.cpp', 'detail/nnue_io.cpp', 'detail/nnue_manifest.cpp', 'detail/polyglot_key.cpp', 'detail/root_confirmation.cpp')) {
        if ($coreSources -notmatch [regex]::Escape($requiredSource)) {
            Fail "KOI_CORE_SOURCES must contain $requiredSource"
        }
    }
    foreach ($forbidden in @('move_chooser.cpp', 'strength_suite.cpp')) {
        if ($coreSources -match [regex]::Escape($forbidden)) {
            Fail "KOI_CORE_SOURCES must not contain $forbidden"
        }
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot 'src/koi/move_chooser.hpp'))) {
    # Expected: the dead chooser was removed; nothing to do.
} else {
    Fail 'src/koi/move_chooser.hpp should not exist (dead code)'
}

# 4b. The build/test graph must never reference the evidence tree, and Windows
# manifests must keep long-path and UTF-8 activeCodePage declarations wired to
# both shipping engine binaries and CLI developer tools.
$cmakeForArtifacts = Read-RepositoryFile 'CMakeLists.txt'
if ($cmakeForArtifacts -match 'artifacts/') {
    Fail 'CMakeLists.txt must not reference artifacts/ (evidence is not a build input)'
}
$winManifest = Read-RepositoryFile 'src/koi/resources/koi_engine.manifest'
if ($winManifest -notmatch '<longPathAware\b[^>]*>true</longPathAware>') {
    Fail 'src/koi/resources/koi_engine.manifest must declare longPathAware=true'
}
if ($winManifest -notmatch '<activeCodePage\b[^>]*>UTF-8</activeCodePage>') {
    Fail 'src/koi/resources/koi_engine.manifest must declare activeCodePage=UTF-8'
}
if ($cmakeForArtifacts -notmatch 'koi_configure_windows_manifest\(') {
    Fail 'CMakeLists.txt must wire koi_engine.manifest onto Windows binaries via koi_configure_windows_manifest()'
}

# 5. Reliability fuzzers live in the test tree, not under artifacts.
$fuzzers = @('fen_fuzz.py', 'move_fuzz.py', 'option_fuzz.py', 'go_fuzz.py', 'command_fuzz.py', 'protocol_mode_fuzz.py')
foreach ($fuzzer in $fuzzers) {
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot "tests/python/reliability/$fuzzer"))) {
        Fail "missing reliability fuzzer tests/python/reliability/$fuzzer"
    }
}
$artifactFuzzers = @(Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'artifacts') -Recurse -File -Filter '*_fuzz.py' -ErrorAction SilentlyContinue)
if ($artifactFuzzers.Count -ne 0) {
    Fail "reliability fuzzers must live under tests/, found: $(($artifactFuzzers | ForEach-Object { $_.FullName }) -join ', ')"
}

# 6. The architecture contract is documented for the 1.0.0 baseline.
$architecture = Read-RepositoryFile 'docs/ARCHITECTURE.md'
foreach ($required in @('Architecture contract (1.0.0)', 'frozen for 1.0.0')) {
    if ($architecture -notmatch [regex]::Escape($required)) {
        Fail "docs/ARCHITECTURE.md is missing '$required'"
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot 'docs/CLI.md'))) {
    Fail 'docs/CLI.md is missing'
}
$mkdocsConfig = Read-RepositoryFile 'mkdocs.yml'
if ($mkdocsConfig -notmatch 'CLI\.md') {
    Fail 'mkdocs.yml must include CLI.md in site navigation'
}
$markdownFiles = Get-ChildItem -LiteralPath $repositoryRoot -Recurse -File -Filter '*.md' |
    Where-Object {
        $rel = $_.FullName.Substring($repositoryRoot.Length + 1).Replace('\', '/')
        -not $rel.StartsWith('build/') -and -not $rel.StartsWith('artifacts/') -and
        -not $rel.StartsWith('third_party/') -and -not $rel.StartsWith('.git/') -and
        -not $rel.StartsWith('.superpowers/')
    }
foreach ($mdFile in $markdownFiles) {
    $mdContent = Get-Content -LiteralPath $mdFile.FullName -Raw -Encoding UTF8
    if ($mdContent -match 'github\.(com|io)/nhatquang1701/Koi-engine') {
        $rel = $mdFile.FullName.Substring($repositoryRoot.Length + 1).Replace('\', '/')
        Fail "$rel contains stale Koi-engine repository/site URL"
    }
}

if ($failures.Count -ne 0) {
    $failures | ForEach-Object { Write-Output "FAIL: $_" }
    throw "architecture boundary violations: $($failures.Count)"
}
Write-Output 'PASS architecture boundaries'
