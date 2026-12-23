Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$workflow = Join-Path $repositoryRoot '.github/workflows/windows.yml'
$linuxWorkflow = Join-Path $repositoryRoot '.github/workflows/linux.yml'
$macosWorkflow = Join-Path $repositoryRoot '.github/workflows/macos.yml'
$docsWorkflow = Join-Path $repositoryRoot '.github/workflows/docs.yml'
$releaseWorkflow = Join-Path $repositoryRoot '.github/workflows/release.yml'
$candidateWorkflow = Join-Path $repositoryRoot '.github/workflows/release-candidate-games.yml'
$nnuePipelineDoc = Join-Path $repositoryRoot 'docs/NNUE_PIPELINE.md'
$cmake = Join-Path $repositoryRoot 'CMakeLists.txt'
if (-not (Test-Path -LiteralPath $workflow -PathType Leaf)) {
    throw "Windows CI workflow is missing: $workflow"
}
if (-not (Test-Path -LiteralPath $linuxWorkflow -PathType Leaf)) {
    throw "Linux CI workflow is missing: $linuxWorkflow"
}
if (-not (Test-Path -LiteralPath $macosWorkflow -PathType Leaf)) {
    throw "macOS CI workflow is missing: $macosWorkflow"
}
if (-not (Test-Path -LiteralPath $docsWorkflow -PathType Leaf)) {
    throw "Docs CI workflow is missing: $docsWorkflow"
}
if (-not (Test-Path -LiteralPath $releaseWorkflow -PathType Leaf)) {
    throw "Release workflow is missing: $releaseWorkflow"
}
if (-not (Test-Path -LiteralPath $candidateWorkflow -PathType Leaf)) {
    throw "Release candidate game workflow is missing: $candidateWorkflow"
}
if (-not (Test-Path -LiteralPath $nnuePipelineDoc -PathType Leaf)) {
    throw "NNUE pipeline doc is missing: $nnuePipelineDoc"
}

$content = Get-Content -LiteralPath $workflow -Raw -Encoding UTF8
$windowsFlakeMatch = [regex]::Match($content, '(?ms)^  windows-flake:\s*.*?(?=^  [a-z0-9_-]+:\s*$|\z)')
if (-not $windowsFlakeMatch.Success) {
    throw 'Windows CI workflow must define an independent Windows flake job.'
}
$windowsFlakeContent = $windowsFlakeMatch.Value
$linuxContent = Get-Content -LiteralPath $linuxWorkflow -Raw -Encoding UTF8
$macosContent = Get-Content -LiteralPath $macosWorkflow -Raw -Encoding UTF8
$docsContent = Get-Content -LiteralPath $docsWorkflow -Raw -Encoding UTF8
$releaseContent = Get-Content -LiteralPath $releaseWorkflow -Raw -Encoding UTF8
$candidateContent = Get-Content -LiteralPath $candidateWorkflow -Raw -Encoding UTF8
$nnuePipelineContent = Get-Content -LiteralPath $nnuePipelineDoc -Raw -Encoding UTF8
$cmakeContent = Get-Content -LiteralPath $cmake -Raw -Encoding UTF8
$requirements = Join-Path $repositoryRoot 'tools/measurement/requirements.txt'
if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) {
    throw "Python requirements file is missing: $requirements"
}
$requirementsContent = Get-Content -LiteralPath $requirements -Raw -Encoding UTF8

# Ubuntu 24.04 runners do not provide a cutechess apt package. Use a pinned,
# hash-checked upstream CLI bundle rather than relying on the runner image.
if ($candidateContent -match '(?m)^\s*sudo apt-get install[^\r\n]*\bcutechess\b') {
    throw 'Release candidate workflow must not install the unavailable cutechess apt package.'
}
if (-not $candidateContent.Contains('Cute_Chess-1.5.1-x86_64.AppImage') -or
    -not $candidateContent.Contains('d9448693e45bd57f1aeb32c46e94466894cd7cc5b6937effd285a02e871387b5') -or
    -not $candidateContent.Contains('APPIMAGE_EXTRACT_AND_RUN=1') -or
    -not $candidateContent.Contains('cli "$@"')) {
    throw 'Release candidate workflow must run the SHA-256-pinned Cute Chess AppImage CLI without FUSE.'
}

# Bash expands an unquoted $false before PowerShell receives the switch. Keep
# the switch literal in the Linux matrix invocation.
if (-not $candidateContent.Contains("'-OwnBook:`$false'")) {
    throw 'Release candidate workflow must quote the OwnBook false switch for Bash.'
}

function Require-WorkflowPattern([string]$Pattern, [string]$Description) {
    if ($content -notmatch $Pattern) {
        throw "Windows CI workflow must define $Description."
    }
}

function Require-CMakePattern([string]$Pattern, [string]$Description) {
    if ($cmakeContent -notmatch $Pattern) {
        throw "CMakeLists.txt must define $Description."
    }
}

function Deny-WorkflowPattern([string]$Pattern, [string]$Description) {
    if ($content -match $Pattern) {
        throw "Windows CI workflow must not define $Description."
    }
}

function Require-WindowsFlakePattern([string]$Pattern, [string]$Description) {
    if ($windowsFlakeContent -notmatch $Pattern) {
        throw "Windows flake job must define $Description."
    }
}

function Deny-WindowsFlakePattern([string]$Pattern, [string]$Description) {
    if ($windowsFlakeContent -match $Pattern) {
        throw "Windows flake job must not define $Description."
    }
}

function Require-LinuxWorkflowPattern([string]$Pattern, [string]$Description) {
    if ($linuxContent -notmatch $Pattern) {
        throw "Linux CI workflow must define $Description."
    }
}

function Require-MacOSWorkflowPattern([string]$Pattern, [string]$Description) {
    if ($macosContent -notmatch $Pattern) {
        throw "macOS CI workflow must define $Description."
    }
}

function Deny-MacOSWorkflowPattern([string]$Pattern, [string]$Description) {
    if ($macosContent -match $Pattern) {
        throw "macOS CI workflow must not define $Description."
    }
}

function Require-RequirementsPattern([string]$Pattern, [string]$Description) {
    if ($requirementsContent -notmatch $Pattern) {
        throw "tools/measurement/requirements.txt must define $Description."
    }
}

function Deny-RequirementsPattern([string]$Pattern, [string]$Description) {
    if ($requirementsContent -match $Pattern) {
        throw "tools/measurement/requirements.txt must not define $Description."
    }
}

Write-Output '[1/7] verify release-candidate and Windows CI workflow configuration'
Require-WorkflowPattern '(?m)^\s*runs-on:\s*windows-latest\s*$' 'a Windows runner'
# Four independent jobs: a failing Debug, sanitizer, or differential leg must
# not cancel the primary Release suite, and every leg uploads its own
# diagnostics.
Require-WorkflowPattern '(?m)^\s{2}release-full:\s*$' 'the full Release job'
Require-WorkflowPattern '(?m)^\s{2}debug-smoke:\s*$' 'the Debug smoke job'
Require-WorkflowPattern '(?m)^\s{2}sanitizer:\s*$' 'the AddressSanitizer job'
Require-WorkflowPattern '(?m)^\s{2}shadow-diff:\s*$' 'the differential shadow job'
Require-WorkflowPattern '(?m)^\s*timeout-minutes:\s*60\s*$' 'a Release/Debug job timeout'
Require-WorkflowPattern '(?m)^\s*timeout-minutes:\s*30\s*$' 'a differential job timeout'
Require-WorkflowPattern '(?i)tools/measurement/requirements\.txt' 'the shared Python requirements file install'
Deny-WorkflowPattern '(?i)python-chess' 'the removed python-chess dependency'
Deny-WorkflowPattern '(?i)requirements-elo-oracle' 'the removed requirements-elo-oracle.txt file'
Require-RequirementsPattern '(?i)numpy' 'the numpy dependency'
Deny-RequirementsPattern '(?i)python-chess' 'the removed python-chess dependency'
Require-WorkflowPattern '(?i)actions/checkout@v7' 'the current checkout action'
Require-WorkflowPattern '(?i)actions/setup-python@v7' 'the current Python setup action'
Require-WorkflowPattern '(?i)actions/upload-artifact@v7' 'test diagnostic artifact upload'
Require-WorkflowPattern '(?i)LastTest\.log' 'the LastTest.log diagnostic upload'
Require-WorkflowPattern '(?i)vswhere\.exe.*-latest.*-property\s+installationPath' 'vswhere Visual Studio discovery'
Require-WorkflowPattern '(?i)VsDevCmd\.bat' 'a discovered VsDevCmd path'
Require-WorkflowPattern '(?m)^\s*call\s+"%VSDEVCMD%"\s+-arch=x64\s+-host_arch=x64\s*$' 'x64 developer-environment setup'
Require-WorkflowPattern '(?m)^\s*cl\s+2>&1\s+\|\s+findstr\s+/C:"x64"\s+>nul\s*$' 'an x64 compiler assertion'
Require-WorkflowPattern '(?m)^\s*cmake\s+-S\s+\.\s+-B\s+build/ci-release\s+-G\s+Ninja\s+-DCMAKE_BUILD_TYPE=Release\s+-DCMAKE_CXX_COMPILER=cl\s+-DKOI_WARNINGS_AS_ERRORS=ON\s*$' 'the Release CMake configure command'
Require-WorkflowPattern '(?m)^\s*cmake\s+-S\s+\.\s+-B\s+build/ci-debug\s+-G\s+Ninja\s+-DCMAKE_BUILD_TYPE=Debug\s+-DCMAKE_CXX_COMPILER=cl\s+-DKOI_WARNINGS_AS_ERRORS=ON\s*$' 'the Debug CMake configure command'
Require-WorkflowPattern '(?m)^\s*cmake\s+--build\s+build/ci-release\s+--config\s+Release\s*$' 'the Release build command'
Require-WorkflowPattern '(?m)^\s*cmake\s+--build\s+build/ci-debug\s+--config\s+Debug\s*$' 'the Debug build command'
Require-WorkflowPattern '(?m)^\s*ctest\s+--test-dir\s+build/ci-release\s+-C\s+Release\s+-j\s+4\s+--repeat\s+until-pass:2\s+--output-on-failure\s+--output-junit\s+build/ci-release/ctest-junit\.xml\s*$' 'the parallel Release CTest command'
Require-WorkflowPattern '(?m)^\s*ctest\s+--test-dir\s+build/ci-debug\s+-C\s+Debug\s+-j\s+4\s+-LE\s+heavy\s+--repeat\s+until-pass:2\s+--output-on-failure\s+--output-junit\s+build/ci-debug/ctest-junit\.xml\s*$' 'the bounded Debug smoke CTest command'
Require-WorkflowPattern '(?m)^\s*ctest\s+--test-dir\s+build/ci-release\s+-C\s+Release\s+-R\s+koi_shadow_diff_tests\s+--output-on-failure\s*$' 'the differential CTest command'
Require-WorkflowPattern '(?m)^\s*cmake\s+-S\s+\.\s+-B\s+build/ci-asan\s+-G\s+Ninja\s+-DCMAKE_BUILD_TYPE=Debug\s+-DCMAKE_CXX_COMPILER=cl\s+-DKOI_SANITIZE=ON\s+-DKOI_WARNINGS_AS_ERRORS=ON\s*$' 'the AddressSanitizer CMake configure command'
Require-WorkflowPattern '(?m)^\s*ctest\s+--test-dir\s+build/ci-asan\s+-C\s+Debug\s+-j\s+2\s+-L\s+unit\s+-LE\s+heavy\s+--output-on-failure\s+--output-junit\s+build/ci-asan/ctest-junit\.xml\s*$' 'the AddressSanitizer CTest command'
Require-WorkflowPattern '(?i)koi_protocol_mode_fuzz_process' 'multi-protocol ASan reliability coverage'
Require-WorkflowPattern '(?i)koi_protocol_fuzz_process\|koi_protocol_option_churn_process\|koi_protocol_broken_pipe_process\|koi_fen_fuzz_process\|koi_move_fuzz_process\|koi_option_fuzz_process\|koi_go_fuzz_process\|koi_command_fuzz_process\|koi_protocol_mode_fuzz_process' 'full 9-test ASan reliability sweep'
Require-WorkflowPattern '(?i)-R "\^koi_replay_tests\$"' 'koi_replay_tests coverage under Windows ASan'
Require-WorkflowPattern '(?i)--target\s+koi\s+koi_avx2\s+koi_avx512\s+koi_replay\s+koi_test_nnue_fixture' 'koi_replay in Windows packaging build targets'
Require-CMakePattern '(?s)function\s*\(\s*koi_add_python_unittest\b.*?set_tests_properties\s*\(\s*\$\{test_name\}\s+PROPERTIES.*?LABELS\s+"python".*?endfunction\s*\(\s*\)' 'automatic python label assignment inside koi_add_python_unittest'
foreach ($pySuite in @(
    'spsa_search_python',
    'nnue_info_python',
    'validate_corpus_perspective_python',
    'book_audit_python',
    'gigabase_extract_python',
    'tune_eval_python',
    'polyglot_python',
    'koi_bot_script_python',
    'workflow_hygiene_python',
    'test_support_python',
    'fuzz_common_python'
)) {
    Require-CMakePattern "(?i)koi_add_python_unittest\s*\(\s*$([regex]::Escape($pySuite))\b" "registration of $pySuite"
}
Require-CMakePattern '(?s)TEST\s+nnue_training_python.*?KOI_NNUE_BOUNDARY_EXE=\$<TARGET_FILE:nnue_boundary_tests>' 'C++ boundary executable wiring for nnue_training_python'
Require-CMakePattern '(?i)add_custom_target\s*\(\s*koi_unit_tests\b' 'the koi_unit_tests aggregate target'
Require-CMakePattern '(?i)add_dependencies\s*\(\s*koi_unit_tests\s+koi_test_nnue_fixture\s*\)' 'fixture generation dependency on koi_unit_tests'
Require-CMakePattern '(?i)koi_add_python_unittest\s*\(\s*prepare_pages_python\s+tests/python/docs/prepare_pages_test\.py\s*\)' 'the prepare_pages_python test registration'
Require-WorkflowPattern '(?i)-DKOI_BUILD_SHADOW_DIFF=ON' 'the opt-in differential configure switch'

# The Windows packaging job builds the release zip with the shared release
# tooling and verifies the manifest, checksums, and extracted-engine smoke.
Write-Output '[2/7] verify Windows packaging and CMake build configuration'
Require-WorkflowPattern '(?m)^\s{2}windows-package:\s*$' 'the Windows packaging job'
Require-WorkflowPattern '(?i)tools/build/package_release\.ps1' 'the shared packaging script'
Require-WorkflowPattern '(?i)tests/integration/packaging/package_release_test\.ps1' 'the packaging manifest and archive smoke test'
Require-WorkflowPattern '(?i)koi-v2\.0\.0\.zip' 'the Windows package archive name'
Require-WorkflowPattern '(?i)koi-v2\.0\.0\.zip\.sha256' 'the Windows package checksum sidecar'
Require-WorkflowPattern '(?i)koi-v2\.0\.0\.package\.json' 'the external Windows package manifest'
Require-WorkflowPattern '(?i)Control Flow Guard' 'the Windows PE Control Flow Guard check'
Require-CMakePattern '(?i)check_ipo_supported' 'an IPO/LTO capability check'
Require-CMakePattern '(?i)CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE\s+ON' 'portable Release IPO/LTO'
Require-CMakePattern '(?i)/arch:AVX2' 'the AVX2 Release optimization flag'
Require-CMakePattern '(?i)/arch:AVX512' 'the AVX-512 Release optimization flag'
Require-CMakePattern '(?i)TB_NO_HW_POP_COUNT' 'the baseline Fathom popcount fallback'
Require-CMakePattern '(?i)KOI_CPU_SELECTOR' 'the automatic CPU variant selector'
Require-CMakePattern '(?i)cpu_variant_selector\.cpp' 'the isolated CPU variant selector launcher unit'
Require-CMakePattern '(?i)koi_configure_shipping_metadata' 'the shipping binary metadata/hardening helper'
Require-CMakePattern '(?i)/guard:cf' 'MSVC Control Flow Guard compilation'
Require-CMakePattern '(?i)/GUARD:CF' 'MSVC Control Flow Guard linking'
Require-CMakePattern '(?i)/CETCOMPAT' 'MSVC shadow stack compatibility linking'
Require-CMakePattern '(?i)/PDBALTPATH:%_PDB%' 'MSVC reproducible PDB path stripping'
Require-CMakePattern '(?i)koi_engine\.manifest' 'the Windows application manifest'
Require-CMakePattern '(?i)koi_engine\.rc\.in' 'the Windows PE VERSIONINFO template'
Require-CMakePattern '(?i)CONFIG:Release.*:/O2' 'the Release compiler optimization level'
Require-CMakePattern '(?i)CONFIG:Release.*:/DNDEBUG' 'the Release assertion configuration'
Require-CMakePattern '(?i)CONFIG:Release' 'a Release-only AVX2 configuration guard'
Require-CMakePattern '(?i)project\s*\(\s*koi\s+VERSION\s+2\.0\.0' 'the v2.0.0 project identity'
Require-CMakePattern '(?i)CMAKE_MSVC_RUNTIME_LIBRARY' 'the static MSVC runtime policy'
Require-CMakePattern '(?i)FILE_SET\s+CXX_MODULES' 'the C++26 named-module source set'
Require-CMakePattern '(?i)KOI_BUILD_SHADOW_DIFF' 'the opt-in differential test switch'
Require-CMakePattern '(?i)elseif\s*\(\s*UNIX\s*\)' 'the x86-64 Linux platform branch'
Require-CMakePattern '(?i)KOI_BUILD_MODULES' 'the C++26 module auto-detection switch'
Require-CMakePattern '(?i)KOI_STATIC_RUNTIME' 'the static libstdc++/libgcc release policy'
Require-CMakePattern '(?i)koi_arch_compile_option' 'the per-compiler architecture flag mapping'
Require-CMakePattern '(?i)-mavx2' 'the GCC/Clang AVX2 optimization flag'
Require-CMakePattern '(?i)-mavx512f' 'the GCC/Clang AVX-512 optimization flag'
Require-CMakePattern '(?i)KOI_SANITIZE' 'the AddressSanitizer build option'
Require-CMakePattern '(?i)KOI_WARNINGS_AS_ERRORS' 'the warnings-as-errors build option'
Require-CMakePattern '(?i)fsanitize=address' 'the MSVC AddressSanitizer flag'

# The Linux legs: GCC, Clang, the modules-off fallback, and the portable tarball.
Write-Output '[3/7] verify Linux CI workflow configuration'
Require-LinuxWorkflowPattern '(?m)^\s*runs-on:\s*ubuntu-24\.04\s*$' 'an Ubuntu runner'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-gcc:\s*$' 'the GCC job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-clang:\s*$' 'the Clang job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-modules-off:\s*$' 'the modules-off job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-flake:\s*$' 'the no-retry flake job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-tarball:\s*$' 'the portable tarball job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-tsan:\s*$' 'the ThreadSanitizer job'
Require-LinuxWorkflowPattern '(?m)^\s{2}linux-asan-ubsan:\s*$' 'the Linux ASan/UBSan job'
Require-LinuxWorkflowPattern '(?i)KOI_TEST_RETRIES:\s*"1"' 'the no-retry flake setting'
Require-LinuxWorkflowPattern '(?i)koi_search_tests_\[1-4\]of4' 'the repeated search shards in the flake job'
Require-LinuxWorkflowPattern '(?i)g\+\+-14' 'the GCC 14 compiler'
Require-LinuxWorkflowPattern '(?i)clang-18' 'the Clang 18 compiler'
Require-LinuxWorkflowPattern '(?i)-DCMAKE_CXX_COMPILER=g\+\+-14' 'the GCC C++ compiler selection'
Require-LinuxWorkflowPattern '(?i)-DCMAKE_CXX_COMPILER=clang\+\+-18' 'the Clang C++ compiler selection'
Require-LinuxWorkflowPattern '(?i)-DKOI_BUILD_MODULES=OFF' 'the explicit modules-off configure switch'
Require-LinuxWorkflowPattern '(?i)koi_module_tests' 'the modules-off assertion on the module test'
Require-LinuxWorkflowPattern '(?i)ctest\s+--test-dir\s+build/ci-release\s+-C\s+Release' 'the Linux CTest invocation'
Require-LinuxWorkflowPattern '(?i)ubuntu:22\.04' 'the Ubuntu 22.04 tarball container'
Require-LinuxWorkflowPattern '(?i)tools/build/package_release\.ps1' 'the shared packaging script'
Require-LinuxWorkflowPattern '(?i)tests/integration/packaging/package_release_test\.ps1' 'the packaging manifest and archive smoke test'
Require-LinuxWorkflowPattern '(?i)koi-v2\.0\.0-linux-x86_64\.package\.json' 'the external Linux package manifest'
Require-LinuxWorkflowPattern '(?i)nm\s+-u' 'the Linux variant process-import audit'
Require-LinuxWorkflowPattern '(?i)koi-v2\.0\.0-linux-x86_64\.tar\.gz' 'the Linux tarball name'
Require-LinuxWorkflowPattern '(?i)sha256sum\s+-c' 'archive checksum verification'
Require-LinuxWorkflowPattern '(?i)tar\s+-xzf\s+"\$archive"' 'extraction of the release archive'
Require-LinuxWorkflowPattern '(?i)test\s+-x\s+"\$extracted/\$executable"' 'preservation of executable permissions in the archive'
Require-LinuxWorkflowPattern '(?i)timeout\s+15' 'bounded extracted-engine smoke runs'
Require-LinuxWorkflowPattern '(?i)bestmove\s+\[a-h\]\[1-8\]\[a-h\]\[1-8\]' 'legal bestmove validation for extracted engines'
Require-LinuxWorkflowPattern '(?i)grep\s+-Ec\s+"\^bestmove\s+"' 'exactly one bestmove in each extracted-engine smoke'
Require-LinuxWorkflowPattern '(?i)"\$replay"\s+startpos\s+moves\s+"\$bestmove"' 'legality validation through the build-tree replay executable'
Require-LinuxWorkflowPattern '(?i)for executable in koi koi-avx2 koi-avx512; do' 'release archive ships engine binaries without developer tools'
Require-LinuxWorkflowPattern '(?i)grep\s+-q\s+"legal\s+1"' 'acceptance of legal extracted-engine moves'
Require-LinuxWorkflowPattern '(?i)KOI_CPU_VARIANT=generic' 'the forced generic UCI smoke'
Require-LinuxWorkflowPattern '(?i)-o\s+Acquire::Retries=5' 'apt retry resilience on Ubuntu'
Require-LinuxWorkflowPattern '(?i)koi_architecture_boundaries' 'the architecture boundary gate on Linux'
Require-LinuxWorkflowPattern '(?i)koi_nnue_fixture_tests' 'the NNUE fixture binary integration test on Linux'
foreach ($linuxJobName in @('linux-gcc', 'linux-clang')) {
    $linuxJobMatch = [regex]::Match($linuxContent, "(?ms)^  $([regex]::Escape($linuxJobName)):\s*.*?(?=^  [a-z0-9_-]+:\s*$|\z)")
    if (-not $linuxJobMatch.Success) {
        throw "Linux CI workflow must define the '$linuxJobName' job."
    }
    foreach ($requiredStep in @('-DKOI_WARNINGS_AS_ERRORS=ON', '-L\s+reliability\s+-LE\s+heavy', 'koi_protocol_soak_process', 'run_tests_artifact_path', 'koi_architecture_boundaries', 'koi_nnue_fixture_tests')) {
        if ($linuxJobMatch.Value -notmatch $requiredStep) {
            throw "Linux CI job '$linuxJobName' must run '$requiredStep'."
        }
    }
}
$linuxAsanMatch = [regex]::Match($linuxContent, '(?ms)^  linux-asan-ubsan:\s*.*?(?=^  [a-z0-9_-]+:\s*$|\z)')
foreach ($requiredAsan in @('-DKOI_WARNINGS_AS_ERRORS=ON', '-DKOI_SANITIZE=ON', 'ASAN_OPTIONS:', 'UBSAN_OPTIONS:', '-R "\^koi_replay_tests\$"', '-E "\^koi_protocol_memory_limit_process\$"')) {
    if ($linuxAsanMatch.Value -notmatch $requiredAsan) {
        throw "Linux CI job 'linux-asan-ubsan' must define '$requiredAsan'."
    }
}
$linuxTsanMatch = [regex]::Match($linuxContent, '(?ms)^  linux-tsan:\s*.*?(?=^  [a-z0-9_-]+:\s*$|\z)')
if ($linuxTsanMatch.Value -notmatch '-E "\^\(transposition_table_tests\|search_service_tests\|uci_controller_tests\|time_manager_tests\)\$"') {
    throw 'Linux CI job linux-tsan must exclude already-run concurrency unit suites from the remaining unit sweep.'
}
$linuxTarballMatch = [regex]::Match($linuxContent, '(?ms)^  linux-tarball:\s*.*?(?=^  [a-z0-9_-]+:\s*$|\z)')
if ($linuxTarballMatch.Value -notmatch '--target\s+koi\s+koi_avx2\s+koi_avx512\s+koi_replay\s+koi_test_nnue_fixture') {
    throw 'Linux CI job linux-tarball must build koi_replay for packaging move-legality validation.'
}
Require-LinuxWorkflowPattern '(?i)actions/upload-artifact@v7' 'test diagnostic artifact upload'

# The macOS arm64 leg: Homebrew LLVM, the modules-off/CPU-only fallback build,
# the Linux label groups minus the x86-only AVX variant checks, and diagnostics.
Write-Output '[4/7] verify macOS arm64 and packaging CI workflow configuration'
Require-MacOSWorkflowPattern '(?m)^\s*runs-on:\s*macos-15\s*$' 'an Apple Silicon runner'
Require-MacOSWorkflowPattern '(?m)^\s{2}macos-arm64:\s*$' 'the macOS arm64 job'
Require-MacOSWorkflowPattern '(?i)brew\s+install[^\r\n]*\bninja\b' 'the Homebrew Ninja install'
Require-MacOSWorkflowPattern '(?i)brew\s+install[^\r\n]*\bllvm\b' 'the Homebrew LLVM install'
Require-MacOSWorkflowPattern '(?i)LLVM_PREFIX/bin/clang\+\+' 'the Homebrew Clang C++ compiler selection'
Require-MacOSWorkflowPattern '(?i)-DCMAKE_BUILD_TYPE=Release' 'the Release build type'
Require-MacOSWorkflowPattern '(?i)-DKOI_WARNINGS_AS_ERRORS=ON' 'warnings-as-errors enforcement on macOS'
Require-MacOSWorkflowPattern '(?i)-DKOI_BUILD_MODULES=OFF' 'the explicit modules-off configure switch'
Require-MacOSWorkflowPattern '(?i)-DKOI_STATIC_RUNTIME=OFF' 'the system-runtime configure switch'
Require-MacOSWorkflowPattern '(?i)ctest\s+--test-dir\s+build/ci-release\s+-C\s+Release' 'the macOS CTest invocation'
Require-MacOSWorkflowPattern '(?i)-L\s+unit\s+-LE\s+heavy' 'the fast unit label selection'
Require-MacOSWorkflowPattern '(?i)-L\s+heavy\s+-LE\s+process' 'the heavy search label selection'
Require-MacOSWorkflowPattern '(?i)-L\s+reliability\s+-LE\s+heavy' 'the reliability label selection on macOS'
Require-MacOSWorkflowPattern '(?i)koi_protocol_soak_process' 'the reliability resource-churn soak on macOS'
Require-MacOSWorkflowPattern '(?i)koi_architecture_boundaries' 'the architecture boundary gate on macOS'
Require-MacOSWorkflowPattern '(?i)koi_nnue_fixture_tests' 'the NNUE fixture binary integration test on macOS'
Require-MacOSWorkflowPattern '(?i)-L\s+python' 'the Python label selection'
Require-MacOSWorkflowPattern '(?i)--output-on-failure' 'CTest failure output'
Require-MacOSWorkflowPattern '(?i)KOI_TEST_RETRIES:\s*"3"' 'the shared-runner retry setting'
Require-MacOSWorkflowPattern '(?i)actions/upload-artifact@v7' 'test diagnostic artifact upload'
Require-MacOSWorkflowPattern '(?i)LastTest\.log' 'the LastTest.log diagnostic upload'

# The macOS packaging job builds the arm64 tarball with the shared release
# tooling and verifies the manifest, checksums, and extracted-engine smoke.
Require-MacOSWorkflowPattern '(?m)^\s{2}macos-package:\s*$' 'the macOS packaging job'
Require-MacOSWorkflowPattern '(?i)tools/build/package_release\.ps1' 'the shared packaging script'
Require-MacOSWorkflowPattern '(?i)tests/integration/packaging/package_release_test\.ps1' 'the packaging manifest and archive smoke test'
Require-MacOSWorkflowPattern '(?i)koi-v2\.0\.0-macos-arm64\.tar\.gz' 'the macOS tarball name'
Require-MacOSWorkflowPattern '(?i)koi-v2\.0\.0-macos-arm64\.package\.json' 'the external macOS package manifest'
Require-MacOSWorkflowPattern '(?i)shasum\s+-a\s+256\s+-c' 'archive checksum verification'
Require-MacOSWorkflowPattern '(?i)KOI_CPU_VARIANT=generic' 'the forced generic UCI smoke'
Require-MacOSWorkflowPattern '(?i)--target\s+koi\s+koi_replay\s+koi_test_nnue_fixture' 'koi_replay in macOS packaging build targets'
Require-MacOSWorkflowPattern "perl -e 'alarm 15; exec @ARGV'" 'bounded extracted-engine smoke timeouts on macOS'
Deny-MacOSWorkflowPattern '(?i)koi-avx512' 'the x86-only AVX-512 smoke'
Deny-MacOSWorkflowPattern '(?i)koi_engine_variant_process' 'the x86-only three-binary variant process test'
if ($releaseContent -notmatch '(?i)actions/attest-build-provenance@v2') {
    throw 'Release workflow must attest SLSA build provenance.'
}
if ($releaseContent -notmatch '(?i)softprops/action-gh-release@v2') {
    throw 'Release workflow must publish artifacts via softprops/action-gh-release.'
}
if ($releaseContent -notmatch '(?m)^\s*prerelease:\s*\$\{\{\s*contains\(') {
    throw 'Release workflow must mark hyphenated SemVer pre-release tags (e.g. X.Y.Z-rc.N) as GitHub prereleases.'
}
if ($releaseContent -notmatch 'valid \\\(checksum verified\\\)') {
    throw 'Release workflow must verify packaged koi nnue checksum.'
}
if ($candidateContent -notmatch '(?i)-NnuePath\s+artifacts/release-nnue/koi\.nnue') {
    throw 'Release-candidate games workflow must bundle a verified NNUE network into the packaged engine.'
}
foreach ($pinKey in @('DEFAULT_NNUE_URL', 'DEFAULT_NNUE_SHA256')) {
    $relMatch = [regex]::Match($releaseContent, "(?m)^\s*${pinKey}:\s*'([^']+)'\s*$")
    $candMatch = [regex]::Match($candidateContent, "(?m)^\s*${pinKey}:\s*'([^']+)'\s*$")
    if (-not $relMatch.Success -or -not $candMatch.Success) {
        throw "Both release.yml and release-candidate-games.yml must define $pinKey."
    }
    if ($relMatch.Groups[1].Value -cne $candMatch.Groups[1].Value) {
        throw "$pinKey drifted between release.yml and release-candidate-games.yml."
    }
    if ($pinKey -eq 'DEFAULT_NNUE_SHA256' -and -not $nnuePipelineContent.Contains($relMatch.Groups[1].Value)) {
        throw "DEFAULT_NNUE_SHA256 ($($relMatch.Groups[1].Value)) is out of sync with docs/NNUE_PIPELINE.md."
    }
}
if ($candidateContent -notmatch '--target\s+koi\s+koi_avx2\s+koi_avx512\s+koi_replay\s+koi_test_nnue_fixture') {
    throw 'Release-candidate workflow must build koi_replay for packaging move-legality validation.'
}
foreach ($docsCheck in @(
    @{ Pattern = '(?m)^\s{2}pull_request:\s*$'; Desc = 'a pull_request build-only trigger' },
    @{ Pattern = 'mkdocs\s+build\s+--strict'; Desc = 'strict MkDocs build validation' },
    @{ Pattern = '(?m)^\s*timeout-minutes:\s*\d+\s*$'; Desc = 'job timeouts' },
    @{ Pattern = '(?i)actions/checkout@v7'; Desc = 'actions/checkout@v7' },
    @{ Pattern = '(?i)actions/setup-python@v7'; Desc = 'actions/setup-python@v7' }
)) {
    if ($docsContent -notmatch $docsCheck.Pattern) {
        throw "Docs workflow (.github/workflows/docs.yml) must define $($docsCheck.Desc)."
    }
}
foreach ($boundedWorkflow in @(
    @{ Name = 'release.yml'; Content = $releaseContent },
    @{ Name = 'release-candidate-games.yml'; Content = $candidateContent }
)) {
    if ($boundedWorkflow.Content -notmatch '(?m)^concurrency:\s*$') {
        throw "Workflow $($boundedWorkflow.Name) must declare a concurrency group."
    }
    if ($boundedWorkflow.Content -notmatch '(?m)^\s*timeout-minutes:\s*\d+\s*$') {
        throw "Workflow $($boundedWorkflow.Name) must bound jobs with timeout-minutes."
    }
}
foreach ($anyWorkflow in @(
    @{ Name = 'windows.yml'; Content = $content },
    @{ Name = 'linux.yml'; Content = $linuxContent },
    @{ Name = 'macos.yml'; Content = $macosContent },
    @{ Name = 'docs.yml'; Content = $docsContent },
    @{ Name = 'release.yml'; Content = $releaseContent },
    @{ Name = 'release-candidate-games.yml'; Content = $candidateContent }
)) {
    if ($anyWorkflow.Content -match 'codex/') {
        throw "Workflow $($anyWorkflow.Name) must not reference removed codex/ branch triggers."
    }
    if ($anyWorkflow.Content -match 'github\.(com|io)/nhatquang1701/Koi-engine') {
        throw "Workflow $($anyWorkflow.Name) contains a stale Koi-engine URL."
    }
}
foreach ($workflowPair in @(
    @{ Name = 'linux.yml'; Content = $linuxContent },
    @{ Name = 'release.yml'; Content = $releaseContent },
    @{ Name = 'release-candidate-games.yml'; Content = $candidateContent }
)) {
    foreach ($line in ($workflowPair.Content -split "`r?`n")) {
        if ($line -match '(?i)\bapt-get\s+(?:update|install)\b' -and
            $line -notmatch '(?i)-o\s+Acquire::Retries=5') {
            throw "Workflow $($workflowPair.Name) runs apt-get without '-o Acquire::Retries=5': $($line.Trim())"
        }
    }
}
$releaseVerifyScript = Join-Path $repositoryRoot 'tools/build/release_verify.ps1'
if (-not (Test-Path -LiteralPath $releaseVerifyScript -PathType Leaf)) {
    throw "Release verification script is missing: $releaseVerifyScript"
}
$releaseVerifyContent = Get-Content -LiteralPath $releaseVerifyScript -Raw -Encoding UTF8

foreach ($wf in @(
    @{ Name = 'windows.yml'; Content = $content },
    @{ Name = 'linux.yml'; Content = $linuxContent },
    @{ Name = 'macos.yml'; Content = $macosContent }
)) {
    if ($wf.Content -notmatch '(?ms)^permissions:\s*\r?\n\s+contents:\s*read\b') {
        throw "Workflow $($wf.Name) must declare top-level read-only permissions."
    }
    if ($wf.Content -notmatch '(?ms)^concurrency:\s*\r?\n\s+group:\s*\$\{\{\s*github\.workflow\s*\}\}-\$\{\{\s*github\.ref\s*\}\}\s*\r?\n\s+cancel-in-progress:\s*true\b') {
        throw "Workflow $($wf.Name) must configure auto-cancel concurrency per ref."
    }
}
if ($releaseVerifyContent -notmatch '(?s)''--optional'',\s*''--nnue'',\s*\$NnuePath') {
    throw 'tools/build/release_verify.ps1 must pass --nnue $NnuePath to optional koi-bench.'
}
if ($releaseVerifyContent -notmatch '(?s)''go depth 2'',\s*''wait'',\s*''quit''') {
    throw 'tools/build/release_verify.ps1 UCI smoke must wait for go depth 2 completion instead of aborting early.'
}
if ($releaseVerifyContent -notmatch 'ponder \[a-h\]\[1-8\]\[a-h\]\[1-8\]\[nbrq\]\?') {
    throw 'tools/build/release_verify.ps1 UCI smoke must accept optional ponder moves in bestmove output.'
}
$koiBotScript = Join-Path $repositoryRoot 'tools/bot/koi-bot.sh'
if (-not (Test-Path -LiteralPath $koiBotScript -PathType Leaf)) {
    throw "Bot management script is missing: $koiBotScript"
}
$koiDrawPolicyScript = Join-Path $repositoryRoot 'tools/bot/koi_draw_policy.py'
if (-not (Test-Path -LiteralPath $koiDrawPolicyScript -PathType Leaf)) {
    throw "Bot unavoidable-draw policy module is missing: $koiDrawPolicyScript"
}
$koiBotContent = Get-Content -LiteralPath $koiBotScript -Raw -Encoding UTF8
if ($koiBotContent -notmatch 'koi\\\.nnue\$' -or $koiBotContent -notmatch 'nnue/koi\\\.nnue\$') {
    throw 'tools/bot/koi-bot.sh must handle both flat koi.nnue and legacy nnue/koi.nnue tarball entries without overwriting newer flat networks.'
}
if ($koiBotContent -notmatch '(?s)cmd_update\(\).*?SPRT_HOLD_FILE.*?bot_is_playing') {
    throw 'tools/bot/koi-bot.sh cmd_update must defer during SPRT mode and active games unless --force is given.'
}
foreach ($botToken in @('KOI_BOT_CONCURRENCY', 'KOI_BOT_DYNAMIC_RESOURCES', 'KOI_BOT_SOLO_THREADS', 'KOI_BOT_SOLO_HASH', 'KOI_BOT_CONCURRENT_THREADS', 'KOI_BOT_CONCURRENT_HASH', 'KOI_BOT_QUAD_THREADS', 'KOI_BOT_QUAD_HASH', 'KOI_BOT_DURING_GAME_WAIT_S', 'KOI_BOT_RATING_DIFF', 'KOI_BOT_MATCHMAKING_TIMEOUT', 'KOI_BOT_OFFER_DRAW', 'offer_draw_enabled:', 'koi_draw_policy.py', 'max_base: 10800', 'max_increment: 180', 'challenge_filter: "fine"', 'overrides:', 'classical:')) {
    if (-not $koiBotContent.Contains($botToken)) {
        throw "tools/bot/koi-bot.sh must preserve matchmaking/draw/time-control setting '$botToken'."
    }
}
if ($koiBotContent.Contains('- correspondence')) {
    throw 'tools/bot/koi-bot.sh must exclude correspondence games.'
}
$makefilePath = Join-Path $repositoryRoot 'Makefile'
if (-not (Test-Path -LiteralPath $makefilePath -PathType Leaf)) {
    throw "Makefile is missing: $makefilePath"
}
$makefileContent = Get-Content -LiteralPath $makefilePath -Raw -Encoding UTF8
if ($makefileContent -notmatch 'artifacts/networks/koi-v11-\*\.nnue') {
    throw 'Makefile EVALFILE auto-detection must include koi-v11-*.nnue networks.'
}
$tarballBlock = [regex]::Match($linuxContent, "(?s)bash -euxo pipefail -c '\r?\n(.*?)\r?\n\s+'")
if (-not $tarballBlock.Success) {
    throw 'linux.yml must contain the linux-tarball single-quoted docker bash block.'
}
if ($tarballBlock.Groups[1].Value.Contains("'")) {
    throw 'linux.yml linux-tarball bash -c single-quoted block must not contain embedded single quotes.'
}
$hashSoakScript = Join-Path $repositoryRoot 'tools/stability/hash_memory_soak.ps1'
if (-not (Test-Path -LiteralPath $hashSoakScript -PathType Leaf)) {
    throw "Hash memory soak script is missing: $hashSoakScript"
}
$hashSoakContent = Get-Content -LiteralPath $hashSoakScript -Raw -Encoding UTF8
if ($hashSoakContent -notmatch "(?s)'go depth 1'\s*\r?\n\s*'wait'\s*\r?\n\s*'ucinewgame'\s*\r?\n\s*'position startpos'\s*\r?\n\s*'go depth 1'\s*\r?\n\s*'wait'") {
    throw 'tools/stability/hash_memory_soak.ps1 must wait for both depth-1 searches instead of racing with stop.'
}

# The Windows no-retry flake gate must run repeated serial CTest selections
# independently so timing failures remain visible instead of being retried away.
Write-Output '[5/7] verify Windows no-retry flake gate configuration'
Require-WindowsFlakePattern '(?m)^  windows-flake:\s*$' 'the independent job identity'
Require-WindowsFlakePattern '(?m)^    runs-on:\s*windows-latest\s*$' 'a Windows runner'
Require-WindowsFlakePattern '(?m)^\s*call\s+"%VSDEVCMD%"\s+-arch=x64\s+-host_arch=x64\s*$' 'x64 MSVC environment setup'
Require-WindowsFlakePattern '(?m)^\s*cl\s+2>&1\s+\|\s+findstr\s+/C:"x64"\s+>nul\s*$' 'the x64 compiler assertion'
Require-WindowsFlakePattern '(?m)^\s*cmake\s+-S\s+\.\s+-B\s+build/ci-flake\s+-G\s+Ninja\s+-DCMAKE_BUILD_TYPE=Release\s+-DCMAKE_CXX_COMPILER=cl\s+-DKOI_WARNINGS_AS_ERRORS=ON\s*$' 'the Ninja MSVC Release configure command'
Require-WindowsFlakePattern '(?m)^\s*cmake\s+--build\s+build/ci-flake\s+--config\s+Release\s*$' 'the Release build command'
Require-WindowsFlakePattern '(?i)KOI_TEST_RETRIES:\s*"1"' 'the no-retry in-process setting'
Require-WindowsFlakePattern '(?i)for\s+/L\s+%%A\s+in\s+\(1,1,3\)' 'three serial CTest attempts'
Require-WindowsFlakePattern '(?i)ctest\s+--test-dir\s+build/ci-flake\s+-C\s+Release\s+-j\s+1' 'serial CTest execution'
Require-WindowsFlakePattern '(?i)koi_search_tests_\[1-4\]of4' 'the search shards'
Require-WindowsFlakePattern '(?i)koi_soak_tests' 'the soak suite in Windows flake coverage'
Require-WindowsFlakePattern '(?i)koi_engine_time_safety_process|koi_engine_process' 'timing-sensitive process selections'
Require-WindowsFlakePattern '(?i)--timeout\s+900' 'bounded CTest tests'
Require-WindowsFlakePattern '(?i)windows-flake-test-diagnostics' 'a diagnostics artifact upload'
Require-WindowsFlakePattern '(?i)ctest-flake-.*\.log' 'per-attempt log upload'
Require-WindowsFlakePattern '(?i)type\s+"build\\ci-flake\\ctest-flake-%ATTEMPT%\.log"' 'Windows-backslash log display in cmd'
Deny-WindowsFlakePattern '(?i)--repeat' 'CTest retry behavior'

Write-Output '[6/7] verify PowerShell AST syntax and hygiene across tools/ and tests/'
$repoPrefix = $repositoryRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
$pathComparison = if ($env:OS -eq 'Windows_NT') {
    [System.StringComparison]::OrdinalIgnoreCase
} else {
    [System.StringComparison]::Ordinal
}
$psFiles = @(Get-ChildItem -Path (Join-Path $repositoryRoot 'tools'), (Join-Path $repositoryRoot 'tests') `
    -Recurse -File -Include '*.ps1', '*.psm1')
if ($psFiles.Count -eq 0) {
    throw 'Expected PowerShell scripts under tools/ and tests/.'
}
foreach ($psFile in $psFiles) {
    $fullPath = [System.IO.Path]::GetFullPath($psFile.FullName)
    $relPath = if ($fullPath.StartsWith($repoPrefix, $pathComparison)) {
        $fullPath.Substring($repoPrefix.Length).Replace('\', '/')
    } else {
        $fullPath.Replace('\', '/')
    }
    $tokens = $null
    $parseErrors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($psFile.FullName, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors.Count -gt 0) {
        throw "PowerShell syntax error in ${relPath}: $($parseErrors[0].Message)"
    }
    $psText = Get-Content -LiteralPath $psFile.FullName -Raw -Encoding UTF8
    if ($psFile.Extension -eq '.ps1' -and $psText -notmatch 'ErrorActionPreference\s*=\s*[''"]Stop[''"]') {
        throw "PowerShell script $relPath must set `$ErrorActionPreference = 'Stop'."
    }
    if ($psFile.Extension -eq '.ps1' -and $psText -notmatch 'Set-StrictMode\s+-Version\s+Latest') {
        throw "PowerShell script $relPath must enable Set-StrictMode -Version Latest."
    }
    if ($psText -match 'github\.(com|io)/nhatquang1701/Koi-engine') {
        throw "PowerShell file $relPath contains a stale Koi-engine URL."
    }
    $ps7OsVars = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.VariableExpressionAst] -and
            $node.VariablePath.UserPath -in @('IsWindows', 'IsLinux', 'IsMacOS')
    }, $true))
    if ($ps7OsVars.Count -gt 0) {
        throw "PowerShell script $relPath uses PS7-only automatic OS variable (`$$($ps7OsVars[0].VariablePath.UserPath)); use `$env:OS or RuntimeInformation for PS 5.1 compatibility."
    }
    $getRelPathCalls = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -and
            $node.Static -and
            $node.Member -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
            $node.Member.Value -eq 'GetRelativePath'
    }, $true))
    if ($getRelPathCalls.Count -gt 0) {
        throw "PowerShell script $relPath calls .NET Core-only Path::GetRelativePath; compute relative paths with Substring for PS 5.1 compatibility."
    }
    $argumentListAccess = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.MemberExpressionAst] -and
            -not $node.Static -and
            $node.Member -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
            $node.Member.Value -eq 'ArgumentList'
    }, $true))
    if ($argumentListAccess.Count -gt 0 -and
        $relPath -ne 'tests/integration/uci/protocol_memory_limit_test.ps1' -and
        $psText -notmatch "PSObject\.Properties\['ArgumentList'\]") {
        throw "PowerShell script $relPath accesses .NET Core-only ProcessStartInfo.ArgumentList without a PS 5.1 PSObject.Properties['ArgumentList'] fallback."
    }
    $environmentPropAccess = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.MemberExpressionAst] -and
            -not $node.Static -and
            $node.Member -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
            $node.Member.Value -eq 'Environment'
    }, $true))
    if ($environmentPropAccess.Count -gt 0) {
        throw "PowerShell script $relPath accesses .NET Core-only ProcessStartInfo.Environment; use EnvironmentVariables for PS 5.1 compatibility."
    }
    if ($relPath -ne 'tests/integration/packaging/ci_configuration_test.ps1' -and
        $psText -match 'System\.Buffers\.Binary|BinaryPrimitives') {
        throw "PowerShell script $relPath references .NET Core-only System.Buffers.Binary / BinaryPrimitives; use portable byte[] bit shifts for PS 5.1 compatibility."
    }
    $joinPathBackslashes = @($ast.FindAll({
        param($node)
        if (-not ($node -is [System.Management.Automation.Language.CommandAst]) -or
            $node.GetCommandName() -ine 'Join-Path') {
            return $false
        }
        $elements = $node.CommandElements
        for ($i = 1; $i -lt $elements.Count; $i++) {
            $badLiterals = @($elements[$i].FindAll({
                param($inner)
                if (-not ($inner -is [System.Management.Automation.Language.StringConstantExpressionAst]) -or
                    -not $inner.Value.Contains('\')) {
                    return $false
                }
                $ancestor = $inner.Parent
                while ($null -ne $ancestor -and $ancestor -ne $elements[$i]) {
                    if ($ancestor -is [System.Management.Automation.Language.BinaryExpressionAst] -and
                        $ancestor.Operator.ToString() -match '(?i)Replace|Match|Split') {
                        return $false
                    }
                    $ancestor = $ancestor.Parent
                }
                return $true
            }, $true))
            if ($badLiterals.Count -gt 0) {
                return $true
            }
        }
        return $false
    }, $true))
    if ($joinPathBackslashes.Count -gt 0) {
        throw "PowerShell script $relPath passes a Windows-only backslash literal to Join-Path (line $($joinPathBackslashes[0].Extent.StartLineNumber)); use '/' or nested Join-Path for cross-platform compatibility."
    }
    $stderrMerges = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.MergingRedirectionAst] -and
            $node.FromStream -eq [System.Management.Automation.Language.RedirectionStream]::Error
    }, $true))
    if ($stderrMerges.Count -gt 0 -and
        $psText -match 'ErrorActionPreference\s*=\s*[''"]Stop[''"]' -and
        $psText -notmatch 'ErrorActionPreference\s*=\s*[''"]Continue[''"]') {
        throw "PowerShell script $relPath uses 2>&1 under `$ErrorActionPreference = 'Stop' (line $($stderrMerges[0].Extent.StartLineNumber)) without a temporary 'Continue' guard; Windows PowerShell 5.1 treats native stderr lines as terminating errors."
    }
    if ($null -ne $ast.ParamBlock) {
        $paramScriptRoot = @($ast.ParamBlock.FindAll({
            param($node)
            $node -is [System.Management.Automation.Language.VariableExpressionAst] -and
                $node.VariablePath.UserPath -eq 'PSScriptRoot'
        }, $true))
        if ($paramScriptRoot.Count -gt 0) {
            throw "PowerShell script $relPath references `$PSScriptRoot inside its top-level param() block (empty in Windows PowerShell 5.1 -File); assign the default in the script body instead."
        }
    }
    $ps7EncodingCommands = @($ast.FindAll({
        param($node)
        if (-not ($node -is [System.Management.Automation.Language.CommandAst])) {
            return $false
        }
        $elements = $node.CommandElements
        for ($i = 0; $i + 1 -lt $elements.Count; $i++) {
            $paramAst = $elements[$i] -as [System.Management.Automation.Language.CommandParameterAst]
            $valAst = $elements[$i + 1] -as [System.Management.Automation.Language.StringConstantExpressionAst]
            if ($null -ne $paramAst -and $paramAst.ParameterName -ieq 'Encoding' -and
                $null -ne $valAst -and $valAst.Value -in @('utf8NoBOM', 'utf8BOM')) {
                return $true
            }
        }
        return $false
    }, $true))
    if ($ps7EncodingCommands.Count -gt 0) {
        throw "PowerShell script $relPath uses PS7-only -Encoding utf8NoBOM/utf8BOM; use [System.IO.File]::WriteAllText with UTF8Encoding(`$false) for PS 5.1 compatibility."
    }
    $bomUtf8Writers = @($ast.FindAll({
        param($node)
        if (-not ($node -is [System.Management.Automation.Language.CommandAst])) {
            return $false
        }
        $cmdName = $node.GetCommandName()
        if ($cmdName -notin @('Set-Content', 'Add-Content', 'Out-File')) {
            return $false
        }
        $elements = $node.CommandElements
        for ($i = 0; $i + 1 -lt $elements.Count; $i++) {
            $paramAst = $elements[$i] -as [System.Management.Automation.Language.CommandParameterAst]
            $valAst = $elements[$i + 1] -as [System.Management.Automation.Language.StringConstantExpressionAst]
            if ($null -ne $paramAst -and $paramAst.ParameterName -ieq 'Encoding' -and
                $null -ne $valAst -and $valAst.Value -ieq 'utf8') {
                return $true
            }
        }
        return $false
    }, $true))
    if ($bomUtf8Writers.Count -gt 0) {
        throw "PowerShell script $relPath uses Set-Content/Add-Content/Out-File -Encoding UTF8 (emits UTF-8 BOM in Windows PowerShell 5.1); use [System.IO.File]::WriteAllText/AppendAllText with UTF8Encoding(`$false)."
    }
    $implicitEncodingReaders = @($ast.FindAll({
        param($node)
        if ($node -isnot [System.Management.Automation.Language.CommandAst]) {
            return $false
        }
        if ($node.GetCommandName() -ine 'Get-Content') {
            return $false
        }
        foreach ($element in $node.CommandElements) {
            $paramAst = $element -as [System.Management.Automation.Language.CommandParameterAst]
            if ($null -ne $paramAst -and $paramAst.ParameterName -ieq 'Encoding') {
                return $false
            }
        }
        return $true
    }, $true))
    if ($implicitEncodingReaders.Count -gt 0) {
        throw "PowerShell script $relPath calls Get-Content without explicit -Encoding (defaults to CP1252 ANSI in Windows PowerShell 5.1); specify -Encoding UTF8."
    }
    $fileRedirections = @($ast.FindAll({
        param($node)
        if ($node -isnot [System.Management.Automation.Language.FileRedirectionAst]) {
            return $false
        }
        return $node.Location.Extent.Text -ne '$null'
    }, $true))
    if ($fileRedirections.Count -gt 0) {
        throw "PowerShell script $relPath redirects output to a file via '>'/'2>' (emits UTF-16 LE BOM in Windows PowerShell 5.1); capture streams via ProcessStartInfo and write UTF-8 without BOM."
    }
    if ($relPath -ne 'tests/integration/packaging/ci_configuration_test.ps1') {
        if ($psText -match '\.RedirectStandardOutput\s*=\s*\$true' -and
            $psText -notmatch '\.StandardOutputEncoding\s*=') {
            throw "PowerShell script $relPath redirects StandardOutput without setting StandardOutputEncoding = UTF8."
        }
        if ($psText -match '\.RedirectStandardError\s*=\s*\$true' -and
            $psText -notmatch '\.StandardErrorEncoding\s*=') {
            throw "PowerShell script $relPath redirects StandardError without setting StandardErrorEncoding = UTF8."
        }
    }
    $progressCalls = @($ast.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and
            $node.GetCommandName() -ieq 'Write-TestProgress'
    }, $true))
    if ($progressCalls.Count -gt 0) {
        $literalProgress = @()
        $hasDynamicProgress = $false
        foreach ($call in $progressCalls) {
            $stepAst = $null
            $totalAst = $null
            $positional = @()
            $elements = $call.CommandElements
            for ($i = 1; $i -lt $elements.Count; $i++) {
                $paramAst = $elements[$i] -as [System.Management.Automation.Language.CommandParameterAst]
                if ($null -ne $paramAst) {
                    if ($null -ne $paramAst.Argument) {
                        $val = $paramAst.Argument
                    } elseif ($i + 1 -lt $elements.Count) {
                        $i++
                        $val = $elements[$i]
                    } else {
                        $val = $null
                    }
                    if ($paramAst.ParameterName -ieq 'Step') {
                        $stepAst = $val
                    } elseif ($paramAst.ParameterName -ieq 'Total') {
                        $totalAst = $val
                    }
                } else {
                    $positional += $elements[$i]
                }
            }
            if ($null -eq $stepAst -and $positional.Count -ge 1) {
                $stepAst = $positional[0]
            }
            if ($null -eq $totalAst -and $positional.Count -ge 2) {
                $totalAst = $positional[1]
            }
            $stepConst = $stepAst -as [System.Management.Automation.Language.ConstantExpressionAst]
            $totalConst = $totalAst -as [System.Management.Automation.Language.ConstantExpressionAst]
            if ($null -ne $stepConst -and $null -ne $totalConst -and
                $stepConst.Value -is [int] -and $totalConst.Value -is [int]) {
                $literalProgress += [pscustomobject]@{
                    Step = [int]$stepConst.Value
                    Total = [int]$totalConst.Value
                    Line = $call.Extent.StartLineNumber
                }
            } else {
                $hasDynamicProgress = $true
            }
        }
        if ($literalProgress.Count -gt 0) {
            $expectedTotal = $literalProgress[0].Total
            if ($expectedTotal -lt 1) {
                throw "PowerShell script $relPath line $($literalProgress[0].Line) has invalid Write-TestProgress total $expectedTotal."
            }
            foreach ($entry in $literalProgress) {
                if ($entry.Total -ne $expectedTotal) {
                    throw "PowerShell script $relPath line $($entry.Line) has mismatched Write-TestProgress total $($entry.Total) (expected $expectedTotal)."
                }
                if ($entry.Step -lt 1 -or $entry.Step -gt $expectedTotal) {
                    throw "PowerShell script $relPath line $($entry.Line) has out-of-range Write-TestProgress step $($entry.Step)/$($entry.Total)."
                }
            }
            if (-not $hasDynamicProgress) {
                if ($literalProgress.Count -ne $expectedTotal) {
                    throw "PowerShell script $relPath has $($literalProgress.Count) Write-TestProgress calls but declares total $expectedTotal."
                }
                for ($idx = 0; $idx -lt $literalProgress.Count; $idx++) {
                    if ($literalProgress[$idx].Step -ne ($idx + 1)) {
                        throw "PowerShell script $relPath line $($literalProgress[$idx].Line) has out-of-order Write-TestProgress step $($literalProgress[$idx].Step) (expected $($idx + 1))."
                    }
                }
            }
        }
    }
}

Write-Output '[7/7] verify shared EtaSupport.psm1 duration and ETA helpers'
Import-Module (Join-Path $repositoryRoot 'tools/stability/EtaSupport.psm1') -Force
$durationCases = @(
    @{ Input = -1.0; Expected = 'n/a' },
    @{ Input = [double]::NaN; Expected = 'n/a' },
    @{ Input = [double]::PositiveInfinity; Expected = 'n/a' },
    @{ Input = 0.0; Expected = '0.0s' },
    @{ Input = 9.4; Expected = '9.4s' },
    @{ Input = 45.0; Expected = '45s' },
    @{ Input = 125.0; Expected = '2m05s' },
    @{ Input = 3720.0; Expected = '1h02m' },
    @{ Input = 90060.0; Expected = '1d01h01m' }
)
foreach ($case in $durationCases) {
    $actual = Format-DurationSeconds -Seconds $case.Input
    if ($actual -cne $case.Expected) {
        throw "Format-DurationSeconds($($case.Input)) returned '$actual', expected '$($case.Expected)'."
    }
}
$etaInvalid = Get-LinearEta -Completed 1 -Total 0 -ElapsedSeconds 5.0
if ($etaInvalid.eta_text -cne 'n/a' -or $null -ne $etaInvalid.remaining_seconds) {
    throw "Get-LinearEta with total=0 must return eta_text='n/a'."
}
$etaDone = Get-LinearEta -Completed 10 -Total 10 -ElapsedSeconds 20.0
if ($etaDone.eta_text -cne '0.0s' -or $etaDone.remaining_seconds -ne 0.0) {
    throw "Get-LinearEta when completed>=total must return 0.0s remaining."
}
$etaStart = Get-LinearEta -Completed 0 -Total 10 -ElapsedSeconds 5.0
if ($etaStart.eta_text -cne 'calculating') {
    throw "Get-LinearEta with completed=0 must return 'calculating'."
}
$etaHalf = Get-LinearEta -Completed 50 -Total 100 -ElapsedSeconds 10.0
if ($etaHalf.eta_text -cne '~10s' -or [Math]::Abs($etaHalf.remaining_seconds - 10.0) -gt 1e-6 -or
    [Math]::Abs($etaHalf.rate_per_hour - 18000.0) -gt 1e-6) {
    throw "Get-LinearEta 50/100 in 10s returned unexpected values: $($etaHalf | ConvertTo-Json -Compress)"
}
$sprtDone = Get-SprtEta -Llr 3.0 -Lower -2.94 -Upper 2.94 -Games 40 -MinGames 20 -MaxGames 200 -ElapsedSeconds 40.0 -Decision 'accept'
if ($sprtDone.eta_text -cne '0.0s (done)' -or $sprtDone.expected_games_remaining -ne 0) {
    throw "Get-SprtEta for finished decision must return '0.0s (done)'."
}
$sprtInit = Get-SprtEta -Llr 0.0 -Lower -2.94 -Upper 2.94 -Games 0 -MinGames 10 -MaxGames 200 -ElapsedSeconds 0.0
if ($sprtInit.eta_text -cne 'calculating') {
    throw "Get-SprtEta before first game must return 'calculating'."
}
$sprtDrift = Get-SprtEta -Llr 1.5 -Lower -3.0 -Upper 3.0 -Games 20 -MinGames 10 -MaxGames 200 -ElapsedSeconds 20.0
if ($sprtDrift.expected_games_remaining -ne 20 -or -not $sprtDrift.eta_text.StartsWith('~20s (cap ')) {
    throw "Get-SprtEta positive drift returned unexpected values: $($sprtDrift | ConvertTo-Json -Compress)"
}
$sprtFlat = Get-SprtEta -Llr 0.0 -Lower -3.0 -Upper 3.0 -Games 20 -MinGames 10 -MaxGames 200 -ElapsedSeconds 20.0
if ($null -ne $sprtFlat.expected_eta_seconds -or -not $sprtFlat.eta_text.StartsWith('<=')) {
    throw "Get-SprtEta near-zero LLR must fall back to worst-case cap."
}
$progressLine = Format-StepProgress -Step 2 -Total 5 -Label 'build' -StartedUtc ([DateTime]::UtcNow.AddSeconds(-10)) -StepCompleted
if ($progressLine -notmatch '^\[2/5\] build \| elapsed .+ \| eta ~') {
    throw "Format-StepProgress returned unexpected format: '$progressLine'"
}
