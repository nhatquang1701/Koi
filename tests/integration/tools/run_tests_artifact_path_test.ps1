param(
    [Parameter(Mandatory = $true)]
    [string]$RunTestsPath,
    [Parameter(Mandatory = $true)]
    [string]$CMakePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$temporaryRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine(
    [System.IO.Path]::GetTempPath(), 'koi-run-tests-artifact-' + [guid]::NewGuid().ToString('N')))
$temporaryBuild = Join-Path $temporaryRoot 'build'
$relativeOutput = Join-Path 'build' ('run-tests-artifact-' + [guid]::NewGuid().ToString('N'))
$outputDirectory = [System.IO.Path]::GetFullPath((Join-Path $repositoryRoot $relativeOutput))
$junitPath = Join-Path $outputDirectory 'ctest-junit.xml'
$lastTestPath = Join-Path $outputDirectory 'LastTest.log'
$fakeCTestPath = Join-Path $temporaryRoot 'fake-ctest.ps1'
$capturedArgsPath = Join-Path $temporaryRoot 'captured-args.txt'
$powerShellPath = (Get-Process -Id $PID -ErrorAction Stop).Path

function Assert-ContainedPath([string]$Path, [string]$Parent) {
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $parentPath = [System.IO.Path]::GetFullPath($Parent).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    if (-not $fullPath.StartsWith($parentPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove a path outside '$Parent': $fullPath"
    }
}

New-Item -ItemType Directory -Path $temporaryBuild -Force | Out-Null
$fakeCTest = @'
$arguments = $args
if ($env:KOI_FAKE_CTEST_ARGS_FILE) {
    [System.IO.File]::WriteAllLines(
        $env:KOI_FAKE_CTEST_ARGS_FILE,
        [string[]]@($arguments | ForEach-Object { [string]$_ }),
        [System.Text.UTF8Encoding]::new($false))
}
$testDirIndex = [Array]::IndexOf($arguments, '--test-dir')
$junitIndex = [Array]::IndexOf($arguments, '--output-junit')
if ($testDirIndex -lt 0 -or $junitIndex -lt 0) {
    throw 'The runner did not pass the build and JUnit output paths to CTest.'
}
$testDirectory = [System.IO.Path]::GetFullPath($arguments[$testDirIndex + 1])
$junitArgument = $arguments[$junitIndex + 1]
$junitFile = if ([System.IO.Path]::IsPathRooted($junitArgument)) {
    [System.IO.Path]::GetFullPath($junitArgument)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $testDirectory $junitArgument))
}
$temporaryLog = Join-Path $testDirectory 'Testing/Temporary/LastTest.log'
New-Item -ItemType Directory -Path ([System.IO.Path]::GetDirectoryName($temporaryLog)) -Force | Out-Null
New-Item -ItemType Directory -Path ([System.IO.Path]::GetDirectoryName($junitFile)) -Force | Out-Null
[System.IO.File]::WriteAllText($temporaryLog, 'End testing.')
[System.IO.File]::WriteAllText($junitFile, '<testsuites tests="0" failures="0" />')
$global:LASTEXITCODE = 0
'@
[System.IO.File]::WriteAllText($fakeCTestPath, $fakeCTest, [System.Text.UTF8Encoding]::new($false))

try {
    Write-Output '[1/3] invoke run_tests.ps1 with fake ctest and relative OutputDirectory'
    $env:KOI_FAKE_CTEST_ARGS_FILE = $capturedArgsPath
    Push-Location $repositoryRoot
    try {
        & $powerShellPath -NoProfile -File $RunTestsPath `
            -BuildDirectory $temporaryBuild -Configuration Release -NoBuild `
            -Label 'unit,python' -ExcludeLabel 'heavy,reliability' `
            -Parallel 1 -RepeatUntilPass 1 -CMakePath $CMakePath `
            -CTestPath $fakeCTestPath -OutputDirectory $relativeOutput
        if ($LASTEXITCODE -ne 0) {
            throw "run_tests.ps1 exited with $LASTEXITCODE"
        }
    } finally {
        Pop-Location
        Remove-Item Env:\KOI_FAKE_CTEST_ARGS_FILE -ErrorAction SilentlyContinue
    }

    Write-Output '[2/3] verify multi-label CTest alternation arguments (CLI and array forms)'
    $recordedArgs = [System.IO.File]::ReadAllLines($capturedArgsPath)
    $labelIndices = @(for ($i = 0; $i -lt $recordedArgs.Count; ++$i) { if ($recordedArgs[$i] -eq '-L') { $i } })
    $excludeIndices = @(for ($i = 0; $i -lt $recordedArgs.Count; ++$i) { if ($recordedArgs[$i] -eq '-LE') { $i } })
    if ($labelIndices.Count -ne 1 -or $recordedArgs[$labelIndices[0] + 1] -ne '(unit|python)') {
        throw "Expected a single '-L (unit|python)' alternation; got: $($recordedArgs -join ' ')"
    }
    if ($excludeIndices.Count -ne 1 -or $recordedArgs[$excludeIndices[0] + 1] -ne '(heavy|reliability)') {
        throw "Expected a single '-LE (heavy|reliability)' alternation; got: $($recordedArgs -join ' ')"
    }

    $env:KOI_FAKE_CTEST_ARGS_FILE = $capturedArgsPath
    Push-Location $repositoryRoot
    try {
        & $RunTestsPath `
            -BuildDirectory $temporaryBuild -Configuration Release -NoBuild `
            -Label @('unit', 'python') -ExcludeLabel @('heavy', 'reliability') `
            -Parallel 1 -RepeatUntilPass 1 -CMakePath $CMakePath `
            -CTestPath $fakeCTestPath -OutputDirectory $relativeOutput
    } finally {
        Pop-Location
        Remove-Item Env:\KOI_FAKE_CTEST_ARGS_FILE -ErrorAction SilentlyContinue
    }
    $arrayArgs = [System.IO.File]::ReadAllLines($capturedArgsPath)
    $arrayLabelIndices = @(for ($i = 0; $i -lt $arrayArgs.Count; ++$i) { if ($arrayArgs[$i] -eq '-L') { $i } })
    $arrayExcludeIndices = @(for ($i = 0; $i -lt $arrayArgs.Count; ++$i) { if ($arrayArgs[$i] -eq '-LE') { $i } })
    if ($arrayLabelIndices.Count -ne 1 -or $arrayArgs[$arrayLabelIndices[0] + 1] -ne '(unit|python)') {
        throw "Expected array form '-L (unit|python)'; got: $($arrayArgs -join ' ')"
    }
    if ($arrayExcludeIndices.Count -ne 1 -or $arrayArgs[$arrayExcludeIndices[0] + 1] -ne '(heavy|reliability)') {
        throw "Expected array form '-LE (heavy|reliability)'; got: $($arrayArgs -join ' ')"
    }

    Write-Output '[3/3] verify JUnit XML and LastTest.log artifacts'
    if (-not (Test-Path -LiteralPath $junitPath -PathType Leaf)) {
        throw "CTest did not leave ctest-junit.xml in the selected output directory '$outputDirectory'."
    }
    if (-not (Test-Path -LiteralPath $lastTestPath -PathType Leaf)) {
        throw "The runner did not copy LastTest.log to '$outputDirectory'."
    }
    if ((Get-Content -LiteralPath $junitPath -Raw -Encoding UTF8) -notmatch '<testsuites') {
        throw 'The JUnit output is missing its XML document.'
    }

    # -NoBuild must not require CMake to exist, and file paths must be rejected for BuildDirectory/OutputDirectory.
    $dummyFile = Join-Path $temporaryRoot 'not-a-directory.txt'
    [System.IO.File]::WriteAllText($dummyFile, 'x')
    $noCmakeFailed = $false
    Push-Location $repositoryRoot
    try {
        & $RunTestsPath `
            -BuildDirectory $temporaryBuild -Configuration Release -NoBuild `
            -Parallel 1 -RepeatUntilPass 1 -CMakePath 'nonexistent-cmake-binary-for-nobuild-check' `
            -CTestPath $fakeCTestPath -OutputDirectory $relativeOutput | Out-Null
    } catch {
        $noCmakeFailed = $true
    } finally {
        Pop-Location
    }
    if ($noCmakeFailed) {
        throw 'run_tests.ps1 -NoBuild must not require CMake to be on PATH.'
    }

    $fileBuildFailed = $false
    try {
        & $RunTestsPath -BuildDirectory $dummyFile -NoBuild -CTestPath $fakeCTestPath -OutputDirectory $relativeOutput | Out-Null
    } catch {
        $fileBuildFailed = $true
    }
    if (-not $fileBuildFailed) {
        throw 'run_tests.ps1 must reject a regular file passed as -BuildDirectory.'
    }

    $fileOutFailed = $false
    try {
        & $RunTestsPath -BuildDirectory $temporaryBuild -NoBuild -CTestPath $fakeCTestPath -OutputDirectory $dummyFile | Out-Null
    } catch {
        $fileOutFailed = $true
    }
    if (-not $fileOutFailed) {
        throw 'run_tests.ps1 must reject an existing file passed as -OutputDirectory.'
    }

    # Verify in-process Push-Location resolves relative BuildDirectory and OutputDirectory
    # against PowerShell's current location rather than .NET's stale CurrentDirectory.
    $pushedRelativeOut = 'pushed-out'
    $expectedPushedJunit = Join-Path (Join-Path $temporaryRoot $pushedRelativeOut) 'ctest-junit.xml'
    Push-Location $temporaryRoot
    try {
        & $RunTestsPath `
            -BuildDirectory 'build' -Configuration Release -NoBuild `
            -Parallel 1 -RepeatUntilPass 1 -CMakePath $CMakePath `
            -CTestPath $fakeCTestPath -OutputDirectory $pushedRelativeOut | Out-Null
    } finally {
        Pop-Location
    }
    if (-not (Test-Path -LiteralPath $expectedPushedJunit -PathType Leaf)) {
        throw "run_tests.ps1 failed to resolve relative paths against PowerShell's Push-Location ($expectedPushedJunit missing)."
    }
    Write-Output 'run_tests.ps1 preserves JUnit and LastTest.log in the selected output directory.'
} finally {
    $repositoryBuild = Join-Path $repositoryRoot 'build'
    foreach ($cleanupSpec in @(
        @{ Path = $outputDirectory; Root = $repositoryBuild },
        @{ Path = $temporaryRoot; Root = ([System.IO.Path]::GetTempPath()) }
    )) {
        $cleanupPath = $cleanupSpec.Path
        if (Test-Path -LiteralPath $cleanupPath) {
            Assert-ContainedPath $cleanupPath $cleanupSpec.Root
            for ($cleanupAttempt = 0; $cleanupAttempt -lt 5; ++$cleanupAttempt) {
                try {
                    Remove-Item -LiteralPath $cleanupPath -Recurse -Force -ErrorAction Stop
                    break
                } catch {
                    if ($cleanupAttempt -eq 4) {
                        Remove-Item -LiteralPath $cleanupPath -Recurse -Force -ErrorAction SilentlyContinue
                    } else {
                        Start-Sleep -Milliseconds 200
                    }
                }
            }
        }
    }
}
