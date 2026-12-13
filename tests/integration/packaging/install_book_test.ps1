[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$installerPath = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../tools/build/install_book.ps1'))
$failures = [System.Collections.Generic.List[string]]::new()

function Assert-True {
    param(
        [bool]$Condition,
        [string]$Message
    )

    if (-not $Condition) {
        $failures.Add($Message)
    }
}

function Assert-Contains {
    param(
        [string]$Text,
        [string]$Expected,
        [string]$Message
    )

    Assert-True ($Text.IndexOf($Expected, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) $Message
}

function Get-TestSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)

    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.IO.File]::ReadAllBytes($Path)
        return ([System.BitConverter]::ToString($sha256.ComputeHash($bytes)) -replace '-', '').ToLowerInvariant()
    }
    finally {
        $sha256.Dispose()
    }
}

Write-Output '[1/6] verify install_book.ps1 source contract'
Assert-True (Test-Path -LiteralPath $installerPath -PathType Leaf) 'install_book.ps1 must exist.'

if (Test-Path -LiteralPath $installerPath -PathType Leaf) {
    $source = Get-Content -LiteralPath $installerPath -Raw -Encoding UTF8
    Assert-Contains $source 'Mandatory = $true' 'EnginePath must be mandatory.'
    Assert-Contains $source '[string]$EnginePath' 'Installer must expose EnginePath.'
    Assert-Contains $source '[string]$SourceFile' 'Installer must expose the offline SourceFile seam.'
    Assert-Contains $source '[string]$ExpectedSha256' 'Installer must expose the ExpectedSha256 seam.'
    Assert-Contains $source '[switch]$Force' 'Installer must expose the optional Force switch.'
    Assert-Contains $source 'books-2026-05-v1' 'Installer must pin the approved release.'
    Assert-Contains $source 'releases/tag/$BookReleaseTag' 'Installer must retain the pinned release URL.'
    Assert-Contains $source 'lichess_1900_rapid_2026-05.bin' 'Installer must pin the approved asset.'
    Assert-Contains $source '56abc70e5291b4338356009d380e565fd85eab8067f6bf34927b5807ff231370' 'Installer must pin the approved SHA-256.'
    Assert-Contains $source 'Invoke-WebRequest' 'Installer must download the asset only during installation.'
    Assert-Contains $source 'SHA256' 'Installer must verify the downloaded hash.'
    Assert-Contains $source 'finally' 'Installer must clean up temporary files.'

    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('koi-install-book-test-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tempRoot | Out-Null

    try {
        Write-Output '[2/6] verify missing EnginePath and overwrite refusal'
        $missingEngine = Join-Path $tempRoot 'missing.exe'
        $missingFailed = $false
        $missingOutput = ''
        try {
            & $installerPath -EnginePath $missingEngine | Out-Null
        }
        catch {
            $missingFailed = $true
            $missingOutput = ($_ | Out-String)
        }
        Assert-True $missingFailed 'A missing EnginePath must fail.'
        Assert-Contains $missingOutput 'EnginePath' 'Missing EnginePath errors must identify the input.'

        $enginePath = Join-Path $tempRoot 'koi.exe'
        [System.IO.File]::WriteAllBytes($enginePath, [byte[]](0x4B, 0x4F, 0x49))
        $bookPath = Join-Path $tempRoot 'book.bin'
        $originalBytes = [byte[]](0x01, 0x02, 0x03, 0x04)
        [System.IO.File]::WriteAllBytes($bookPath, $originalBytes)
        $originalHash = Get-TestSha256 -Path $bookPath

        $refusalFailed = $false
        $refusalOutput = ''
        try {
            & $installerPath -EnginePath $enginePath | Out-Null
        }
        catch {
            $refusalFailed = $true
            $refusalOutput = ($_ | Out-String)
        }
        Assert-True $refusalFailed 'A different existing book must fail without Force.'
        Assert-Contains $refusalOutput 'Refusing to overwrite' 'Overwrite refusal must be explicit.'
        $currentHash = Get-TestSha256 -Path $bookPath
        Assert-True ($currentHash -eq $originalHash) 'Overwrite refusal must leave the existing book unchanged.'

        # Successful offline install using the documented test seams.
        Write-Output '[3/6] verify offline verified install and repeat no-op'
        $successRoot = Join-Path $tempRoot 'success'
        New-Item -ItemType Directory -Path $successRoot | Out-Null
        $successEngine = Join-Path $successRoot 'koi.exe'
        [System.IO.File]::WriteAllBytes($successEngine, [byte[]](0x4B, 0x4F, 0x49))
        $fixturePath = Join-Path $tempRoot 'fixture-book.bin'
        [System.IO.File]::WriteAllBytes($fixturePath, [byte[]](0x50, 0x4F, 0x4C, 0x59))
        $fixtureHash = Get-TestSha256 -Path $fixturePath

        $installOutput = & $installerPath -EnginePath $successEngine -SourceFile $fixturePath -ExpectedSha256 $fixtureHash
        $installedPath = Join-Path $successRoot 'book.bin'
        Assert-True (Test-Path -LiteralPath $installedPath -PathType Leaf) 'A verified local install must publish book.bin.'
        if (Test-Path -LiteralPath $installedPath -PathType Leaf) {
            Assert-True ((Get-TestSha256 -Path $installedPath) -eq $fixtureHash) 'The installed book must match the verified source hash.'
        }
        Assert-Contains ($installOutput | Out-String) 'Installed' 'A successful install must report the installed path.'

        # A second run must detect the already-installed verified book.
        $repeatOutput = & $installerPath -EnginePath $successEngine -SourceFile $fixturePath -ExpectedSha256 $fixtureHash
        Assert-Contains ($repeatOutput | Out-String) 'already installed' 'Reinstalling a verified book must be a no-op.'

        # Force must replace a different existing book with the verified asset.
        Write-Output '[4/6] verify -Force overwrite replacement'
        [System.IO.File]::WriteAllBytes($installedPath, [byte[]](0xAA, 0xBB))
        $forceOutput = & $installerPath -EnginePath $successEngine -SourceFile $fixturePath -ExpectedSha256 $fixtureHash -Force
        Assert-True ((Get-TestSha256 -Path $installedPath) -eq $fixtureHash) 'Force must replace a different existing book.'
        Assert-Contains ($forceOutput | Out-String) 'Installed' 'A forced install must report the installed path.'

        # SHA-256 mismatch must fail closed, preserve the existing book, and clean up temp downloads.
        Write-Output '[5/6] verify SHA-256 mismatch rejection and temp cleanup'
        $badShaFailed = $false
        $badShaOutput = ''
        $wrongSha = '0' * 64
        try {
            & $installerPath -EnginePath $successEngine -SourceFile $fixturePath -ExpectedSha256 $wrongSha -Force | Out-Null
        }
        catch {
            $badShaFailed = $true
            $badShaOutput = ($_ | Out-String)
        }
        Assert-True $badShaFailed 'A SHA-256 mismatch must fail.'
        Assert-Contains $badShaOutput 'SHA-256 verification failed' 'SHA-256 mismatch must report a verification failure.'
        Assert-True ((Get-TestSha256 -Path $installedPath) -eq $fixtureHash) 'A failed SHA-256 check must leave the existing book intact.'
        $leftoverTemps = @(Get-ChildItem -LiteralPath $successRoot -Force -Filter '.koi-book-*')
        $leftoverNames = ($leftoverTemps | ForEach-Object { $_.Name }) -join ', '
        Assert-True ($leftoverTemps.Count -eq 0) "Failed install left temporary files behind: $leftoverNames"

        # Empty source files and missing SourceFile paths must both fail closed.
        Write-Output '[6/6] verify empty and missing SourceFile rejection'
        $emptyRoot = Join-Path $tempRoot 'empty-check'
        New-Item -ItemType Directory -Path $emptyRoot | Out-Null
        $emptyEngine = Join-Path $emptyRoot 'koi.exe'
        [System.IO.File]::WriteAllBytes($emptyEngine, [byte[]](0x4B, 0x4F, 0x49))
        $emptySource = Join-Path $tempRoot 'empty-book.bin'
        [System.IO.File]::WriteAllBytes($emptySource, [byte[]]@())
        $emptyHash = Get-TestSha256 -Path $emptySource
        $emptyFailed = $false
        try {
            & $installerPath -EnginePath $emptyEngine -SourceFile $emptySource -ExpectedSha256 $emptyHash | Out-Null
        }
        catch {
            $emptyFailed = $true
        }
        Assert-True $emptyFailed 'An empty 0-byte source book must be rejected.'
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $emptyRoot 'book.bin'))) 'Rejected empty source must not publish book.bin.'

        $missingSourceFailed = $false
        try {
            & $installerPath -EnginePath $emptyEngine -SourceFile (Join-Path $tempRoot 'no-such-book.bin') -ExpectedSha256 $fixtureHash | Out-Null
        }
        catch {
            $missingSourceFailed = $true
        }
        Assert-True $missingSourceFailed 'A missing SourceFile must fail closed.'

        $dirSourceFailed = $false
        $dirSourceOutput = ''
        try {
            & $installerPath -EnginePath $emptyEngine -SourceFile $emptyRoot -ExpectedSha256 $fixtureHash | Out-Null
        }
        catch {
            $dirSourceFailed = $true
            $dirSourceOutput = ($_ | Out-String)
        }
        Assert-True $dirSourceFailed 'A directory SourceFile must fail closed.'
        Assert-Contains $dirSourceOutput 'regular filesystem file' 'Directory SourceFile error must be explicit.'

        $badFormatShaFailed = $false
        $badFormatShaOutput = ''
        try {
            & $installerPath -EnginePath $emptyEngine -SourceFile $fixturePath -ExpectedSha256 'not-a-sha256' | Out-Null
        }
        catch {
            $badFormatShaFailed = $true
            $badFormatShaOutput = ($_ | Out-String)
        }
        Assert-True $badFormatShaFailed 'A malformed ExpectedSha256 must fail closed.'
        Assert-Contains $badFormatShaOutput '64-character hexadecimal' 'Malformed ExpectedSha256 error must identify the format.'
    }
    finally {
        if (Test-Path -LiteralPath $tempRoot) {
            for ($cleanupAttempt = 0; $cleanupAttempt -lt 5; ++$cleanupAttempt) {
                try {
                    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction Stop
                    break
                } catch {
                    if ($cleanupAttempt -eq 4) {
                        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
                    } else {
                        Start-Sleep -Milliseconds 200
                    }
                }
            }
        }
    }
}

if ($failures.Count -gt 0) {
    $failures | ForEach-Object { Write-Error $_ }
    exit 1
}

Write-Output 'install_book tests passed.'
