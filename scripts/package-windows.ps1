# Reproducible Windows x64 Portable Release Packager for AccentFlow
# Builds locked release binaries for BOTH processes (`accentflow.exe` + `audio-daemon.exe`),
# bundles license/attribution files, generates SHA-256 checksums, and stages a standalone ZIP.
param(
    [string]$OutDir = "dist-release",
    [switch]$AllowDirty
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    $dirty = git status --porcelain
    if (-not $AllowDirty -and $dirty) {
        throw "Working tree has uncommitted changes. Commit first so BUILD-INFO.txt and packaged README.md match a clean HEAD (or pass -AllowDirty for local testing)."
    }

    Write-Host "=== 1. Frontend Build (npm run build) ===" -ForegroundColor Cyan
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }

    Write-Host "=== 2. Locked Rust Release Build (audio-daemon + embedded-asset accentflow) ===" -ForegroundColor Cyan
    cargo build --release --locked -p audio-daemon --bin audio-daemon
    if ($LASTEXITCODE -ne 0) { throw "audio-daemon release build failed" }
    cargo build --release --locked -p accentflow --bin accentflow --features custom-protocol
    if ($LASTEXITCODE -ne 0) { throw "accentflow release build failed" }

    $stageDir = Join-Path $repoRoot "$OutDir\AccentFlow-win-x64-portable"
    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    New-Item -ItemType Directory -Path $stageDir | Out-Null

    $targetRelease = Join-Path $repoRoot "target\release"
    foreach ($bin in @("accentflow.exe", "audio-daemon.exe")) {
        $src = Join-Path $targetRelease $bin
        if (-not (Test-Path $src)) { throw "Missing release binary: $src" }
        Copy-Item $src (Join-Path $stageDir $bin)
    }
    foreach ($doc in @("README.md", "NOTICE", "LICENSE-MIT", "LICENSE-APACHE")) {
        $src = Join-Path $repoRoot $doc
        if (-not (Test-Path $src)) { throw "Missing required release document: $src" }
        Copy-Item $src (Join-Path $stageDir $doc)
    }

    # Record build provenance (toolchain versions + commit SHA + clean-tree status)
    $rustcVer = (rustc --version)
    $cargoVer = (cargo --version)
    $gitRev = (git rev-parse HEAD)
    $treeState = if ($dirty) { "dirty" } else { "clean" }
    @(
        "AccentFlow Windows x64 Portable Build"
        "Commit: $gitRev"
        "Tree:   $treeState"
        "Rustc:  $rustcVer"
        "Cargo:  $cargoVer"
        "Command: cargo build --release --locked -p audio-daemon --bin audio-daemon && cargo build --release --locked -p accentflow --bin accentflow --features custom-protocol"
        "Note: External FFmpeg (optional for MP3/MP4) and local ONNX packs are downloaded/provided separately."
    ) | Set-Content (Join-Path $stageDir "BUILD-INFO.txt")

    # Compute SHA-256 checksums for the exact 7 payload files
    $sums = Get-ChildItem $stageDir -File | Sort-Object Name | ForEach-Object {
        $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $($_.Name)"
    }
    $sums | Set-Content (Join-Path $stageDir "SHA256SUMS.txt")

    $zipPath = Join-Path $repoRoot "$OutDir\AccentFlow-win-x64-portable.zip"
    if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
    Compress-Archive -Path "$stageDir\*" -DestinationPath $zipPath

    $zipHash = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "Staged portable release: $zipPath" -ForegroundColor Green
    Write-Host "Commit: $gitRev ($treeState)" -ForegroundColor Green
    Write-Host "ZIP SHA-256: $zipHash" -ForegroundColor Green
} finally {
    Pop-Location
}
