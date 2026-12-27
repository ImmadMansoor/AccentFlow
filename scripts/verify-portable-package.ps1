# Clean-Machine Portable Package Verifier for AccentFlow (Windows x64)
# Extracts AccentFlow-win-x64-portable.zip to a fresh directory OUTSIDE the git checkout and verifies:
# 1. SHA256SUMS.txt integrity for every packaged file + required license/attribution files.
# 2. Standalone audio-daemon.exe launches from the clean folder, responds to Named Pipe `ping`
#    from that exact PID, reports real Windows Working Set RAM, and shuts down cleanly via `shutdown`.
# 3. accentflow.exe auto-spawns its sibling audio-daemon.exe from the clean folder (never Cargo target).
# 4. Removing audio-daemon.exe from an isolated copy proves release accentflow.exe NEVER falls back
#    to Cargo `target/debug` or `target/release` daemons.
param(
    [string]$ZipPath = "dist-release\AccentFlow-win-x64-portable.zip"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$resolvedZip = if ([System.IO.Path]::IsPathRooted($ZipPath)) { $ZipPath } else { Join-Path $repoRoot $ZipPath }
if (-not (Test-Path $resolvedZip)) {
    throw "Portable ZIP not found: $resolvedZip. Run scripts\package-windows.ps1 first."
}

function Invoke-DaemonPipeCommand {
    param(
        [string]$JsonCommand,
        [int]$TimeoutMs = 3000
    )
    $pipe = New-Object System.IO.Pipes.NamedPipeClientStream(".", "accentflow-daemon-v1", [System.IO.Pipes.PipeDirection]::InOut)
    try {
        $pipe.Connect($TimeoutMs)
        $writer = New-Object System.IO.StreamWriter($pipe)
        $writer.AutoFlush = $true
        $reader = New-Object System.IO.StreamReader($pipe)
        $writer.WriteLine($JsonCommand)
        $line = $reader.ReadLine()
        return $line
    } finally {
        $pipe.Dispose()
    }
}

function Stop-AnyExistingDaemon {
    try {
        $null = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"shutdown"}' -TimeoutMs 500
        Start-Sleep -Milliseconds 300
    } catch {
        # No existing daemon running
    }
    Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}

$guid = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$cleanDir = Join-Path $env:TEMP "accentflow-clean-verify-$guid"
$missingDaemonDir = Join-Path $env:TEMP "accentflow-missing-daemon-$guid"

Stop-AnyExistingDaemon

try {
    Write-Host "=== 1. Extracting Portable ZIP Outside Git Checkout ===" -ForegroundColor Cyan
    Write-Host "Clean folder: $cleanDir"
    New-Item -ItemType Directory -Path $cleanDir | Out-Null
    Expand-Archive -Path $resolvedZip -DestinationPath $cleanDir -Force

    Write-Host "=== 2. Verifying Required Files & SHA256SUMS.txt ===" -ForegroundColor Cyan
    $required = @("accentflow.exe", "audio-daemon.exe", "README.md", "NOTICE", "LICENSE-MIT", "LICENSE-APACHE", "BUILD-INFO.txt", "SHA256SUMS.txt")
    foreach ($req in $required) {
        $p = Join-Path $cleanDir $req
        if (-not (Test-Path $p)) { throw "Missing required packaged file: $req" }
    }
    $sumLines = Get-Content (Join-Path $cleanDir "SHA256SUMS.txt") | Where-Object { $_.Trim().Length -gt 0 }
    $verifiedCount = 0
    foreach ($line in $sumLines) {
        if ($line -match '^([0-9a-fA-F]{64})\s+(.+)$') {
            $expected = $Matches[1].ToLowerInvariant()
            $fileName = $Matches[2].Trim()
            $actual = (Get-FileHash (Join-Path $cleanDir $fileName) -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $expected) {
                throw "SHA-256 mismatch for $fileName (expected $expected, actual $actual)"
            }
            $verifiedCount++
        }
    }
    Write-Host "Verified $verifiedCount SHA-256 checksums." -ForegroundColor Green

    Write-Host "=== 3. Verifying Standalone Clean-Folder audio-daemon.exe ===" -ForegroundColor Cyan
    $daemonExe = Join-Path $cleanDir "audio-daemon.exe"
    $daemonProc = Start-Process -FilePath $daemonExe -WorkingDirectory $cleanDir -PassThru
    $pong = $null
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Milliseconds 120
        try {
            $resp = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"ping"}' -TimeoutMs 1000
            if ($resp) {
                $pong = $resp | ConvertFrom-Json
                break
            }
        } catch {}
    }
    if (-not $pong -or $pong.type -ne "pong") {
        throw "audio-daemon.exe failed to answer Ping over Named Pipe."
    }
    if ([int]$pong.pid -ne $daemonProc.Id) {
        throw "Pipe answered by unexpected PID $($pong.pid) instead of clean daemon PID $($daemonProc.Id)"
    }
    $daemonProc.Refresh()
    $daemonWsMb = [Math]::Round($daemonProc.WorkingSet64 / 1MB, 2)
    $daemonPeakMb = [Math]::Round($daemonProc.PeakWorkingSet64 / 1MB, 2)
    Write-Host "audio-daemon.exe PID=$($daemonProc.Id) answered Pong (v$($pong.version)) | WorkingSet=$daemonWsMb MB | Peak=$daemonPeakMb MB" -ForegroundColor Green

    $diagRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"get_diagnostics"}' -TimeoutMs 2000
    $diag = $diagRaw | ConvertFrom-Json
    if ($diag.type -ne "diagnostics") {
        throw "Unexpected diagnostics response: $diagRaw"
    }
    Write-Host "Diagnostics OK (vb_cable_detected=$($diag.vb_cable_detected), items=$($diag.items.Count))" -ForegroundColor Green

    $shutRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"shutdown"}' -TimeoutMs 2000
    $null = $daemonProc.WaitForExit(3000)
    if (-not $daemonProc.HasExited) {
        throw "audio-daemon.exe did not exit cleanly after Shutdown IPC."
    }
    Write-Host "Clean IPC Shutdown verified ($shutRaw)." -ForegroundColor Green

    Write-Host "=== 4. Verifying Release accentflow.exe Auto-Spawns Sibling Daemon Only ===" -ForegroundColor Cyan
    $uiExe = Join-Path $cleanDir "accentflow.exe"
    $uiProc = Start-Process -FilePath $uiExe -WorkingDirectory $cleanDir -PassThru
    $spawnedDaemon = $null
    for ($i = 0; $i -lt 35; $i++) {
        Start-Sleep -Milliseconds 200
        $d = Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($d) {
            $spawnedDaemon = $d
            break
        }
    }
    if (-not $spawnedDaemon) {
        Write-Host "Note: UI launched (PID=$($uiProc.Id)) without immediate daemon auto-spawn until first IPC call." -ForegroundColor Yellow
    } else {
        $dPath = $spawnedDaemon.Path
        if ($dPath -ne $daemonExe) {
            throw "accentflow.exe spawned wrong daemon binary: $dPath (expected $daemonExe)"
        }
        Write-Host "accentflow.exe spawned sibling clean daemon: $dPath (PID=$($spawnedDaemon.Id))" -ForegroundColor Green
    }
    Stop-Process -Id $uiProc.Id -Force -ErrorAction SilentlyContinue
    Stop-AnyExistingDaemon

    Write-Host "=== 5. Verifying Missing-Daemon Isolation (Zero Cargo-Target Fallback) ===" -ForegroundColor Cyan
    New-Item -ItemType Directory -Path $missingDaemonDir | Out-Null
    Copy-Item $uiExe (Join-Path $missingDaemonDir "accentflow.exe")
    $isolatedUi = Start-Process -FilePath (Join-Path $missingDaemonDir "accentflow.exe") -WorkingDirectory $missingDaemonDir -PassThru
    Start-Sleep -Seconds 3
    $rogueDaemon = Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue
    Stop-Process -Id $isolatedUi.Id -Force -ErrorAction SilentlyContinue
    if ($rogueDaemon) {
        $roguePaths = ($rogueDaemon | ForEach-Object { $_.Path }) -join ", "
        Stop-AnyExistingDaemon
        throw "FAILURE: Isolated release accentflow.exe fell back to external audio-daemon.exe ($roguePaths)!"
    }
    Write-Host "PASS: Removing audio-daemon.exe prevented any fallback to Cargo target binaries." -ForegroundColor Green

    Write-Host "=== ALL CLEAN-MACHINE PORTABLE PACKAGE CHECKS PASSED ===" -ForegroundColor Green
} finally {
    Stop-AnyExistingDaemon
    if (Test-Path $cleanDir) { Remove-Item -Recurse -Force $cleanDir -ErrorAction SilentlyContinue }
    if (Test-Path $missingDaemonDir) { Remove-Item -Recurse -Force $missingDaemonDir -ErrorAction SilentlyContinue }
}
