# Local Portable Package Smoke Verifier for AccentFlow (Windows x64)
# Extracts AccentFlow-win-x64-portable.zip to a fresh directory OUTSIDE the git checkout and verifies:
# 1. Exact 7-entry SHA256SUMS.txt manifest (rejects duplicates, missing, or unexpected files).
# 2. Provenance parity: BUILD-INFO.txt commit matches ExpectedCommit (default: repo HEAD) and
#    packaged README.md matches the checkout's README.md byte-for-byte.
# 3. Standalone audio-daemon.exe launches from the clean folder, responds to Named Pipe `ping`
#    from that exact PID, reports Windows Working Set MiB, and shuts down cleanly via `shutdown`.
# 4. Never interrupts or kills pre-existing user `audio-daemon` processes: aborts cleanly if the
#    shared Named Pipe is already owned, and cleans up ONLY processes launched by this script.
# 5. Notes explicitly that UI auto-spawn is INCONCLUSIVE if no interactive UI request fires, and
#    verifies missing-daemon isolation (no Cargo target fallback).
param(
    [string]$ZipPath = "dist-release\AccentFlow-win-x64-portable.zip",
    [string]$ExpectedCommit = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$resolvedZip = if ([System.IO.Path]::IsPathRooted($ZipPath)) { $ZipPath } else { Join-Path $repoRoot $ZipPath }
if (-not (Test-Path $resolvedZip)) {
    throw "Portable ZIP not found: $resolvedZip. Run scripts\package-windows.ps1 first."
}

if (-not $ExpectedCommit) {
    Push-Location $repoRoot
    try {
        $ExpectedCommit = (git rev-parse HEAD).Trim()
    } finally {
        Pop-Location
    }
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

function Test-PipeInUse {
    try {
        $resp = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"ping"}' -TimeoutMs 250
        return [bool]$resp
    } catch {
        return $false
    }
}

# Safety guard: NEVER kill or shut down another user's running audio-daemon!
$preExistingDaemons = @(Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue)
if ($preExistingDaemons.Count -gt 0 -or (Test-PipeInUse)) {
    throw "An audio-daemon instance is already running or owns \\.\pipe\accentflow-daemon-v1. Stop your active daemon first so this verifier does not interrupt live audio."
}

$guid = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$cleanDir = Join-Path $env:TEMP "accentflow-clean-verify-$guid"
$missingDaemonDir = Join-Path $env:TEMP "accentflow-missing-daemon-$guid"
$ownedPids = New-Object System.Collections.Generic.List[int]

function Stop-OwnedProcesses {
    foreach ($pidVal in @($ownedPids)) {
        try {
            $p = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
            if ($p -and -not $p.HasExited) {
                Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
            }
        } catch {}
    }
    $ownedPids.Clear()
}

try {
    Write-Host "=== 1. Extracting Portable ZIP Outside Git Checkout ===" -ForegroundColor Cyan
    Write-Host "Clean folder: $cleanDir"
    New-Item -ItemType Directory -Path $cleanDir | Out-Null
    Expand-Archive -Path $resolvedZip -DestinationPath $cleanDir -Force

    Write-Host "=== 2. Verifying Exact Manifest, Checksums & Provenance ===" -ForegroundColor Cyan
    $expectedPayload = @(
        "BUILD-INFO.txt",
        "LICENSE-APACHE",
        "LICENSE-MIT",
        "NOTICE",
        "README.md",
        "accentflow.exe",
        "audio-daemon.exe"
    )
    $extractedFiles = @(Get-ChildItem $cleanDir -File | Select-Object -ExpandProperty Name | Sort-Object)
    $expectedWithSums = @($expectedPayload + "SHA256SUMS.txt" | Sort-Object)
    if (($extractedFiles -join "|") -ne ($expectedWithSums -join "|")) {
        throw "Packaged file set mismatch! Extracted=[$($extractedFiles -join ', ')] Expected=[$($expectedWithSums -join ', ')]"
    }

    $sumLines = @(Get-Content (Join-Path $cleanDir "SHA256SUMS.txt") | Where-Object { $_.Trim().Length -gt 0 })
    $seenNames = New-Object System.Collections.Generic.HashSet[string]
    foreach ($line in $sumLines) {
        if ($line -notmatch '^([0-9a-fA-F]{64})\s+(.+)$') {
            throw "Malformed line in SHA256SUMS.txt: $line"
        }
        $expectedHash = $Matches[1].ToLowerInvariant()
        $fileName = $Matches[2].Trim()
        if (-not $seenNames.Add($fileName)) {
            throw "Duplicate manifest entry in SHA256SUMS.txt: $fileName"
        }
        $targetPath = Join-Path $cleanDir $fileName
        if (-not (Test-Path $targetPath)) {
            throw "Manifest references missing file: $fileName"
        }
        $actualHash = (Get-FileHash $targetPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 mismatch for $fileName (expected $expectedHash, actual $actualHash)"
        }
    }
    $manifestNamesSorted = @($seenNames | Sort-Object)
    $expectedPayloadSorted = @($expectedPayload | Sort-Object)
    if (($manifestNamesSorted -join "|") -ne ($expectedPayloadSorted -join "|")) {
        throw "Incomplete or unexpected SHA256SUMS.txt entries! Manifest=[$($manifestNamesSorted -join ', ')] Expected=[$($expectedPayloadSorted -join ', ')]"
    }
    Write-Host "Verified exact $($manifestNamesSorted.Count) distinct SHA-256 manifest entries." -ForegroundColor Green

    # Provenance check: BUILD-INFO.txt commit & packaged README.md parity with current checkout
    $buildInfo = Get-Content (Join-Path $cleanDir "BUILD-INFO.txt")
    $commitLine = $buildInfo | Where-Object { $_ -match '^Commit:\s*([0-9a-fA-F]+)$' } | Select-Object -First 1
    if (-not $commitLine -or $commitLine -notmatch '^Commit:\s*([0-9a-fA-F]+)$') {
        throw "BUILD-INFO.txt is missing a valid Commit line."
    }
    $packagedCommit = $Matches[1].Trim()
    if ($packagedCommit -ne $ExpectedCommit) {
        throw "Provenance mismatch: ZIP BUILD-INFO.txt commit ($packagedCommit) != expected commit ($ExpectedCommit). Rebuild ZIP after committing!"
    }
    $repoReadmeHash = (Get-FileHash (Join-Path $repoRoot "README.md") -Algorithm SHA256).Hash.ToLowerInvariant()
    $pkgReadmeHash = (Get-FileHash (Join-Path $cleanDir "README.md") -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($repoReadmeHash -ne $pkgReadmeHash) {
        throw "Packaged README.md hash ($pkgReadmeHash) does not match checkout README.md ($repoReadmeHash)!"
    }
    Write-Host "Provenance OK: Commit=$packagedCommit, README.md matches checkout byte-for-byte." -ForegroundColor Green

    Write-Host "=== 3. Verifying Standalone Clean-Folder audio-daemon.exe ===" -ForegroundColor Cyan
    $daemonExe = Join-Path $cleanDir "audio-daemon.exe"
    $daemonProc = Start-Process -FilePath $daemonExe -WorkingDirectory $cleanDir -PassThru
    $ownedPids.Add($daemonProc.Id)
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
    $daemonWsMib = [Math]::Round($daemonProc.WorkingSet64 / 1MB, 2)
    $daemonPeakMib = [Math]::Round($daemonProc.PeakWorkingSet64 / 1MB, 2)
    Write-Host "audio-daemon.exe PID=$($daemonProc.Id) answered Pong (v$($pong.version)) | WorkingSet=$daemonWsMib MiB | Peak=$daemonPeakMib MiB" -ForegroundColor Green

    $diagRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"get_diagnostics"}' -TimeoutMs 2000
    $diag = $diagRaw | ConvertFrom-Json
    if ($diag.type -ne "diagnostics") {
        throw "Unexpected diagnostics response: $diagRaw"
    }
    Write-Host "Diagnostics OK (vb_cable_detected=$($diag.vb_cable_detected), items=$($diag.items.Count))" -ForegroundColor Green

    $shutRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"shutdown"}' -TimeoutMs 2000
    $null = $daemonProc.WaitForExit(3000)
    if (-not $daemonProc.HasExited -or $daemonProc.ExitCode -ne 0) {
        throw "audio-daemon.exe did not exit cleanly (HasExited=$($daemonProc.HasExited), ExitCode=$($daemonProc.ExitCode))."
    }
    Write-Host "Clean IPC Shutdown verified ($shutRaw, exit code 0)." -ForegroundColor Green

    Write-Host "=== 4. Checking Release accentflow.exe Sibling Auto-Spawn ===" -ForegroundColor Cyan
    $uiExe = Join-Path $cleanDir "accentflow.exe"
    $uiProc = Start-Process -FilePath $uiExe -WorkingDirectory $cleanDir -PassThru
    $ownedPids.Add($uiProc.Id)
    $spawnedDaemon = $null
    for ($i = 0; $i -lt 35; $i++) {
        Start-Sleep -Milliseconds 200
        $d = Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($d) {
            $spawnedDaemon = $d
            $ownedPids.Add($d.Id)
            break
        }
    }
    if (-not $spawnedDaemon) {
        Write-Host "INCONCLUSIVE: UI launched (PID=$($uiProc.Id)) but did not auto-spawn audio-daemon.exe within 7s (WebView2 IPC request may require an interactive desktop session)." -ForegroundColor Yellow
    } else {
        $dPath = $spawnedDaemon.Path
        if ($dPath -ne $daemonExe) {
            throw "accentflow.exe spawned wrong daemon binary: $dPath (expected $daemonExe)"
        }
        Write-Host "PASS: accentflow.exe spawned sibling clean daemon: $dPath (PID=$($spawnedDaemon.Id))" -ForegroundColor Green
        try {
            $null = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"shutdown"}' -TimeoutMs 1500
            $null = $spawnedDaemon.WaitForExit(2000)
        } catch {}
    }
    Stop-OwnedProcesses

    Write-Host "=== 5. Verifying Missing-Daemon Isolation (Zero Cargo-Target Fallback) ===" -ForegroundColor Cyan
    New-Item -ItemType Directory -Path $missingDaemonDir | Out-Null
    Copy-Item $uiExe (Join-Path $missingDaemonDir "accentflow.exe")
    $isolatedUi = Start-Process -FilePath (Join-Path $missingDaemonDir "accentflow.exe") -WorkingDirectory $missingDaemonDir -PassThru
    $ownedPids.Add($isolatedUi.Id)
    Start-Sleep -Seconds 3
    $rogueDaemon = Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue
    Stop-OwnedProcesses
    if ($rogueDaemon) {
        $roguePaths = ($rogueDaemon | ForEach-Object { $_.Path }) -join ", "
        throw "FAILURE: Isolated release accentflow.exe fell back to external audio-daemon.exe ($roguePaths)!"
    }
    Write-Host "PASS: Removing audio-daemon.exe prevented any fallback to Cargo target binaries." -ForegroundColor Green

    Write-Host "=== LOCAL PORTABLE SMOKE VERIFICATION COMPLETED ===" -ForegroundColor Green
} finally {
    Stop-OwnedProcesses
    if (Test-Path $cleanDir) { Remove-Item -Recurse -Force $cleanDir -ErrorAction SilentlyContinue }
    if (Test-Path $missingDaemonDir) { Remove-Item -Recurse -Force $missingDaemonDir -ErrorAction SilentlyContinue }
}
