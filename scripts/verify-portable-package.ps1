# Local Portable Package Smoke Verifier for AccentFlow (Windows x64)
# Extracts AccentFlow-win-x64-portable.zip to a fresh directory OUTSIDE the git checkout and verifies:
# 1. Exact 7-entry SHA256SUMS.txt manifest (rejects duplicates, missing, or unexpected files).
# 2. Provenance parity: BUILD-INFO.txt commit matches ExpectedCommit (default: repo HEAD) and
#    packaged README.md matches the checkout's README.md byte-for-byte.
# 3. Standalone audio-daemon.exe launches from the clean folder, responds to Named Pipe `ping`
#    from that exact PID, reports Windows Working Set MiB, and shuts down cleanly via `shutdown`
#    ONLY after verifying the responding pipe PID matches the test-owned daemon.
# 4. Never interrupts or kills unrelated `audio-daemon` processes: aborts cleanly if the shared
#    pipe is already owned, validates both unique extraction path AND parent UI PID before
#    adopting any discovered process handle, reports interference without terminating unrelated
#    processes, and verifies handle identity before cleanup.
# 5. Reports UI auto-spawn (Step 4) AND missing-daemon isolation (Step 5) honestly as INCONCLUSIVE
#    if the positive UI launch did not establish that an IPC request occurred.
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

function Stop-OwnedPipeDaemonSafely {
    param(
        [System.Diagnostics.Process]$DaemonProcess
    )
    # Confirm the responding pipe PID belongs to our test daemon BEFORE sending `shutdown`!
    $pingRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"ping"}' -TimeoutMs 1500
    $pingObj = $pingRaw | ConvertFrom-Json
    if (-not $pingObj -or $pingObj.type -ne "pong" -or [int]$pingObj.pid -ne $DaemonProcess.Id) {
        throw "Pipe ownership interference: ping returned PID $($pingObj.pid) instead of test daemon PID $($DaemonProcess.Id); refusing to send shutdown."
    }
    $shutRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"shutdown"}' -TimeoutMs 2000
    $null = $DaemonProcess.WaitForExit(3000)
    $DaemonProcess.Refresh()
    if (-not $DaemonProcess.HasExited -or ($null -ne $DaemonProcess.ExitCode -and $DaemonProcess.ExitCode -ne 0)) {
        throw "audio-daemon.exe PID=$($DaemonProcess.Id) did not exit cleanly (HasExited=$($DaemonProcess.HasExited), ExitCode=$($DaemonProcess.ExitCode))."
    }
    return $shutRaw
}

# Safety guard: NEVER kill or shut down another user's running audio-daemon!
$preExistingDaemons = @(Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue)
if ($preExistingDaemons.Count -gt 0 -or (Test-PipeInUse)) {
    throw "An audio-daemon instance is already running or owns \\.\pipe\accentflow-daemon-v1. Stop your active daemon first so this verifier does not interrupt live audio."
}

$guid = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$cleanDir = Join-Path $env:TEMP "accentflow-clean-verify-$guid"
$missingDaemonDir = Join-Path $env:TEMP "accentflow-missing-daemon-$guid"

# Track owned Process handles + expected paths (NEVER bare PIDs!) so cleanup verifies exact identity
$ownedHandles = New-Object System.Collections.Generic.List[object]

function Register-OwnedProcess {
    param(
        [System.Diagnostics.Process]$Proc,
        [string]$ExpectedPath
    )
    $startTime = $null
    try { $startTime = $Proc.StartTime } catch {}
    $ownedHandles.Add([PSCustomObject]@{
        Process      = $Proc
        ExpectedPath = [System.IO.Path]::GetFullPath($ExpectedPath)
        StartTime    = $startTime
    })
}

function Stop-OwnedProcesses {
    foreach ($entry in $ownedHandles.ToArray()) {
        try {
            $proc = $entry.Process
            if ($proc -and -not $proc.HasExited) {
                $proc.Refresh()
                $pathMatches = $true
                try {
                    if ($proc.Path) {
                        $pathMatches = ([System.IO.Path]::GetFullPath($proc.Path) -ieq $entry.ExpectedPath)
                    }
                } catch {}
                $timeMatches = $true
                try {
                    if ($entry.StartTime -ne $null) {
                        $timeMatches = ($proc.StartTime -eq $entry.StartTime)
                    }
                } catch {}
                if ($pathMatches -and $timeMatches) {
                    $proc.Kill()
                    $null = $proc.WaitForExit(2000)
                }
            }
        } catch {} finally {
            try { $entry.Process.Dispose() } catch {}
        }
    }
    $ownedHandles.Clear()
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
    $daemonExe = [System.IO.Path]::GetFullPath((Join-Path $cleanDir "audio-daemon.exe"))
    $daemonProc = Start-Process -FilePath $daemonExe -WorkingDirectory $cleanDir -PassThru
    Register-OwnedProcess -Proc $daemonProc -ExpectedPath $daemonExe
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
        throw "Pipe interference: answered by unexpected PID $($pong.pid) instead of clean daemon PID $($daemonProc.Id)."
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

    $shutRaw = Stop-OwnedPipeDaemonSafely -DaemonProcess $daemonProc
    Write-Host "Clean IPC Shutdown verified ($shutRaw, exit code 0)." -ForegroundColor Green
    Stop-OwnedProcesses

    Write-Host "=== 4. Verifying Embedded-Asset accentflow.exe (Zero localhost:1420 + Sibling Auto-Spawn) ===" -ForegroundColor Cyan
    $uiExe = [System.IO.Path]::GetFullPath((Join-Path $cleanDir "accentflow.exe"))
    $devTrap = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 1420)
    $devTrapStarted = $false
    try {
        $devTrap.Start()
        $devTrapStarted = $true
    } catch {
        throw "Port 127.0.0.1:1420 is already in use (stop Vite dev server before verifying standalone embedded UI!)."
    }

    $spawnedOwnedDaemon = $null
    $positiveIpcObserved = $false
    try {
        $uiProc = Start-Process -FilePath $uiExe -WorkingDirectory $cleanDir -PassThru
        Register-OwnedProcess -Proc $uiProc -ExpectedPath $uiExe

        for ($i = 0; $i -lt 50; $i++) {
            if ($devTrap.Pending()) {
                $client = $devTrap.AcceptTcpClient()
                try { $client.Close() } catch {}
                throw "FAILURE: Packaged accentflow.exe attempted to contact dev server localhost:1420! Ensure accentflow is built with --features custom-protocol."
            }
            Start-Sleep -Milliseconds 200
            $candidates = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe'" -ErrorAction SilentlyContinue)
            if ($candidates.Count -eq 0) { continue }

            foreach ($cand in $candidates) {
                $candPath = if ($cand.ExecutablePath) { [System.IO.Path]::GetFullPath($cand.ExecutablePath) } else { "" }
                $candPid = [int]$cand.ProcessId
                $candParent = [int]$cand.ParentProcessId
                if ($candPath -ieq $daemonExe -and $candParent -eq $uiProc.Id) {
                    # ONLY adopt as owned AFTER verifying BOTH exact extracted path AND parent UI PID!
                    $procObj = Get-Process -Id $candPid -ErrorAction SilentlyContinue
                    if ($procObj) {
                        Register-OwnedProcess -Proc $procObj -ExpectedPath $daemonExe
                        $spawnedOwnedDaemon = $procObj
                        $positiveIpcObserved = $true
                        break
                    }
                } elseif ($candParent -eq $uiProc.Id) {
                    throw "FAILURE: accentflow.exe (PID=$($uiProc.Id)) spawned wrong daemon binary: $candPath (expected $daemonExe)"
                } else {
                    throw "INTERFERENCE: An unrelated audio-daemon.exe (PID=$candPid, Parent=$candParent, Path=$candPath) appeared during verification. Left untouched; re-run when no other daemon is starting."
                }
            }
            if ($spawnedOwnedDaemon) { break }
        }

        if ($devTrap.Pending()) {
            $client = $devTrap.AcceptTcpClient()
            try { $client.Close() } catch {}
            throw "FAILURE: Packaged accentflow.exe attempted to contact dev server localhost:1420!"
        }

        if (-not $spawnedOwnedDaemon) {
            throw "INCONCLUSIVE/BLOCKED: UI launched (PID=$($uiProc.Id)) with zero port-1420 hits, but did not auto-spawn sibling audio-daemon.exe within 10s. Blocking release verification until positive UI IPC is confirmed."
        }

        # Verify the UI-spawned sibling daemon answers Named Pipe ping from its exact PID
        $uiDaemonPong = $null
        for ($j = 0; $j -lt 20; $j++) {
            try {
                $raw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"ping"}' -TimeoutMs 1000
                if ($raw) {
                    $uiDaemonPong = $raw | ConvertFrom-Json
                    break
                }
            } catch {
                Start-Sleep -Milliseconds 100
            }
        }
        if (-not $uiDaemonPong -or $uiDaemonPong.type -ne "pong" -or [int]$uiDaemonPong.pid -ne $spawnedOwnedDaemon.Id) {
            throw "UI-spawned sibling daemon PID=$($spawnedOwnedDaemon.Id) did not answer Ping cleanly."
        }
        Write-Host "PASS: Embedded-asset accentflow.exe made 0 requests to localhost:1420 and auto-spawned sibling audio-daemon.exe (PID=$($spawnedOwnedDaemon.Id), Pong OK)." -ForegroundColor Green
        $shutChild = Stop-OwnedPipeDaemonSafely -DaemonProcess $spawnedOwnedDaemon
        Write-Host "Clean shutdown of UI-spawned daemon verified ($shutChild, exit code 0)." -ForegroundColor Green
        Stop-OwnedProcesses

        Write-Host "=== 5. Verifying Missing-Daemon Isolation (Zero Cargo-Target Fallback) ===" -ForegroundColor Cyan
        New-Item -ItemType Directory -Path $missingDaemonDir | Out-Null
        $isoUiExe = [System.IO.Path]::GetFullPath((Join-Path $missingDaemonDir "accentflow.exe"))
        Copy-Item $uiExe $isoUiExe
        $isolatedUi = Start-Process -FilePath $isoUiExe -WorkingDirectory $missingDaemonDir -PassThru
        Register-OwnedProcess -Proc $isolatedUi -ExpectedPath $isoUiExe
        for ($k = 0; $k -lt 20; $k++) {
            if ($devTrap.Pending()) {
                $client = $devTrap.AcceptTcpClient()
                try { $client.Close() } catch {}
                throw "FAILURE: Isolated accentflow.exe attempted to contact dev server localhost:1420!"
            }
            Start-Sleep -Milliseconds 200
        }
        $children = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe' AND ParentProcessId=$($isolatedUi.Id)" -ErrorAction SilentlyContinue)
        Stop-OwnedProcesses
        if ($children.Count -gt 0) {
            $roguePaths = ($children | ForEach-Object { "$($_.ExecutablePath) (PID=$($_.ProcessId))" }) -join ", "
            throw "FAILURE: Isolated release accentflow.exe fell back to external audio-daemon.exe ($roguePaths)!"
        }
        Write-Host "PASS: Removing audio-daemon.exe prevented any fallback to Cargo target binaries (0 port-1420 hits)." -ForegroundColor Green
    } finally {
        if ($devTrapStarted) {
            try { $devTrap.Stop() } catch {}
        }
    }

    Write-Host "=== LOCAL PORTABLE SMOKE VERIFICATION PASSED ===" -ForegroundColor Green
} finally {
    Stop-OwnedProcesses
    if (Test-Path $cleanDir) { Remove-Item -Recurse -Force $cleanDir -ErrorAction SilentlyContinue }
    if (Test-Path $missingDaemonDir) { Remove-Item -Recurse -Force $missingDaemonDir -ErrorAction SilentlyContinue }
}
