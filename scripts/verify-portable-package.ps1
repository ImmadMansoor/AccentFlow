# Local Portable Package Smoke Verifier for AccentFlow (Windows x64)
# Extracts AccentFlow-win-x64-portable.zip to a fresh directory OUTSIDE the git checkout and verifies:
# 1. Exact 7-entry SHA256SUMS.txt manifest (rejects duplicates, missing, or unexpected files).
# 2. Provenance parity: BUILD-INFO.txt commit matches ExpectedCommit (default: repo HEAD) and
#    packaged README.md matches the checkout's README.md byte-for-byte.
# 3. Standalone audio-daemon.exe launches from the clean folder, responds to Named Pipe `ping`
#    from that exact PID, rejects a simultaneous second audio-daemon.exe launch cleanly (12/12
#    pings stay on PID #1), reports Windows Working Set MiB, and shuts down via single-connection
#    atomic `ping + shutdown`.
# 4. Embedded-asset accentflow.exe launches with IPv4 + IPv6 port-1420 traps (zero dev-server
#    requests), spawns EXACTLY ONE sibling audio-daemon.exe (watched through 3.5 s and 12 pings
#    with zero extra owners or PID drift), stops the UI before daemon teardown so no respawn occurs,
#    and leaves zero stray test daemons after cleanup.
# 5. Missing-daemon isolation proves removing audio-daemon.exe spawns zero Cargo-target fallbacks
#    and makes zero port-1420 requests.
param(
    [string]$ZipPath = "dist-release\AccentFlow-win-x64-portable.zip",
    [string]$ExpectedCommit = "",
    [switch]$FilesOnly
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
    # Use ONE single Named Pipe connection to verify `ping` PID AND send `shutdown` atomically
    # so no second process can ever race onto a separate shutdown connection!
    $pipe = New-Object System.IO.Pipes.NamedPipeClientStream(".", "accentflow-daemon-v1", [System.IO.Pipes.PipeDirection]::InOut)
    $shutRaw = $null
    try {
        $pipe.Connect(2000)
        $writer = New-Object System.IO.StreamWriter($pipe)
        $writer.AutoFlush = $true
        $reader = New-Object System.IO.StreamReader($pipe)

        $writer.WriteLine('{"cmd":"ping"}')
        $pingRaw = $reader.ReadLine()
        $pingObj = $pingRaw | ConvertFrom-Json
        if (-not $pingObj -or $pingObj.type -ne "pong" -or [int]$pingObj.pid -ne $DaemonProcess.Id) {
            throw "Pipe ownership interference: ping returned PID $($pingObj.pid) instead of test daemon PID $($DaemonProcess.Id); refusing to send shutdown."
        }

        $writer.WriteLine('{"cmd":"shutdown"}')
        $shutRaw = $reader.ReadLine()
    } finally {
        $pipe.Dispose()
    }

    $null = $DaemonProcess.WaitForExit(3000)
    $DaemonProcess.Refresh()
    if (-not $DaemonProcess.HasExited -or ($null -ne $DaemonProcess.ExitCode -and $DaemonProcess.ExitCode -ne 0)) {
        throw "audio-daemon.exe PID=$($DaemonProcess.Id) did not exit cleanly (HasExited=$($DaemonProcess.HasExited), ExitCode=$($DaemonProcess.ExitCode))."
    }
    return $shutRaw
}

function Assert-StableSingleResponder {
    param(
        [int]$ExpectedPid,
        [int]$PingCount = 12
    )
    $seenPids = New-Object System.Collections.Generic.HashSet[int]
    for ($n = 0; $n -lt $PingCount; $n++) {
        $raw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"ping"}' -TimeoutMs 1500
        $obj = $raw | ConvertFrom-Json
        if (-not $obj -or $obj.type -ne "pong") {
            throw "Unexpected ping response on attempt $($n + 1): $raw"
        }
        $pidVal = [int]$obj.pid
        $null = $seenPids.Add($pidVal)
        if ($pidVal -ne $ExpectedPid) {
            throw "Multiple/changed daemon responders detected across $PingCount pings! Expected PID=$ExpectedPid, saw PID=$pidVal (all seen: $(@($seenPids) -join ', '))."
        }
        Start-Sleep -Milliseconds 30
    }
}

function Assert-NoDevTrapHits {
    param(
        [System.Net.Sockets.TcpListener]$TrapV4,
        [System.Net.Sockets.TcpListener]$TrapV6,
        [string]$ContextLabel
    )
    foreach ($pair in @(@("127.0.0.1:1420", $TrapV4), @("[::1]:1420", $TrapV6))) {
        $label = $pair[0]
        $listener = $pair[1]
        if ($listener -and $listener.Pending()) {
            $client = $listener.AcceptTcpClient()
            try { $client.Close() } catch {}
            throw "FAILURE ($ContextLabel): Packaged accentflow.exe attempted to contact dev server $label! Ensure accentflow is built with --features custom-protocol."
        }
    }
}

# Safety guard: NEVER kill or shut down another user's running audio-daemon!
$preExistingDaemons = @(Get-Process -Name "audio-daemon" -ErrorAction SilentlyContinue)
if (-not $FilesOnly -and ($preExistingDaemons.Count -gt 0 -or (Test-PipeInUse))) {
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

function Stop-OwnedProcessEntry {
    param([object]$Entry)
    try {
        $proc = $Entry.Process
        if ($proc -and -not $proc.HasExited) {
            $proc.Refresh()
            $pathMatches = $true
            try {
                if ($proc.Path) {
                    $pathMatches = ([System.IO.Path]::GetFullPath($proc.Path) -ieq $Entry.ExpectedPath)
                }
            } catch {}
            $timeMatches = $true
            try {
                if ($Entry.StartTime -ne $null) {
                    $timeMatches = ($proc.StartTime -eq $Entry.StartTime)
                }
            } catch {}
            if ($pathMatches -and $timeMatches) {
                $proc.Kill()
                $null = $proc.WaitForExit(3000)
            }
        }
    } catch {} finally {
        try { $Entry.Process.Dispose() } catch {}
    }
}

function Stop-OwnedProcesses {
    foreach ($entry in $ownedHandles.ToArray()) {
        Stop-OwnedProcessEntry -Entry $entry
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
        "LICENSE",
        "SOURCE.zip",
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
    if ($buildInfo -notcontains "Tree:   clean") {
        throw "Only clean builds include matching release source."
    }
    foreach ($doc in @("README.md", "NOTICE", "LICENSE")) {
        $repoHash = (Get-FileHash (Join-Path $repoRoot $doc)).Hash
        if ((Get-FileHash (Join-Path $cleanDir $doc)).Hash -ne $repoHash) {
            throw "Packaged $doc does not match the checkout."
        }
    }
    # Recreate the archive locally to catch stale or incomplete source packages.
    $expectedSource = Join-Path $cleanDir "expected-source.zip"
    git -C $repoRoot archive --format=zip --output="$expectedSource" $packagedCommit
    if ($LASTEXITCODE -ne 0) { throw "Cannot archive commit $packagedCommit" }
    if ((Get-FileHash $expectedSource).Hash -ne (Get-FileHash (Join-Path $cleanDir "SOURCE.zip")).Hash) {
        throw "SOURCE.zip does not match the local git archive of $packagedCommit."
    }
    Write-Host "Verified release documents and source archive for $packagedCommit." -ForegroundColor Green
    if ($FilesOnly) { return }

    Write-Host "=== 3. Verifying Standalone Clean-Folder audio-daemon.exe & Single-Instance Lock ===" -ForegroundColor Cyan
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

    # Step 3b: Simultaneous second launch MUST exit cleanly without joining the existing pipe!
    $secondDaemon = Start-Process -FilePath $daemonExe -WorkingDirectory $cleanDir -PassThru
    Register-OwnedProcess -Proc $secondDaemon -ExpectedPath $daemonExe
    $exitedPromptly = $secondDaemon.WaitForExit(3000)
    $secondDaemon.Refresh()
    if (-not $exitedPromptly -or $secondDaemon.ExitCode -ne 0) {
        throw "FAILURE: Second simultaneous audio-daemon.exe (PID=$($secondDaemon.Id)) did not exit cleanly (exited=$exitedPromptly, code=$($secondDaemon.ExitCode))!"
    }
    Assert-StableSingleResponder -ExpectedPid $daemonProc.Id -PingCount 12
    Write-Host "PASS: Simultaneous second audio-daemon.exe exited cleanly (code 0); 12/12 pings stayed on PID=$($daemonProc.Id)." -ForegroundColor Green

    $diagRaw = Invoke-DaemonPipeCommand -JsonCommand '{"cmd":"get_diagnostics"}' -TimeoutMs 2000
    $diag = $diagRaw | ConvertFrom-Json
    if ($diag.type -ne "diagnostics") {
        throw "Unexpected diagnostics response: $diagRaw"
    }
    Write-Host "Diagnostics OK (vb_cable_detected=$($diag.vb_cable_detected), items=$($diag.items.Count))" -ForegroundColor Green

    $shutRaw = Stop-OwnedPipeDaemonSafely -DaemonProcess $daemonProc
    Write-Host "Clean atomic IPC Shutdown verified ($shutRaw, exit code 0)." -ForegroundColor Green
    Stop-OwnedProcesses

    Write-Host "=== 4. Verifying Embedded-Asset accentflow.exe (Zero IPv4/IPv6 :1420 + Single Sibling Owner) ===" -ForegroundColor Cyan
    $uiExe = [System.IO.Path]::GetFullPath((Join-Path $cleanDir "accentflow.exe"))
    $devTrapV4 = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 1420)
    $devTrapV6 = $null
    $devTrapV4Started = $false
    $devTrapV6Started = $false
    try {
        $devTrapV4.Start()
        $devTrapV4Started = $true
    } catch {
        throw "Port 127.0.0.1:1420 is already in use (stop Vite dev server before verifying standalone embedded UI!)."
    }
    try {
        $devTrapV6 = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::IPv6Loopback, 1420)
        $devTrapV6.Start()
        $devTrapV6Started = $true
    } catch {
        # IPv6 loopback may be disabled on some hosts; keep IPv4 trap active
        $devTrapV6 = $null
    }

    try {
        $uiProc = Start-Process -FilePath $uiExe -WorkingDirectory $cleanDir -PassThru
        Register-OwnedProcess -Proc $uiProc -ExpectedPath $uiExe
        $spawnedOwnedDaemon = $null

        # Phase 4a: Wait for sibling audio-daemon.exe to spawn (up to 10s)
        for ($i = 0; $i -lt 50; $i++) {
            Assert-NoDevTrapHits -TrapV4 $devTrapV4 -TrapV6 $devTrapV6 -ContextLabel "Step 4 startup"
            Start-Sleep -Milliseconds 200
            $candidates = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe'" -ErrorAction SilentlyContinue)
            if ($candidates.Count -eq 0) { continue }

            $matchingChildren = @()
            foreach ($cand in $candidates) {
                $candPath = if ($cand.ExecutablePath) { [System.IO.Path]::GetFullPath($cand.ExecutablePath) } else { "" }
                $candPid = [int]$cand.ProcessId
                $candParent = [int]$cand.ParentProcessId
                if ($candPath -ieq $daemonExe -and $candParent -eq $uiProc.Id) {
                    $matchingChildren += $cand
                } elseif ($candParent -eq $uiProc.Id) {
                    throw "FAILURE: accentflow.exe (PID=$($uiProc.Id)) spawned wrong daemon binary: $candPath (expected $daemonExe)"
                } else {
                    throw "INTERFERENCE: An unrelated audio-daemon.exe (PID=$candPid, Parent=$candParent, Path=$candPath) appeared during verification. Left untouched."
                }
            }
            if ($matchingChildren.Count -gt 1) {
                $pidsStr = ($matchingChildren | ForEach-Object { $_.ProcessId }) -join ", "
                throw "FAILURE: accentflow.exe (PID=$($uiProc.Id)) spawned $($matchingChildren.Count) concurrent daemons ($pidsStr) instead of 1!"
            }
            if ($matchingChildren.Count -eq 1) {
                $pidFound = [int]$matchingChildren[0].ProcessId
                $procObj = Get-Process -Id $pidFound -ErrorAction SilentlyContinue
                if ($procObj) {
                    Register-OwnedProcess -Proc $procObj -ExpectedPath $daemonExe
                    $spawnedOwnedDaemon = $procObj
                    break
                }
            }
        }

        if (-not $spawnedOwnedDaemon) {
            throw "INCONCLUSIVE/BLOCKED: UI launched (PID=$($uiProc.Id)) with zero port-1420 hits, but did not auto-spawn sibling audio-daemon.exe within 10s."
        }

        # Phase 4b: Keep watching for 3.5s while UI polls concurrently; enforce EXACTLY 1 owner & 12/12 stable pings!
        for ($w = 0; $w -lt 18; $w++) {
            Assert-NoDevTrapHits -TrapV4 $devTrapV4 -TrapV6 $devTrapV6 -ContextLabel "Step 4 steady-state"
            Start-Sleep -Milliseconds 200
            $liveChildren = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe' AND ParentProcessId=$($uiProc.Id)" -ErrorAction SilentlyContinue)
            if ($liveChildren.Count -ne 1 -or [int]$liveChildren[0].ProcessId -ne $spawnedOwnedDaemon.Id) {
                $pidsStr = ($liveChildren | ForEach-Object { $_.ProcessId }) -join ", "
                throw "FAILURE: Expected strictly 1 sibling daemon PID=$($spawnedOwnedDaemon.Id) during 3.5s observation, found $($liveChildren.Count) ([$pidsStr])!"
            }
        }
        Assert-StableSingleResponder -ExpectedPid $spawnedOwnedDaemon.Id -PingCount 12
        Write-Host "PASS: Embedded-asset accentflow.exe made 0 IPv4/IPv6 :1420 requests, maintained strictly 1 sibling daemon (PID=$($spawnedOwnedDaemon.Id)), and passed 12/12 stable pings." -ForegroundColor Green

        # Phase 4c: Stop UI FIRST so its 50ms telemetry poll CANNOT respawn a daemon during teardown!
        if (-not $uiProc.HasExited) {
            $uiProc.Kill()
            $null = $uiProc.WaitForExit(3000)
        }
        $shutChild = Stop-OwnedPipeDaemonSafely -DaemonProcess $spawnedOwnedDaemon
        Write-Host "Clean atomic shutdown of UI-spawned daemon verified ($shutChild)." -ForegroundColor Green
        Stop-OwnedProcesses

        # Confirm ZERO stray daemons remain from our extracted clean folder!
        $stray = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe'" -ErrorAction SilentlyContinue | Where-Object {
            $_.ExecutablePath -and ([System.IO.Path]::GetFullPath($_.ExecutablePath) -ieq $daemonExe)
        })
        if ($stray.Count -gt 0) {
            $strayPids = ($stray | ForEach-Object { $_.ProcessId }) -join ", "
            throw "FAILURE: Stray test daemon(s) remained after cleanup from ${daemonExe}: [$strayPids]"
        }

        Write-Host "=== 5. Verifying Missing-Daemon Isolation (Zero Cargo-Target Fallback) ===" -ForegroundColor Cyan
        New-Item -ItemType Directory -Path $missingDaemonDir | Out-Null
        $isoUiExe = [System.IO.Path]::GetFullPath((Join-Path $missingDaemonDir "accentflow.exe"))
        Copy-Item $uiExe $isoUiExe
        $isolatedUi = Start-Process -FilePath $isoUiExe -WorkingDirectory $missingDaemonDir -PassThru
        Register-OwnedProcess -Proc $isolatedUi -ExpectedPath $isoUiExe
        for ($k = 0; $k -lt 20; $k++) {
            Assert-NoDevTrapHits -TrapV4 $devTrapV4 -TrapV6 $devTrapV6 -ContextLabel "Step 5 missing-daemon"
            Start-Sleep -Milliseconds 200
        }
        $children = @(Get-CimInstance Win32_Process -Filter "Name='audio-daemon.exe' AND ParentProcessId=$($isolatedUi.Id)" -ErrorAction SilentlyContinue)
        Stop-OwnedProcesses
        if ($children.Count -gt 0) {
            $roguePaths = ($children | ForEach-Object { "$($_.ExecutablePath) (PID=$($_.ProcessId))" }) -join ", "
            throw "FAILURE: Isolated release accentflow.exe fell back to external audio-daemon.exe ($roguePaths)!"
        }
        Write-Host "PASS: Removing audio-daemon.exe prevented any fallback to Cargo target binaries (0 IPv4/IPv6 :1420 hits)." -ForegroundColor Green
    } finally {
        if ($devTrapV4Started) { try { $devTrapV4.Stop() } catch {} }
        if ($devTrapV6Started -and $devTrapV6) { try { $devTrapV6.Stop() } catch {} }
    }

    Write-Host "=== LOCAL PORTABLE SMOKE VERIFICATION PASSED ===" -ForegroundColor Green
} finally {
    Stop-OwnedProcesses
    if (Test-Path $cleanDir) { Remove-Item -Recurse -Force $cleanDir -ErrorAction SilentlyContinue }
    if (Test-Path $missingDaemonDir) { Remove-Item -Recurse -Force $missingDaemonDir -ErrorAction SilentlyContinue }
}
