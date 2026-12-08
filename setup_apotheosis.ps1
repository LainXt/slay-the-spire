<#
.SYNOPSIS
    One-click Windows deployment for Slay the Spire 1 AI Agent (Apotheosis + 4-character local pipeline).
.DESCRIPTION
    Clones/updates StS-Apotheosis/Apotheosis at the pinned verified commit, syncs its uv environment,
    runs setup_game.py, and syncs this repository's Python environment.
#>
[CmdletBinding()]
param(
    [string]$InstallDir = $(if ($env:APOTHEOSIS_HOME) { $env:APOTHEOSIS_HOME } else { Join-Path $env:LOCALAPPDATA "Apotheosis" }),
    [string]$RepoUrl = "https://github.com/StS-Apotheosis/Apotheosis.git",
    [string]$Commit = "d27aa91a56315a850d64124b692101e34fc1abd2",
    [string]$GameDir = "",
    [string]$ModsDir = "",
    [switch]$SkipGameSetup,
    [switch]$SkipProjectSync
)

$ErrorActionPreference = "Stop"

function Resolve-Tool {
    param([string]$Name, [string[]]$Fallbacks = @())
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($candidate in $Fallbacks) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    throw "Required tool '$Name' was not found on PATH. Install $Name and re-run."
}

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments, [string]$WorkDir = $null)
    Write-Host ">> $Exe $($Arguments -join ' ')" -ForegroundColor Cyan
    if ($WorkDir) { Push-Location $WorkDir }
    try {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code $LASTEXITCODE`: $Exe $($Arguments -join ' ')"
        }
    } finally {
        if ($WorkDir) { Pop-Location }
    }
}

$gitExe = Resolve-Tool -Name "git" -Fallbacks @("C:\Program Files\Git\cmd\git.exe", "C:\msys64\usr\bin\git.exe")
$uvExe = Resolve-Tool -Name "uv" -Fallbacks @("$env:USERPROFILE\.local\bin\uv.exe", "$env:USERPROFILE\.cargo\bin\uv.exe")

Write-Host "=== Step 1/3: Install or update Apotheosis ($InstallDir) ===" -ForegroundColor Green
if (Test-Path (Join-Path $InstallDir ".git")) {
    Invoke-Checked -Exe $gitExe -Arguments @("fetch", "origin", "--tags") -WorkDir $InstallDir
} elseif (Test-Path $InstallDir) {
    throw "Directory '$InstallDir' exists but is not a git repo. Move it or pass -InstallDir."
} else {
    $parent = Split-Path -Parent $InstallDir
    if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Invoke-Checked -Exe $gitExe -Arguments @("clone", $RepoUrl, $InstallDir)
}

Invoke-Checked -Exe $gitExe -Arguments @("checkout", "--detach", $Commit) -WorkDir $InstallDir
Invoke-Checked -Exe $uvExe -Arguments @("sync", "--locked") -WorkDir $InstallDir

if (-not $SkipGameSetup) {
    Write-Host "=== Step 2/3: Configure Apotheosis game & mods ===" -ForegroundColor Green
    $setupArgs = @("run", "python", "setup_game.py")
    if ($GameDir) { $setupArgs += @("--game", $GameDir) }
    if ($ModsDir) { $setupArgs += @("--mods", $ModsDir) }
    Invoke-Checked -Exe $uvExe -Arguments $setupArgs -WorkDir $InstallDir
} else {
    Write-Host "=== Step 2/3: Skipping setup_game.py (-SkipGameSetup) ===" -ForegroundColor Yellow
}

if (-not $SkipProjectSync) {
    Write-Host "=== Step 3/3: Sync local repository uv environment ===" -ForegroundColor Green
    Invoke-Checked -Exe $uvExe -Arguments @("sync") -WorkDir $PSScriptRoot
} else {
    Write-Host "=== Step 3/3: Skipping project uv sync (-SkipProjectSync) ===" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "  Ironclad (Apotheosis pi3c10): .\Apotheosis.cmd"
Write-Host "  4-character launcher:         .\PlayCharacter.cmd"
Write-Host "  Sync & retrain A20H policy:   .\.venv\Scripts\python.exe sync_heart_data.py --include-steam"
