# Collects the facts about this Windows machine that decide which BEVFusion route can
# run on it. Writes results\00_probe\probe.txt. No computer name, username or path is
# recorded: this repo is public.
#
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File scripts\00_probe.ps1
#
# Works in Windows PowerShell 5.1 and PowerShell 7. Installs nothing. The one thing it
# downloads is a small NVIDIA base image, and only if Docker and an NVIDIA driver are
# both present.

$ErrorActionPreference = 'Continue'

$Root = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $Root 'results\00_probe'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$File = Join-Path $Out 'probe.txt'

$lines = New-Object 'System.Collections.Generic.List[string]'

function Section([string]$Name) {
    $lines.Add('')
    $lines.Add("===== $Name =====")
}

# Runs a native command through cmd so that what it prints on stderr arrives as plain
# text. Captured directly, Windows PowerShell 5.1 wraps stderr in error records that
# include this script's full path, and with it the Windows username.
function Run([string]$CommandLine) {
    return (cmd /c "$CommandLine 2>&1")
}

# Adds any command output, line by line. WSL prints UTF-16, which arrives with NUL
# characters between letters, so those are stripped.
function Add($Text) {
    foreach ($l in ($Text | Out-String -Stream)) {
        $clean = ($l -replace "`0", '').TrimEnd()
        if ($clean -ne '') { $lines.Add($clean) }
    }
}

function Have([string]$Command) {
    return [bool](Get-Command $Command -ErrorAction SilentlyContinue)
}

Section 'date (UTC)'
Add ((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))

Section 'os'
$os = Get-CimInstance Win32_OperatingSystem
Add ("{0} | version {1} | build {2} | {3}" -f $os.Caption, $os.Version, $os.BuildNumber, $os.OSArchitecture)
Add ("PowerShell {0}" -f $PSVersionTable.PSVersion)

Section 'cpu / ram'
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Add ("cpu: {0}" -f $cpu.Name.Trim())
Add ("logical cores: {0}" -f $cpu.NumberOfLogicalProcessors)
Add ("ram: {0} GB" -f [math]::Round($os.TotalVisibleMemorySize / 1MB, 1))

Section 'disk free where this repo lives'
$drive = (Get-Item $Root).PSDrive
Add ("free: {0} GB of {1} GB" -f [math]::Round($drive.Free / 1GB, 1), [math]::Round(($drive.Free + $drive.Used) / 1GB, 1))

Section 'gpu'
$haveSmi = Have 'nvidia-smi'
if ($haveSmi) {
    Add (Run 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap --format=csv')
    if ($LASTEXITCODE -ne 0) {
        # Older drivers do not know compute_cap.
        Add (Run 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv')
    }
    Add (Run 'nvidia-smi' | Select-String 'CUDA Version' | Select-Object -First 1)
} else {
    Add 'nvidia-smi: NOT FOUND (no NVIDIA driver visible from this shell)'
}

Section 'wsl'
if (Have 'wsl') {
    $env:WSL_UTF8 = '1'
    Add (Run 'wsl --version')
    Add (Run 'wsl -l -v')
} else {
    Add 'wsl: NOT FOUND'
}

Section 'docker'
$haveDocker = Have 'docker'
$dockerUp = $false
if ($haveDocker) {
    Add (Run 'docker --version')
    $info = Run 'docker info --format server={{.ServerVersion}};os={{.OperatingSystem}};ostype={{.OSType}}'
    $dockerUp = ($LASTEXITCODE -eq 0)
    Add $info
    if (-not $dockerUp) { Add 'docker engine: NOT RUNNING (start Docker Desktop and run this again)' }
} else {
    Add 'docker: NOT FOUND'
}

Section 'gpu inside a container'
if ($dockerUp -and $haveSmi) {
    Add (Run 'docker run --rm --gpus all nvidia/cuda:11.3.1-base-ubuntu20.04 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
    if ($LASTEXITCODE -eq 0) {
        Add 'CONTAINER_GPU: OK'
    } else {
        Add 'CONTAINER_GPU: FAILED (Docker Desktop needs the WSL 2 backend and a current NVIDIA driver)'
    }
} else {
    Add 'CONTAINER_GPU: SKIPPED (docker engine or nvidia-smi missing)'
}

Section 'other tools'
foreach ($t in 'git', 'curl', 'tar') {
    if (Have $t) { Add "${t}: yes" } else { Add "${t}: NO" }
}
if (Have 'git') { Add ("git core.autocrlf: {0}" -f (Run 'git config --get core.autocrlf')) }

[System.IO.File]::WriteAllLines($File, $lines, (New-Object System.Text.UTF8Encoding($false)))

$lines | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output 'Wrote results\00_probe\probe.txt'
Write-Output 'Next, one line at a time:'
Write-Output '  git add results/00_probe'
Write-Output '  git commit -m "probe"'
Write-Output '  git push'
