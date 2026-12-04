# Step 1, MIT BEVFusion: build the environment and evaluate the released checkpoints
# on nuScenes-mini. Windows version of run.sh, for Docker Desktop with the WSL 2 backend.
#
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File step1_mit\run.ps1
#
# Downloads about 4.6 GB (dataset 4.2 GB, checkpoints 0.4 GB) and needs about 25 GB of
# disk in total, most of it the Docker image. The dataset and checkpoints go into a
# Docker volume named bevfusion-data, which lives inside Docker's own disk: reading
# thousands of small files from there is much faster than from a Windows folder.
#
# Step 1B, the full validation split (6019 frames), is the same script with a switch:
#   powershell -ExecutionPolicy Bypass -File step1_mit\run.ps1 -Mode fullval
# It streams about 182 GB of nuScenes archives through the network, keeps only the
# validation files, and then evaluates for a few hours. Run it overnight.
#
# Safe to re-run: finished downloads and info files are reused.
# To delete the downloaded data later:  docker volume rm bevfusion-data

param([ValidateSet('mini', 'fullval')][string]$Mode = 'mini')

$ErrorActionPreference = 'Continue'

$Root = Split-Path -Parent $PSScriptRoot
$Step = Join-Path $Root 'step1_mit'
$Out = Join-Path $Root 'results\step1_mit'
if ($Mode -eq 'fullval') { $Out = Join-Path $Root 'results\step1_mit_fullval' }
$Image = 'bevfusion-mit:step1'
$Volume = 'bevfusion-data'
$Utf8 = New-Object System.Text.UTF8Encoding($false)

New-Item -ItemType Directory -Force -Path $Out | Out-Null

# Files that run inside the Linux container must not have Windows line endings.
# Git on Windows may have added them at checkout, so they are fixed in place here.
foreach ($name in (Get-ChildItem -Path $Step -File | Where-Object { $_.Extension -ne '.ps1' } | ForEach-Object { $_.Name })) {
    $path = Join-Path $Step $name
    $text = [System.IO.File]::ReadAllText($path)
    if ($text.Contains("`r")) {
        [System.IO.File]::WriteAllText($path, $text.Replace("`r`n", "`n").Replace("`r", "`n"), $Utf8)
        Write-Output "fixed line endings: step1_mit\$name"
    }
}

Write-Output ">>> Building $Image (first build takes a while: it compiles CUDA code)"
# Run through cmd so docker's progress, which it prints on stderr, arrives as plain text.
$buildLog = New-Object 'System.Collections.Generic.List[string]'
Push-Location $Step
cmd /c "docker build -t $Image . 2>&1" | ForEach-Object { Write-Host $_; $buildLog.Add([string]$_) }
$buildExit = $LASTEXITCODE
Pop-Location
[System.IO.File]::WriteAllLines((Join-Path $Out 'docker_build.log'), $buildLog, $Utf8)
if ($buildExit -ne 0) {
    Write-Output ''
    Write-Output "Docker build failed (exit $buildExit). Commit and push results\step1_mit anyway."
    exit 1
}

Write-Output '>>> Running step 1 in the container'
# The container writes its own run.log and per-stage logs into results\step1_mit.
docker run --rm --gpus all --shm-size 16g -e "MODE=$Mode" -v "${Volume}:/data" -v "${Out}:/out" $Image bash /step/in_container.sh
$runExit = $LASTEXITCODE

Write-Output ''
Write-Output "Container exit code: $runExit"
Write-Output 'Next, one line at a time:'
Write-Output "  git add results/$(Split-Path -Leaf $Out)"
Write-Output '  git commit -m "step 1 results"'
Write-Output '  git push'
exit $runExit
