# Step 1C, NVIDIA CUDA-BEVFusion: build TensorRT engines from NVIDIA's released models
# and run them on the example frame from their repository. Windows version of run.sh,
# for Docker Desktop with the WSL 2 backend.
#
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File step1_nvidia\run.ps1
#
# Downloads about 1 GB of models, plus a TensorRT base image of several GB on the
# first run. Building the engines takes several minutes per model variant. Models
# and built engines go into the Docker volume bevfusion-data and are reused.

$ErrorActionPreference = 'Continue'

$Root = Split-Path -Parent $PSScriptRoot
$Step = Join-Path $Root 'step1_nvidia'
$Out = Join-Path $Root 'results\step1_nvidia'
$Image = 'bevfusion-nvidia:step1'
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
        Write-Output "fixed line endings: step1_nvidia\$name"
    }
}

Write-Output ">>> Building $Image"
# Run through cmd so docker's progress, which it prints on stderr, arrives as plain text.
$buildLog = New-Object 'System.Collections.Generic.List[string]'
Push-Location $Step
cmd /c "docker build -t $Image . 2>&1" | ForEach-Object { Write-Host $_; $buildLog.Add([string]$_) }
$buildExit = $LASTEXITCODE
Pop-Location
[System.IO.File]::WriteAllLines((Join-Path $Out 'docker_build.log'), $buildLog, $Utf8)
if ($buildExit -ne 0) {
    Write-Output ''
    Write-Output "Docker build failed (exit $buildExit). Commit and push results\step1_nvidia anyway."
    exit 1
}

Write-Output '>>> Running step 1C in the container'
# The container writes its own run.log and per-stage logs into results\step1_nvidia.
docker run --rm --gpus all --shm-size 8g -v "${Volume}:/data" -v "${Out}:/out" $Image bash /step/in_container.sh
$runExit = $LASTEXITCODE

Write-Output ''
Write-Output "Container exit code: $runExit"
Write-Output 'Next, one line at a time:'
Write-Output '  git add results/step1_nvidia'
Write-Output '  git commit -m "step 1C results"'
Write-Output '  git push'
exit $runExit
