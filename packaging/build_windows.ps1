# Build dist/RetroMLG (RetroMLG.exe + folders) and dist/RetroMLG-windows.zip on Windows.
#   1. Python 3.11 x64 on PATH
#   2. a stable-retro Windows wheel in dist-wheels/ (CI cross-compiles it: packaging/build_stable_retro_wheel.sh)
#   3. powershell -ExecutionPolicy Bypass -File packaging/build_windows.ps1
param([switch]$Cuda, [switch]$SplitArchive)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m pip install --upgrade pip
if ($Cuda) {
    python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128"
} else {
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
}
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
python -m pip install (Get-ChildItem dist-wheels\stable_retro-*.whl | Select-Object -First 1).FullName
python -m pip install "gymnasium>=1.0" "stable-baselines3>=2.3" "numpy>=1.26" "pygame>=2.5" "imageio-ffmpeg>=0.5" "tkinterdnd2>=0.4" "psutil>=5.9" pytest pyinstaller

pyinstaller packaging/retromlg.spec --noconfirm --distpath dist --workpath build
if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }

$app = "dist\RetroMLG"
Copy-Item -Recurse -Force configs "$app\configs"
New-Item -ItemType Directory -Force "$app\roms", "$app\runs", "$app\states", "$app\custom_games" | Out-Null
Copy-Item packaging\README-windows.txt "$app\README.txt"
if ($SplitArchive) {
    if (-not $Cuda) { throw "Split archives are for CUDA releases." }
    7z a -t7z -mx=1 -v1800m dist/RetroMLG-CUDA.7z $app
    if ($LASTEXITCODE) { throw "Cannot create CUDA archive" }
    7z t dist/RetroMLG-CUDA.7z.001
    if ($LASTEXITCODE) { throw "Invalid CUDA archive" }
    return
}
$archive = if ($Cuda) { "dist\RetroMLG-CUDA.zip" } else { "dist\RetroMLG-windows.zip" }
python -m zipfile -c $archive $app
if ($LASTEXITCODE -ne 0) { throw "Archiving failed" }
Get-Item $archive | Select-Object Name, @{n="MB"; e={[math]::Round($_.Length / 1MB)}}
