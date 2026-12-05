# Build dist/RetroMLG (RetroMLG.exe + folders) and dist/RetroMLG-windows.zip on Windows.
#   1. Python 3.11 x64 on PATH
#   2. a stable-retro Windows wheel in dist-wheels/ (CI cross-compiles it: packaging/build_stable_retro_wheel.sh)
#   3. powershell -ExecutionPolicy Bypass -File packaging/build_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch   # CPU torch: ~1/10 the size of CUDA
python -m pip install (Get-ChildItem dist-wheels\stable_retro-*.whl | Select-Object -First 1).FullName
python -m pip install "gymnasium>=1.0" "stable-baselines3>=2.3" "numpy>=1.26" "pygame>=2.5" "imageio-ffmpeg>=0.5" "tkinterdnd2>=0.4" pytest pyinstaller

pyinstaller packaging/retromlg.spec --noconfirm --distpath dist --workpath build
if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }

$app = "dist\RetroMLG"
Copy-Item -Recurse -Force configs "$app\configs"
New-Item -ItemType Directory -Force "$app\roms", "$app\runs", "$app\states", "$app\custom_games" | Out-Null
Copy-Item packaging\README-windows.txt "$app\README.txt"
Compress-Archive -Force -Path $app -DestinationPath dist\RetroMLG-windows.zip
Get-Item dist\RetroMLG-windows.zip | Select-Object Name, @{n="MB"; e={[math]::Round($_.Length / 1MB)}}
