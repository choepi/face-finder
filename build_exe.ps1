# Builds dist\FaceFinder.exe (one file, CPU build, no console window).
# Needs Python 3.12 or uv on PATH. Run from this folder:  powershell -ExecutionPolicy Bypass -File build_exe.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv-build\Scripts\python.exe)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) { uv venv .venv-build --python 3.12 } else { python -m venv .venv-build }
}
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python .venv-build\Scripts\python.exe -r requirements-exe.txt
} else {
    .venv-build\Scripts\python.exe -m pip install -r requirements-exe.txt
}

# config_local.py holds personal paths of the developer and must never end up in the exe
.venv-build\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name FaceFinder --specpath build --exclude-module config_local app.py

Get-Item dist\FaceFinder.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }
