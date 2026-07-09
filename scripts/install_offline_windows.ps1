param(
    [switch]$RunTests = $true
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Wheelhouse = Join-Path $ProjectRoot "offline\wheelhouse\win-amd64-py311"
if (-not (Test-Path $Wheelhouse)) {
    throw "Offline wheelhouse not found: $Wheelhouse"
}

$PythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $PythonLauncher) {
    throw "Python launcher 'py' was not found. Install CPython 3.11 x64 first, then re-run this script."
}

$PythonVersion = (& py -3.11 -c "import platform, struct; print(platform.python_version()); print(struct.calcsize('P') * 8)" 2>$null)
if ($LASTEXITCODE -ne 0) {
    throw "CPython 3.11 was not found. This offline wheelhouse is for Windows x64 + CPython 3.11."
}
if ($PythonVersion[1] -ne "64") {
    throw "CPython 3.11 is not 64-bit. Install 64-bit CPython 3.11."
}

if (-not (Test-Path ".venv-win")) {
    py -3.11 -m venv .venv-win
}

$Python = Join-Path $ProjectRoot ".venv-win\Scripts\python.exe"
& $Python -m pip install --no-index --find-links $Wheelhouse --upgrade pip setuptools wheel
& $Python -m pip install --no-index --find-links $Wheelhouse -e ".[docs,test]"

if ($RunTests) {
    & $Python -m pytest -q
}

Write-Host "Offline setup complete. Activate with:"
Write-Host ".\.venv-win\Scripts\Activate.ps1"
Write-Host "Then try: opsdoc-search-cli stats data\knowledge-bge.db"
