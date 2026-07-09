# Windows USB testing

This copy is intended to run from the USB stick with the local BGE model already included at:

```text
models\bge-small-en-v1.5
```

The Linux `.venv` is intentionally not copied because it cannot run on Windows. Create a Windows virtual environment on the Windows machine.

## Fully offline setup on Windows

The USB copy includes a Windows x64 / CPython 3.11 offline wheelhouse at:

```text
offline\wheelhouse\win-amd64-py311
```

This means Python packages do not need to be downloaded from the internet. You still need 64-bit CPython 3.11 installed on the Windows machine.

Open PowerShell in the copied project folder, then run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\install_offline_windows.ps1
```

That script will:

- verify `py -3.11` is available and 64-bit
- create `.venv-win`
- install pip/setuptools/wheel from the USB wheelhouse
- install the project and all Python dependencies from the USB wheelhouse with `--no-index`
- run the test suite

## Manual offline setup on Windows

If you prefer to run the commands manually:

```powershell
py -3.11 -m venv .venv-win
.\.venv-win\Scripts\Activate.ps1
python -m pip install --no-index --find-links offline\wheelhouse\win-amd64-py311 --upgrade pip setuptools wheel
python -m pip install --no-index --find-links offline\wheelhouse\win-amd64-py311 -e ".[docs,test]"
python -m pytest -q
```

If PowerShell blocks activation scripts, run this in the same PowerShell window and try activation again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Verify the project

```powershell
python -m pytest -q
opsdoc-search-cli stats data\knowledge-bge.db
```

## Try searches

Keyword search does not load the embedding model:

```powershell
opsdoc-search-cli search data\knowledge-bge.db "material control and accounting records" --mode keyword
```

Hybrid search uses the bundled local model:

```powershell
opsdoc-search-cli search data\knowledge-bge.db "material control and accounting records" --mode hybrid
```

The project does not use online embedding APIs. Vector and hybrid search expect the local model directory to remain at `models\bge-small-en-v1.5` relative to the project folder.
