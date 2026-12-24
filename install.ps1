# Install Durian on Windows: Python, the locked packages and the pretrained models.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:Path = "$HOME\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression }
uv sync --locked --all-extras
if ($LASTEXITCODE) { exit $LASTEXITCODE }
uv run --locked python -m durian.weights
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Write-Host "Installed. If your shell does not find uv, open a new terminal."
