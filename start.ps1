[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host ".venv is missing; running installer first..."
    & (Join-Path $PSScriptRoot "install.ps1")
}

if (-not (Test-Path $venvPython)) {
    throw "Whirl virtual environment was not created successfully."
}

$port = if ($env:WHIRL_PORT) { $env:WHIRL_PORT } else { "8080" }
$modelsDir = if ($env:WHIRL_MODELS_DIR) { $env:WHIRL_MODELS_DIR } else { "models" }

Write-Host "Starting Whirl..."
Write-Host "Local URL: http://localhost:$port"
Write-Host "Models: $modelsDir"
Write-Host "Press Ctrl+C to stop."
Write-Host ""

& $venvPython -m server.main
exit $LASTEXITCODE
