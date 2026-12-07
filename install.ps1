[CmdletBinding()]
param(
    [switch]$Force,
    [ValidateSet("cuda", "cpu", "transport")]
    [string]$Backend = "cuda"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if ($Force -and (Test-Path $venvDir)) {
    Write-Host "Removing existing .venv..."
    $resolvedVenv = (Resolve-Path -LiteralPath $venvDir).Path
    $venvItem = Get-Item -LiteralPath $resolvedVenv -Force
    if ($resolvedVenv -ne $venvDir -or $venvItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Refusing to remove a redirected .venv."
    }
    Remove-Item -Recurse -Force -LiteralPath $resolvedVenv
}

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating Whirl virtual environment..."
    $created = $false

    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -c "import sys" *> $null
        if ($LASTEXITCODE -eq 0) {
            & py -3.11 -m venv $venvDir
            $created = $true
        } else {
            & py -3.10 -c "import sys" *> $null
            if ($LASTEXITCODE -eq 0) {
                & py -3.10 -m venv $venvDir
                $created = $true
            }
        }
    }

    if (-not $created -and (Get-Command python -ErrorAction SilentlyContinue)) {
        & python -m venv $venvDir
        if ($LASTEXITCODE -eq 0) {
            $created = $true
        }
    }

    if (-not $created -or -not (Test-Path $venvPython)) {
        throw "Could not create .venv. Install Python 3.10 or 3.11 and run install.bat again."
    }
}

$pythonVersion = & $venvPython -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
Write-Host "Using Python $pythonVersion"

& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "Could not update pip." }
& $venvPython -m server.install_dependencies --backend $Backend

if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

Write-Host ""
Write-Host "Whirl is installed in .venv."
Write-Host "Start it with: .\start.bat"
