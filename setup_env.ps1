<#
.SYNOPSIS
    One-click developer & deployment bootstrap for HoloResNet Studio (Windows PowerShell 5.1+).
.PARAMETER CudaProfile
    cu128 (RTX 5090 / Blackwell, default) or cu124 (RTX 3090 / 4090 / Ampere-Ada).
.PARAMETER BuildDesktop
    Also build the native Tauri v2 Windows executable (requires Rust/Cargo + WebView2).
.PARAMETER SkipFrontend
    Skip npm install & Vite production build (backend-only mode).
#>
param(
    [ValidateSet("cu128", "cu124")]
    [string]$CudaProfile = "cu128",
    [switch]$BuildDesktop,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $Root ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "=== [1/5] Checking Python 3.12 & creating .venv ===" -ForegroundColor Cyan
if (-not (Test-Path -LiteralPath $VenvPy)) {
    $SysPy = (Get-Command python -ErrorAction SilentlyContinue).Source
    if (-not $SysPy) { throw "Python 3.12 not found on PATH. Install Python 3.12 (64-bit) first." }
    & $SysPy -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create venv" }
}
& $VenvPy -m pip install --upgrade pip setuptools wheel

Write-Host "=== [2/5] Installing PyTorch ($CudaProfile), CuPy & Python requirements ===" -ForegroundColor Cyan
if ($CudaProfile -eq "cu128") {
    & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    & $VenvPy -m pip install cupy-cuda13x
} else {
    & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    & $VenvPy -m pip install cupy-cuda12x
}
if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch/CuPy" }

& $VenvPy -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements.txt" }

Write-Host "=== [3/5] Building C++17 + OpenMP + AVX2 native core (_holoresnet_core.pyd) ===" -ForegroundColor Cyan
& powershell -ExecutionPolicy Bypass -File (Join-Path $Root "core_cpp\build_core.ps1")
if ($LASTEXITCODE -ne 0) { throw "core_cpp build failed. Ensure VS 2022 C++ Build Tools + CMake are installed." }

if (-not $SkipFrontend) {
    Write-Host "=== [4/5] Building React + TypeScript + WebGL2 frontend ===" -ForegroundColor Cyan
    $NpmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue).Source
    if (-not $NpmCmd -and (Test-Path "C:\Program Files\nodejs\npm.cmd")) {
        $env:Path = "C:\Program Files\nodejs;" + $env:Path
        $NpmCmd = "C:\Program Files\nodejs\npm.cmd"
    }
    if (-not $NpmCmd) { throw "Node.js / npm.cmd not found. Install Node.js 20+ LTS first." }
    Push-Location (Join-Path $Root "frontend")
    try {
        & $NpmCmd ci
        if ($LASTEXITCODE -ne 0) { & $NpmCmd install }
        if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
        & $NpmCmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "=== [4/5] Skipping frontend build (-SkipFrontend) ===" -ForegroundColor Yellow
}

if ($BuildDesktop) {
    Write-Host "=== [5/5] Building Tauri v2 desktop executable ===" -ForegroundColor Cyan
    $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Rust/Cargo not found. Install rustup first."
    }
    Push-Location (Join-Path $Root "desktop\src-tauri")
    try {
        cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "Tauri desktop build failed" }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "=== [5/5] Skipping Tauri desktop build (pass -BuildDesktop to compile .exe) ===" -ForegroundColor Yellow
}

Write-Host "`nBootstrap complete! Launch via:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File `"$Root\launch_studio.ps1`" -WebOnly" -ForegroundColor White
