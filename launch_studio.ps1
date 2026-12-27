param(
    [switch]$WebOnly,
    [switch]$Lan,
    [int]$Port = 8765
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Server = Join-Path $Root "backend\run_server.py"
$Exe = Join-Path $Root "desktop\src-tauri\target\release\holoresnet-studio.exe"
$BindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

if ($WebOnly -or -not (Test-Path $Exe)) {
    Write-Host "Starting HoloResNet Studio Backend + Web UI on http://${BindHost}:${Port} ..." -ForegroundColor Cyan
    & $Py $Server --host $BindHost --port $Port
    exit $LASTEXITCODE
}

$env:HOLORESNET_STUDIO_ROOT = $Root
$env:HOLORESNET_STUDIO_HOST = $BindHost
$env:HOLORESNET_STUDIO_PORT = "$Port"
Write-Host "Launching HoloResNet Studio Desktop Client..." -ForegroundColor Cyan
Start-Process -FilePath $Exe
