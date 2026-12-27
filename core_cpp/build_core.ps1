$ErrorActionPreference = "Stop"

$CoreDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StudioRoot = Split-Path -Parent $CoreDir
$VenvPy = Join-Path $StudioRoot ".venv\Scripts\python.exe"
$BuildDir = Join-Path $CoreDir "build"

if (-not (Test-Path -LiteralPath $VenvPy)) {
    throw "Studio venv python not found: $VenvPy"
}

$VsWhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $VsWhere)) {
    throw "vswhere.exe not found. Ensure VS 2022 Build Tools is installed."
}
$VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $VsPath) {
    throw "No Visual Studio C++ Build Tools installation found."
}
$VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path -LiteralPath $VcVars)) {
    throw "vcvars64.bat not found at $VcVars"
}

$CmakeExe = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $CmakeExe) {
    $CmakeCandidate = "C:\Program Files\CMake\bin\cmake.exe"
    if (Test-Path -LiteralPath $CmakeCandidate) { $CmakeExe = $CmakeCandidate }
}
if (-not $CmakeExe) { throw "cmake.exe not found" }

$NinjaExe = Join-Path $StudioRoot ".venv\Scripts\ninja.exe"
$PybindDir = (& $VenvPy -c "import pybind11; print(pybind11.get_cmake_dir())").Trim()

Write-Output "VS Path    : $VsPath"
Write-Output "CMake      : $CmakeExe"
Write-Output "Ninja      : $NinjaExe"
Write-Output "Python     : $VenvPy"
Write-Output "pybind11   : $PybindDir"

$Cmd = @"
call "$VcVars"
if errorlevel 1 exit /b 1
"$CmakeExe" -S "$CoreDir" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="$NinjaExe" -DPython_EXECUTABLE="$VenvPy" -Dpybind11_DIR="$PybindDir"
if errorlevel 1 exit /b 1
"$CmakeExe" --build "$BuildDir" --config Release
if errorlevel 1 exit /b 1
"@

$TempBat = Join-Path $CoreDir "_build_tmp.bat"
Set-Content -LiteralPath $TempBat -Value $Cmd -Encoding ASCII
try {
    & cmd.exe /c "`"$TempBat`""
    if ($LASTEXITCODE -ne 0) {
        throw "CMake/Ninja build failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item -LiteralPath $TempBat -ErrorAction SilentlyContinue
}

Write-Output "BUILD SUCCESS! Verifying import..."
& $VenvPy -c "import sys; sys.path.insert(0, r'$StudioRoot'); import core_cpp; print('Imported core_cpp OK! OMP max threads =', core_cpp.get_omp_max_threads())"
