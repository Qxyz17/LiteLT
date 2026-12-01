# LiteLT environment self-check.
# Mirrors the project's "3-minute self-check": toolchain versions, then a real
# configure + build + ctest with the exact required flags, on both generators.
#
#   powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1
#   powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1 -Generator vs
#   powershell -ExecutionPolicy Bypass -File .envcheck\selfcheck.ps1 -Generator ninja

[CmdletBinding()]
param(
    [ValidateSet('both', 'vs', 'ninja')]
    [string]$Generator = 'both',
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release',
    [string]$SourceDir = ''
)

$ErrorActionPreference = 'Stop'

# $PSScriptRoot is not yet populated while parameter defaults are evaluated.
if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = $PSScriptRoot   # .envcheck\ holds the standalone CMakeLists.txt
}

$vsRoot = 'D:\software\VisualStudio\2022\Community'
if (-not (Test-Path $vsRoot)) {
    $vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    $vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsRoot) { throw "Visual Studio 2022 with MSVC v143 not found." }
}

$cmakeBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
$ninjaBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$env:PATH = "$cmakeBin;$ninjaBin;$env:PATH"

function Import-MsvcEnvironment {
    param([string]$VsRoot)
    $vcvars = Join-Path $VsRoot 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found: $vcvars" }
    $lines = & cmd.exe /c "call `"$vcvars`" >nul && set"
    foreach ($line in $lines) {
        $idx = $line.IndexOf('=')
        if ($idx -le 0) { continue }
        $name = $line.Substring(0, $idx)
        if ($name[0] -eq '=') { continue }   # skip cmd's hidden drive vars
        [Environment]::SetEnvironmentVariable($name, $line.Substring($idx + 1), 'Process')
    }
    Write-Host "  vcvars64 imported from $vsRoot"
}

Write-Host "=== 1. Toolchain ===" -ForegroundColor Cyan
Import-MsvcEnvironment -VsRoot $vsRoot
# Force English MSVC diagnostics: on a zh-CN Windows the localized
# "Note: including file:" prefix breaks CMake's /showIncludes parsing, which
# floods the Ninja build log and degrades header dependency tracking.
$env:VSLANG = '1033'
$clOut = (& cmd.exe /c "cl 2>&1" | Where-Object { $_ -match '\b19\.\d+\.\d+' } | Select-Object -First 1)
if (-not $clOut) { $clOut = '(cl did not report a version)' }
Write-Host "  cl      : $($clOut.Trim())"
if ($clOut -notmatch '19\.[34]\d') {
    Write-Warning "Expected MSVC 19.3x/19.4x (v143); got: $clOut"
}
Write-Host "  cmake   : $((& cmake --version | Select-Object -First 1))"
Write-Host "  ninja   : $(& ninja --version)"
$sdk = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\Include' -Directory -ErrorAction SilentlyContinue |
       Sort-Object Name -Descending | Select-Object -First 1
Write-Host "  winsdk  : $($sdk.Name)"

function Invoke-Build {
    param([string]$Name, [string[]]$ConfigureArgs, [string]$BuildDir)

    Write-Host "`n=== $Name ===" -ForegroundColor Cyan
    if (Test-Path $BuildDir) { Remove-Item $BuildDir -Recurse -Force }

    & cmake -S $SourceDir -B $BuildDir @ConfigureArgs
    if ($LASTEXITCODE -ne 0) { throw "$Name configure failed" }

    & cmake --build $BuildDir --config $Config
    if ($LASTEXITCODE -ne 0) { throw "$Name build failed" }

    & ctest --test-dir $BuildDir -C $Config --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "$Name tests failed" }
}

$buildRoot = Join-Path $PSScriptRoot 'build'
$results = @()

if ($Generator -in @('both', 'vs')) {
    Invoke-Build -Name 'Visual Studio 17 2022 generator' `
        -ConfigureArgs @('-G', 'Visual Studio 17 2022', '-A', 'x64') `
        -BuildDir (Join-Path $buildRoot 'vs')
    $results += 'VS 2022 generator: configure + build + ctest OK'
}

if ($Generator -in @('both', 'ninja')) {
    Invoke-Build -Name 'Ninja generator' `
        -ConfigureArgs @('-G', 'Ninja', "-DCMAKE_BUILD_TYPE=$Config") `
        -BuildDir (Join-Path $buildRoot 'ninja')
    $results += 'Ninja generator: configure + build + ctest OK'
}

Write-Host "`n=== Environment verdict ===" -ForegroundColor Green
$results | ForEach-Object { Write-Host "  [PASS] $_" }
Write-Host "`nAll environment checks passed."
