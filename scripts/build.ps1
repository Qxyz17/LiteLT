# 编译 LiteLT（本机：Windows + MSVC v143 + Ninja）。
# 用法： pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
#        pwsh ... -File scripts\build.ps1 -Reconfigure
# 说明：vcvars64.bat 的环境只在它自己的 cmd 里有效（batch 里 setlocal/endlocal 会还原），
#       所以这里把 vcvars 导出的环境变量灌进当前 PowerShell 进程，再调 cmake。
[CmdletBinding()]
param(
  [ValidateSet('Release', 'Debug')][string]$Config = 'Release',
  [switch]$Reconfigure
)
$ErrorActionPreference = 'Stop'
$src = Split-Path $PSScriptRoot -Parent

$vsRoot = 'D:\Software\VisualStudio\2022\Community'
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found: $vcvars" }
$lines = & cmd.exe /c "call `"$vcvars`" >nul && set"
foreach ($line in $lines) {
  $i = $line.IndexOf('=')
  if ($i -le 0) { continue }
  $name = $line.Substring(0, $i)
  if ($name[0] -eq '=') { continue }          # cmd 的隐藏驱动器变量
  [Environment]::SetEnvironmentVariable($name, $line.Substring($i + 1), 'Process')
}
# 英文诊断：中文 Windows 下 Ninja 的 /showIncludes 前缀解析才不会静默失效
$env:VSLANG = '1033'
$cmakeBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
$ninjaBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$env:PATH = "$cmakeBin;$ninjaBin;$env:PATH"

$build = Join-Path $src 'build'
if ($Reconfigure -or -not (Test-Path (Join-Path $build 'build.ninja'))) {
  & cmake -S $src -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& cmake --build $build -j 4
exit $LASTEXITCODE
