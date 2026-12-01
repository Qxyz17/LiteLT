@echo off
rem ---------------------------------------------------------------------------
rem LiteLT dev shell: opens a prompt with MSVC v143 + CMake + Ninja ready.
rem Usage:
rem   devshell.cmd                          -> interactive developer prompt
rem   devshell.cmd cmake --version          -> run one command inside that env
rem ---------------------------------------------------------------------------
setlocal
set "VS_ROOT=D:\software\VisualStudio\2022\Community"
set "CMAKE_BIN=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
set "NINJA_BIN=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"

call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo [devshell] ERROR: vcvars64.bat failed - is "MSVC v143 x64/x86 build tools" installed?
  exit /b 1
)

rem Prepend after vcvars so the MSVC PATH survives (never expand %PATH% before this line).
set "PATH=%CMAKE_BIN%;%NINJA_BIN%;%PATH%"
set "VCPKG_ROOT=%VS_ROOT%\VC\vcpkg"
rem English diagnostics keep CMake's /showIncludes prefix parsing working (Ninja).
set "VSLANG=1033"

if "%~1"=="" (
  echo [devshell] MSVC v143 + CMake + Ninja ready. Type "exit" to leave.
  cmd /k
) else (
  %*
)
endlocal
