@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ERRORLEVEL="
rem Resolve relative paths before switching to the bundled package.
set "project=%~f1"
if not defined project set "project=%~dp0examples\orbit"
rem A trailing backslash would escape the closing quote in Python's argv.
if "%project:~-1%"=="\" set "project=%project%."
pushd "%~dp0" || exit /b 1
py -3.12 -B -m rivet --ide -C "%project%"
set "rc=%errorlevel%"
popd
exit /b %rc%
