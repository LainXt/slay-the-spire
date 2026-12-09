@echo off
setlocal
set "py=%~dp0.venv\Scripts\python.exe"
if not exist "%py%" (
    if not defined APOTHEOSIS_HOME set "APOTHEOSIS_HOME=%LOCALAPPDATA%\Apotheosis"
    set "py=%APOTHEOSIS_HOME%\.venv\Scripts\python.exe"
)
if not exist "%py%" set "py=python"

set "char=%~1"
if not "%char%"=="" goto :has_arg

echo ==========================================
echo   Slay the Spire 1 AI Agent (4 Characters)
echo ==========================================
echo   1. Ironclad   - Apotheosis pi3c10 (auto-launches game)
echo   2. Silent     - Local Combat AI + Hybrid Solver (auto-launches Modded StS)
echo   3. Defect     - Local Combat AI + Hybrid Solver (auto-launches Modded StS)
echo   4. Watcher    - Local Combat AI + Hybrid Solver (auto-launches Modded StS)
echo.
set "pick="
set /p "pick=Choose character [1-4, default 1]: "
if "%pick%"=="" set "pick=1"
if "%pick%"=="1" set "char=ironclad"
if "%pick%"=="2" set "char=silent"
if "%pick%"=="3" set "char=defect"
if "%pick%"=="4" set "char=watcher"
if "%char%"=="" set "char=%pick%"
"%py%" -X utf8 "%~dp0agent.py" play --character "%char%"
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%

:has_arg
shift
set "rest="
:collect
if "%~1"=="" goto :run
set "rest=%rest% %1"
shift
goto :collect

:run
"%py%" -X utf8 "%~dp0agent.py" play --character "%char%"%rest%
exit /b %errorlevel%
