@echo off
setlocal
if not defined APOTHEOSIS_HOME set "APOTHEOSIS_HOME=%LOCALAPPDATA%\Apotheosis"
set "play_python=%APOTHEOSIS_HOME%\.venv\Scripts\python.exe"
if not exist "%play_python%" (
    echo Apotheosis Python missing: "%play_python%". See README.md for setup.
    exit /b 1
)
"%play_python%" -X utf8 "%~dp0agent.py" play %*
exit /b %errorlevel%
