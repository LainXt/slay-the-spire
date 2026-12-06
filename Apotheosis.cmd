@echo off
setlocal
set "agent_dir=%LOCALAPPDATA%\Apotheosis"
if not exist "%agent_dir%\.venv\Scripts\python.exe" (
    echo Apotheosis is missing from "%agent_dir%".
    exit /b 1
)
pushd "%agent_dir%" || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
if "%~1"=="" (
    ".venv\Scripts\python.exe" -X utf8 -m sts_bridge.play --advise
) else (
    ".venv\Scripts\python.exe" -X utf8 -m sts_bridge.play %*
)
set "play_exit=%errorlevel%"
popd
exit /b %play_exit%
