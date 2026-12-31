@echo off
setlocal
cd /d "%~dp0"
set "ENV_DIR=%LOCALAPPDATA%\CardLab\env312"
set "UV_HTTP_TIMEOUT=600"
set "UV_HTTP_RETRIES=10"
if not exist "%ENV_DIR%\Scripts\python.exe" (
    uv venv --quiet --python 3.12 "%ENV_DIR%" 2>nul || goto failure
)
uv pip install --quiet --offline --python "%ENV_DIR%\Scripts\python.exe" -r requirements-windows.lock 2>nul
if errorlevel 1 uv pip install --quiet --python "%ENV_DIR%\Scripts\python.exe" -r requirements-windows.lock 2>nul
if errorlevel 1 goto failure
if not exist models\best.pt echo See README.md for checkpoint setup.
echo Environment installed. Open CardLab.cmd when ready.
pause
exit /b 0
:failure
echo Setup failed. Check that uv is installed and package downloads are available.
pause
exit /b 1
