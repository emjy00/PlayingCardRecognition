@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\CardLab\env312\Scripts\python.exe"
if not exist "%PY%" (
    echo Run Setup.cmd first.
    exit /b 1
)
"%PY%" -B build_release.py
exit /b %errorlevel%
