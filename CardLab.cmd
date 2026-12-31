@echo off
setlocal
cd /d "%~dp0"
if not exist "%LOCALAPPDATA%\CardLab\env312\Scripts\python.exe" goto setup
if not exist "%LOCALAPPDATA%\CardLab\env312\Lib\site-packages\PySide6\QtWidgets.pyd" goto setup
if not exist "%LOCALAPPDATA%\CardLab\env312\Lib\site-packages\torch\__init__.py" goto setup
if not exist "%LOCALAPPDATA%\CardLab\env312\Lib\site-packages\ultralytics\__init__.py" goto setup
if not exist "models\best.pt" echo Model missing. Geometry mode is available. See README.md for model setup.
"%LOCALAPPDATA%\CardLab\env312\Scripts\python.exe" -B src\filtered_console.py
if errorlevel 1 pause
exit /b
:setup
echo Run Setup.cmd first.
pause
