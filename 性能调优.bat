@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 请先按 README 安装 Windows 服务端依赖。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import tkinter" 2>nul
if errorlevel 1 (
    echo 请在 Python 安装程序中勾选 Tcl/Tk 并重新安装。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "server\tuner_app.py"
if errorlevel 1 pause
