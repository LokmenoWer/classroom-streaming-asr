@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u "server\history_desktop.py"
) else (
    python -u "server\history_desktop.py" --read-only
)
if errorlevel 1 pause
