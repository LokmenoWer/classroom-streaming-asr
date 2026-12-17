@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 未找到 .venv，请先安装 Python 依赖。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u "server\asr_server.py"
pause
