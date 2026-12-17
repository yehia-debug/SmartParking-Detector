@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe (
    echo Python 3.10 or newer is required: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo Checking requirements. The first run takes a few minutes...
.venv\Scripts\python -m pip install -q -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python -m src.yolo_frames %*
pause
