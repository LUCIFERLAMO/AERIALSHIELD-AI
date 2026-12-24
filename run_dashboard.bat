@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Follow the first-time setup in README.md.
  pause
  exit /b 1
)
echo Starting AerialShield AI Dashboard on http://localhost:8501 ...
".venv\Scripts\python.exe" main.py --mode dashboard --port 8501
pause
