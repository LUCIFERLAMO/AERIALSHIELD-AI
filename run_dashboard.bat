@echo off
cd /d "%~dp0"
echo Starting AerialShield AI Dashboard on http://localhost:8501 ...
".venv\Scripts\python.exe" main.py --mode dashboard --port 8501
pause
