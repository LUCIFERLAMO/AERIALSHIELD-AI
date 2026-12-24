@echo off
cd /d "%~dp0"
echo Running AerialShield AI Automated Tests...
".venv\Scripts\python.exe" -m pytest -v tests/
pause
