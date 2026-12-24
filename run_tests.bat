@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Follow the first-time setup in README.md.
  pause
  exit /b 1
)
echo Running AerialShield AI Automated Tests...
".venv\Scripts\python.exe" -m pytest -v tests/
pause
