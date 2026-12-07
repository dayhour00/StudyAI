@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the virtual environment and install requirements first. See README.md.
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b %errorlevel%
