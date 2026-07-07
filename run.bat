@echo off
REM OrbitDesk CRM one-click launcher (Windows)
cd /d "%~dp0"

if not exist .venv (
  echo [1/3] Creating virtual environment...
  py -m venv .venv || python -m venv .venv
  echo [2/3] Installing dependencies (first run only, ~2 min)...
  ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
)

if not exist data\customers.json (
  echo [2.5/3] Generating synthetic dataset...
  ".venv\Scripts\python.exe" -m src.datagen
)

echo [3/3] Starting OrbitDesk API + HEART dashboard...
start "" http://127.0.0.1:8000/dashboard/
".venv\Scripts\python.exe" -m api.app
