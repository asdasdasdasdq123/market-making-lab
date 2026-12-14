@echo off
REM MARKET MAKING & OPTIMAL EXECUTION LAB - Windows launcher
setlocal
cd /d "%~dp0"
set PORT=8502
if not "%MMLAB_PORT%"=="" set PORT=%MMLAB_PORT%

if not exist ".venv\Scripts\python.exe" (
  echo [MMLAB] Creating local virtualenv...
  python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)

if not exist "results\experiments\latest.json" (
  echo [MMLAB] No experiment artifacts yet; running the full suite once...
  .venv\Scripts\python scripts\run_all.py
  .venv\Scripts\python scripts\make_report.py
)

if not exist "results\tests\test_summary.json" (
  .venv\Scripts\python scripts\run_tests.py
)

echo [MMLAB] Starting dashboard at http://127.0.0.1:%PORT%
.venv\Scripts\python -m streamlit run app\Home.py --server.address 127.0.0.1 --server.port %PORT% --browser.gatherUsageStats false
