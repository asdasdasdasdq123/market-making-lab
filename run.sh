#!/usr/bin/env bash
# MARKET MAKING & OPTIMAL EXECUTION LAB — local dashboard launcher.
# Fully local: no cloud services, API keys or paid data.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${MMLAB_PORT:-8502}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[MMLAB] Creating local virtualenv (.venv)..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f "results/experiments/latest.json" ]; then
  echo "[MMLAB] No experiment artifacts yet; running the full suite once..."
  .venv/bin/python scripts/run_all.py
  .venv/bin/python scripts/make_report.py
fi

if [ ! -f "results/tests/test_summary.json" ]; then
  echo "[MMLAB] No test manifest yet; running the offline suite once..."
  .venv/bin/python scripts/run_tests.py || true
fi

echo "[MMLAB] Starting dashboard at http://127.0.0.1:${PORT}"
echo "Press Ctrl+C to stop."
exec .venv/bin/python -m streamlit run app/Home.py \
  --server.address 127.0.0.1 \
  --server.port "${PORT}" \
  --browser.gatherUsageStats false
