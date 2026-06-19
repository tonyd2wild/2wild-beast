#!/usr/bin/env bash
# Create a local virtualenv and install dependencies.
set -e

cd "$(dirname "$0")"

PY="${PYTHON:-python3}"

echo "[setup] creating venv ..."
"$PY" -m venv venv

echo "[setup] installing requirements ..."
venv/bin/pip install --upgrade pip >/dev/null
venv/bin/pip install -r requirements.txt

echo
echo "[setup] done. run the dashboard with:"
echo
echo "    venv/bin/python dashboard.py"
echo
echo "then open http://localhost:8888"
