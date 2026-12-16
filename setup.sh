#!/usr/bin/env bash
# Creates a virtual environment and installs dependencies (~1-2 GB: PyTorch is large).
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "Done. Activate with: source .venv/bin/activate"
