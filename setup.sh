#!/usr/bin/env bash
# One-time setup for a CPU Codespace, then a self-check.
set -e
cd "$(dirname "$0")"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python test_geometry.py
python test_pipeline.py
