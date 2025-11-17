#!/bin/bash
cd "$(dirname "$0")"
source ../../.venv/bin/activate

cd ..
PYTHONPATH="$(pwd):$PYTHONPATH" python -u server/model_server.py

