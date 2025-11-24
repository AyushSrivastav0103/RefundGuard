#!/usr/bin/env bash
set -euo pipefail

echo "[setup_models] creating directories..."
mkdir -p models
mkdir -p logs

echo "[setup_models] done creating models/ and logs/"

# Try to trigger a YOLO weight cache if ultralytics is installed
python - <<'PY'
import sys
try:
    from importlib import import_module
    ultralytics = import_module("ultralytics")
    print("[setup_models.py] ultralytics present. Attempting to instantiate YOLO to ensure weights are cached (may download).")
    try:
        from ultralytics import YOLO
        YOLO("yolov8n.pt")
        print("[setup_models.py] YOLO object created (weights should be cached).")
    except Exception as e:
        print("[setup_models.py] YOLO instantiation failed:", e)
except Exception as e:
    print("[setup_models.py] ultralytics not installed; skipping YOLO weight fetch.")
PY

echo "[setup_models] finished."
