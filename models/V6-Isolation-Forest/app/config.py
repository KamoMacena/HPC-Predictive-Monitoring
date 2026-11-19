from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "models")))
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(MODEL_DIR / "isolation_forest_if_v6.joblib"))
)
THRESHOLD_PATH = Path(
    os.getenv("THRESHOLD_PATH", str(MODEL_DIR / "threshold_if_v6.joblib"))
)
MODEL_VERSION = os.getenv("MODEL_VERSION", "v6")
MODEL_NAME = "IsolationForest-V6"
EXPECTED_THRESHOLD = 0.6454224918723985
API_KEY = os.getenv("API_KEY", "").strip()
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8100"))
