import os

MODEL_PATH = os.getenv(
    "V7_MODEL_PATH",
    "/home/ubuntu/v6-model-api/models/v7/"
    "hpc_isolation_forest_v7_per_node_thresholds.joblib"
)

API_KEY = os.getenv("V7_API_KEY", "").strip()
EXPECTED_SKLEARN_VERSION = "1.9.1"
MODEL_VERSION = "v7_global_iforest_per_node_thresholds"
