from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import MODEL_NAME, MODEL_PATH, MODEL_VERSION, THRESHOLD_PATH
from app.preprocessing import MODEL_FEATURES, build_v6_features
from app.schemas import Observation

logger = logging.getLogger(__name__)
REQUIRED_OBSERVATIONS = 61  # current minute plus the previous 60 one-minute rows


@dataclass
class NodeHistory:
    observations: deque[Observation] = field(
        default_factory=lambda: deque(maxlen=REQUIRED_OBSERVATIONS)
    )
    latest_prediction: dict[str, Any] | None = None


class V6ModelService:
    """Loads V6 artifacts and keeps independent in-memory history per node."""

    def __init__(self, model_path: Path = MODEL_PATH, threshold_path: Path = THRESHOLD_PATH):
        self.model_path = model_path
        self.threshold_path = threshold_path
        self.model: Any | None = None
        self.threshold: float | None = None
        self.load_error: str | None = None
        self.histories: dict[str, NodeHistory] = {}
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.threshold is not None

    def load(self) -> None:
        with self._lock:
            try:
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
                if not self.threshold_path.is_file():
                    raise FileNotFoundError(
                        f"Threshold artifact not found: {self.threshold_path}"
                    )
                model = joblib.load(self.model_path)
                loaded_threshold = joblib.load(self.threshold_path)
                threshold = float(loaded_threshold)
                if not math.isfinite(threshold):
                    raise ValueError("Loaded threshold is not finite")

                model_features = list(getattr(model, "feature_names_in_", []))
                if model_features and model_features != MODEL_FEATURES:
                    raise ValueError(
                        "Model feature_names_in_ does not match the V6 feature order. "
                        f"Expected {MODEL_FEATURES}; received {model_features}"
                    )
                if int(getattr(model, "n_features_in_", -1)) != len(MODEL_FEATURES):
                    raise ValueError(
                        f"Expected a {len(MODEL_FEATURES)}-feature model; "
                        f"received n_features_in_={getattr(model, 'n_features_in_', None)}"
                    )
                # Smoke-test the interface without generating a user prediction.
                if not callable(getattr(model, "score_samples", None)):
                    raise TypeError("Loaded model does not expose score_samples()")

                self.model = model
                self.threshold = threshold
                self.load_error = None
                logger.info("Loaded %s from %s", MODEL_NAME, self.model_path)
            except Exception as exc:  # service remains available in degraded mode
                self.model = None
                self.threshold = None
                self.load_error = str(exc)
                logger.exception("Could not load V6 model")

    def ingest(self, observation: Observation) -> dict[str, Any]:
        with self._lock:
            node = self.histories.setdefault(observation.node_id, NodeHistory())
            history = node.observations
            ts = observation.timestamp_utc.astimezone(timezone.utc)

            if history:
                previous_ts = history[-1].timestamp_utc
                if ts == previous_ts:
                    return self._status(
                        observation.node_id,
                        ts,
                        "duplicate",
                        "This node already has an observation for this minute; ignored.",
                        len(history),
                    )
                if ts < previous_ts:
                    raise ValueError(
                        f"Out-of-order timestamp for {observation.node_id}: "
                        f"{ts.isoformat()} is earlier than {previous_ts.isoformat()}"
                    )
                expected = previous_ts + timedelta(minutes=1)
                if ts != expected:
                    gap_minutes = int((ts - previous_ts).total_seconds() // 60) - 1
                    history.clear()
                    node.latest_prediction = None
                    history.append(observation)
                    return self._status(
                        observation.node_id,
                        ts,
                        "warming_up",
                        f"History reset because {gap_minutes} minute(s) were missing. "
                        "A new continuous 61-observation window is required.",
                        len(history),
                    )
            else:
                # First observation starts a clean node-specific warm-up window.
                history.append(observation)
                return self._status(
                    observation.node_id,
                    ts,
                    "warming_up",
                    "Collecting one-minute history; no values are fabricated.",
                    len(history),
                )

            history.append(observation)
            if len(history) < REQUIRED_OBSERVATIONS:
                return self._status(
                    observation.node_id,
                    ts,
                    "warming_up",
                    "Waiting for 60 minutes of continuous history.",
                    len(history),
                )

            if not self.is_loaded:
                return self._status(
                    observation.node_id,
                    ts,
                    "model_unavailable",
                    self.load_error or "V6 model artifacts are not loaded.",
                    len(history),
                )

            current = history[-1].metrics.model_dump()
            one_hour_lag = history[0].metrics.model_dump()
            feature_values = build_v6_features(current, one_hour_lag)
            # DataFrame column names/order match the original sklearn training input.
            frame = pd.DataFrame([feature_values], columns=MODEL_FEATURES)
            anomaly_score = float(-self.model.score_samples(frame)[0])
            is_anomaly = anomaly_score >= float(self.threshold)

            result = {
                "node_id": observation.node_id,
                "timestamp_utc": ts.isoformat().replace("+00:00", "Z"),
                "status": "scored",
                "message": None,
                "history_count": len(history),
                "required_observations": REQUIRED_OBSERVATIONS,
                "warmup_remaining": 0,
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "anomaly_score": anomaly_score,
                "threshold": float(self.threshold),
                "is_anomaly": bool(is_anomaly),
                "classification": "anomaly" if is_anomaly else "normal",
                "feature_count": len(MODEL_FEATURES),
            }
            node.latest_prediction = result
            return result

    @staticmethod
    def _status(
        node_id: str,
        timestamp: datetime,
        status: str,
        message: str,
        history_count: int,
    ) -> dict[str, Any]:
        return {
            "node_id": node_id,
            "timestamp_utc": timestamp.isoformat().replace("+00:00", "Z"),
            "status": status,
            "message": message,
            "history_count": history_count,
            "required_observations": REQUIRED_OBSERVATIONS,
            "warmup_remaining": max(0, REQUIRED_OBSERVATIONS - history_count),
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "anomaly_score": None,
            "threshold": None,
            "is_anomaly": None,
            "classification": None,
            "feature_count": None,
        }

    def ingest_batch(self, observations: list[Observation]) -> list[dict[str, Any]]:
        # Sort by node and timestamp so historical backfill can be supplied in one call.
        ordered = sorted(observations, key=lambda item: (item.node_id, item.timestamp_utc))
        return [self.ingest(item) for item in ordered]

    def node_status(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            node = self.histories.get(node_id)
            if node is None or not node.observations:
                return {
                    "node_id": node_id,
                    "history_count": 0,
                    "required_observations": REQUIRED_OBSERVATIONS,
                    "warmup_remaining": REQUIRED_OBSERVATIONS,
                    "latest_timestamp_utc": None,
                    "latest_prediction": None,
                }
            latest = node.observations[-1]
            return {
                "node_id": node_id,
                "history_count": len(node.observations),
                "required_observations": REQUIRED_OBSERVATIONS,
                "warmup_remaining": max(0, REQUIRED_OBSERVATIONS - len(node.observations)),
                "latest_timestamp_utc": latest.timestamp_utc.isoformat().replace("+00:00", "Z"),
                "latest_prediction": node.latest_prediction,
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok" if self.is_loaded else "degraded",
                "model_loaded": self.is_loaded,
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "tracked_nodes": len(self.histories),
                "load_error": self.load_error,
            }

    def info(self) -> dict[str, Any]:
        return {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "algorithm": "scikit-learn IsolationForest",
            "score_definition": "anomaly_score = -model.score_samples(X); larger means more anomalous",
            "threshold": self.threshold,
            "classification_rule": "anomaly_score >= threshold",
            "feature_count": len(MODEL_FEATURES),
            "features_in_order": MODEL_FEATURES,
            "required_history": "61 consecutive one-minute observations per node (current + 60-minute lag)",
            "history_storage": "in-memory only; restart requires warm-up or historical backfill",
        }
