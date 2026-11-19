from __future__ import annotations

import logging
import os
from collections import deque
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn

from app.schemas import Observation

logger = logging.getLogger(__name__)

LOOKBACK = 60
HORIZONS = [1, 15, 30, 60]

EXPECTED_NODES = {
    "compute001",
    "compute002",
    "compute003",
    "headnode",
}

EXPECTED_FEATURES = [
    "cpu_utilisation_pct_mean",
    "memory_used_pct_mean",
    "network_rx_mib_s_mean",
    "network_tx_mib_s_mean",
    "disk_read_mib_s_mean",
    "disk_write_mib_s_mean",
    "node_load1_per_core_mean",
    "iowait_pct_mean",
]


class ResidualLSTMForecaster(nn.Module):
    """Architecture used to train the LSTM V8 model bundles."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        n_horizons: int,
        dropout: float,
    ):
        super().__init__()

        self.n_horizons = n_horizons
        self.n_features = n_features

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.delta_head = nn.Sequential(
            nn.Linear(hidden_size + n_features, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_horizons * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clamped = torch.clamp(x, -15, 15)

        out, _ = self.lstm(x_clamped)
        last_hidden = out[:, -1, :]
        last_obs = x[:, -1, :]

        combined = torch.cat([last_hidden, last_obs], dim=-1)

        delta = self.delta_head(combined).view(
            -1,
            self.n_horizons,
            self.n_features,
        )

        return last_obs.unsqueeze(1) + delta


class LSTMNodeModel:
    """Loaded model and training metadata for one cluster node."""

    def __init__(self, bundle: dict[str, Any]):
        self.node_id = bundle["node_id"]
        self.features = list(bundle["feature_columns"])
        self.lookback = int(bundle["lookback"])
        self.horizons = list(bundle["horizons"])

        self.scaler = bundle["scaler"]
        self.res_mean = np.asarray(bundle["res_mean"], dtype=np.float64)
        self.res_std = np.asarray(bundle["res_std"], dtype=np.float64)

        self.warn_threshold = float(bundle["warn_threshold"])
        self.residual_z_threshold = float(
            bundle["residual_z_threshold"]
        )

        n_features = len(self.features)

        if self.features != EXPECTED_FEATURES:
            raise ValueError(
                f"{self.node_id}: unexpected feature order: {self.features}"
            )

        if self.lookback != LOOKBACK:
            raise ValueError(f"{self.node_id}: expected lookback 60")

        if self.horizons != HORIZONS:
            raise ValueError(
                f"{self.node_id}: unexpected horizons {self.horizons}"
            )

        if self.scaler.n_features_in_ != n_features:
            raise ValueError(
                f"{self.node_id}: scaler feature count mismatch"
            )

        if self.res_mean.shape != (n_features,):
            raise ValueError(
                f"{self.node_id}: residual mean shape mismatch"
            )

        if self.res_std.shape != (n_features,):
            raise ValueError(
                f"{self.node_id}: residual standard deviation shape mismatch"
            )

        if (
            not np.isfinite(self.res_mean).all()
            or not np.isfinite(self.res_std).all()
            or np.any(self.res_std <= 0)
            or not np.isfinite(self.warn_threshold)
        ):
            raise ValueError(
                f"{self.node_id}: invalid residual statistics or threshold"
            )

        self.model = ResidualLSTMForecaster(
            n_features=n_features,
            hidden_size=int(bundle["hidden_size"]),
            num_layers=int(bundle["num_layers"]),
            n_horizons=len(self.horizons),
            dropout=float(bundle["dropout"]),
        )

        self.model.load_state_dict(bundle["state_dict"], strict=True)
        self.model.cpu()
        self.model.eval()

    def predict(self, raw_sequence: np.ndarray) -> dict[str, np.ndarray]:
        """Forecast all four horizons from the latest 60 observations."""

        scaled = self.scaler.transform(raw_sequence)

        x = torch.tensor(
            scaled,
            dtype=torch.float32,
        ).unsqueeze(0)

        with torch.inference_mode():
            prediction = self.model(x).squeeze(0).cpu().numpy()

        if prediction.shape != (len(self.horizons), len(self.features)):
            raise ValueError(
                f"{self.node_id}: unexpected prediction shape "
                f"{prediction.shape}"
            )

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{self.node_id}: model returned non-finite predictions"
            )

        prediction_raw = self.scaler.inverse_transform(prediction)

        return {
            "prediction_scaled": prediction.astype(np.float64),
            "prediction_raw": prediction_raw.astype(np.float64),
            "last_observation_scaled": scaled[-1].astype(np.float64),
        }

    def score_warning(
        self,
        pending: dict[str, Any],
        actual_raw: np.ndarray,
        evaluated_at: Any,
    ) -> dict[str, Any]:
        """
        Score the previous forecast after its one-minute actual value arrives.

        This follows the training calculation:
          warning = 0.45 * 60-minute stress
                   + 0.35 * residual Z
                   + 0.20 * positive forecast drift
        """

        actual_scaled = self.scaler.transform(
            actual_raw.reshape(1, -1)
        )[0]

        predicted_scaled = pending["prediction_scaled"]
        predicted_raw = pending["prediction_raw"]

        # Residual against the previous forecast's one-minute prediction.
        absolute_residual = np.abs(
            actual_scaled - predicted_scaled[0]
        )

        residual_z = float(
            np.max(
                (absolute_residual - self.res_mean)
                / (self.res_std + 1e-6)
            )
        )

        # Resource stress in the previous forecast's 60-minute horizon.
        forecast_60m = predicted_raw[3]

        feature_index = {
            name: index
            for index, name in enumerate(self.features)
        }

        stress_values = [
            np.clip(
                forecast_60m[feature_index["cpu_utilisation_pct_mean"]]
                / 90.0,
                0.0,
                2.0,
            ),
            np.clip(
                forecast_60m[feature_index["memory_used_pct_mean"]]
                / 85.0,
                0.0,
                2.0,
            ),
            np.clip(
                forecast_60m[feature_index["node_load1_per_core_mean"]]
                / 1.0,
                0.0,
                2.0,
            ),
            np.clip(
                forecast_60m[feature_index["iowait_pct_mean"]]
                / 20.0,
                0.0,
                2.0,
            ),
        ]

        stress_60m = float(max(stress_values))

        # Positive movement between current input and 60-minute forecast.
        drift = (
            predicted_scaled[3]
            - pending["last_observation_scaled"]
        )
        drift_z = float(max(0.0, float(np.max(drift))))

        warning_score = float(
            0.45 * stress_60m
            + 0.35 * residual_z
            + 0.20 * drift_z
        )

        return {
            "status": "scored",
            "forecast_origin_timestamp_utc": (
                pending["timestamp_utc"].isoformat()
            ),
            "evaluated_at_timestamp_utc": evaluated_at.isoformat(),
            "warning_score": warning_score,
            "warning_threshold": self.warn_threshold,
            "is_warning": warning_score >= self.warn_threshold,
            "components": {
                "stress_60m": stress_60m,
                "residual_z": residual_z,
                "residual_z_threshold": self.residual_z_threshold,
                "residual_z_exceeded": (
                    residual_z >= self.residual_z_threshold
                ),
                "drift_z": drift_z,
            },
        }


class LSTMv8Service:
    """In-memory, per-node LSTM V8 inference service."""

    def __init__(self):
        self.model_dir = Path(
            os.getenv(
                "LSTM_V8_MODEL_DIR",
                str(
                    Path.home()
                    / "v6-model-api"
                    / "models"
                    / "lstm_v8"
                ),
            )
        )

        torch.set_num_threads(
            max(1, int(os.getenv("LSTM_V8_TORCH_THREADS", "1")))
        )

        self.models: dict[str, LSTMNodeModel] = {}
        self.histories: dict[str, deque] = {}
        self.last_timestamps: dict[str, Any] = {}
        self.pending_forecasts: dict[str, dict[str, Any]] = {}
        self.latest_forecasts: dict[str, dict[str, Any]] = {}
        self.latest_warnings: dict[str, dict[str, Any]] = {}

        self.is_loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        """Load and validate all four node-specific model bundles."""

        self.models.clear()
        self.histories.clear()
        self.last_timestamps.clear()
        self.pending_forecasts.clear()
        self.latest_forecasts.clear()
        self.latest_warnings.clear()
        self.is_loaded = False
        self.load_error = None

        try:
            paths = sorted(self.model_dir.glob("lstm_v8_*.joblib"))

            if not paths:
                raise FileNotFoundError(
                    f"No LSTM V8 bundles found in {self.model_dir}"
                )

            for path in paths:
                bundle = joblib.load(path)
                model = LSTMNodeModel(bundle)

                if model.node_id in self.models:
                    raise ValueError(
                        f"Duplicate model for node {model.node_id}"
                    )

                self.models[model.node_id] = model
                self.histories[model.node_id] = deque(
                    maxlen=LOOKBACK
                )

            loaded_nodes = set(self.models)

            if loaded_nodes != EXPECTED_NODES:
                raise ValueError(
                    f"Expected nodes {sorted(EXPECTED_NODES)}, "
                    f"loaded {sorted(loaded_nodes)}"
                )

            self.is_loaded = True
            logger.info(
                "Loaded LSTM V8 models for nodes: %s",
                sorted(self.models),
            )

        except Exception as exc:
            self.models.clear()
            self.histories.clear()
            self.is_loaded = False
            self.load_error = str(exc)
            logger.exception("Failed to load LSTM V8 models")

    def health(self) -> dict[str, Any]:
        return {
            "service": "LSTM V8 Early Warning API",
            "loaded": self.is_loaded,
            "model_count": len(self.models),
            "nodes": sorted(self.models),
            "error": self.load_error,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model_name": "ResidualLSTMForecaster",
            "model_version": "lstm_v8_early_warning",
            "lookback_minutes": LOOKBACK,
            "forecast_horizons_minutes": HORIZONS,
            "features": EXPECTED_FEATURES,
            "device": "cpu",
            "nodes": {
                node_id: {
                    "warning_threshold": model.warn_threshold,
                    "residual_z_threshold": model.residual_z_threshold,
                }
                for node_id, model in self.models.items()
            },
        }

    def ingest(self, observation: Observation) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("LSTM V8 models are not loaded")

        node_id = observation.node_id

        if node_id not in self.models:
            raise ValueError(f"No LSTM V8 model configured for {node_id}")

        model = self.models[node_id]
        timestamp = observation.timestamp_utc
        history = self.histories[node_id]

        previous_timestamp = self.last_timestamps.get(node_id)
        history_reset = False

        if previous_timestamp is not None:
            if timestamp == previous_timestamp:
                return {
                    "node_id": node_id,
                    "timestamp_utc": timestamp.isoformat(),
                    "status": "duplicate",
                    "history_count": len(history),
                    "required_observations": LOOKBACK,
                    "warmup_remaining": max(0, LOOKBACK - len(history)),
                    "message": "This timestamp was already received.",
                }

            if timestamp < previous_timestamp:
                raise ValueError(
                    f"Out-of-order observation for {node_id}: "
                    f"{timestamp.isoformat()} is before "
                    f"{previous_timestamp.isoformat()}"
                )

            if timestamp - previous_timestamp != timedelta(minutes=1):
                # A gap invalidates the previous pending forecast and sequence.
                history.clear()
                self.pending_forecasts.pop(node_id, None)
                self.latest_forecasts.pop(node_id, None)
                history_reset = True

        metrics = observation.metrics.model_dump()

        raw_values = np.asarray(
            [metrics[name] for name in model.features],
            dtype=np.float64,
        )

        if not np.isfinite(raw_values).all():
            raise ValueError("Telemetry contains non-finite feature values")

        # The newly arrived observation validates the previous forecast.
        warning = None
        pending = self.pending_forecasts.pop(node_id, None)

        if pending is not None and not history_reset:
            warning = model.score_warning(
                pending=pending,
                actual_raw=raw_values,
                evaluated_at=timestamp,
            )
            self.latest_warnings[node_id] = warning

        history.append((timestamp, raw_values))
        self.last_timestamps[node_id] = timestamp

        forecast = None

        if len(history) == LOOKBACK:
            sequence = np.vstack(
                [row[1] for row in history]
            )

            prediction = model.predict(sequence)

            pending_forecast = {
                "timestamp_utc": timestamp,
                **prediction,
            }

            self.pending_forecasts[node_id] = pending_forecast

            forecast = []

            for horizon_index, horizon in enumerate(HORIZONS):
                target_timestamp = timestamp + timedelta(
                    minutes=horizon
                )

                predicted_metrics = {
                    name: float(
                        prediction["prediction_raw"][
                            horizon_index, feature_index
                        ]
                    )
                    for feature_index, name in enumerate(model.features)
                }

                forecast.append({
                    "horizon_minutes": horizon,
                    "target_timestamp_utc": target_timestamp.isoformat(),
                    "predicted_metrics": predicted_metrics,
                })

        if forecast is not None:
            self.latest_forecasts[node_id] = {
                "generated_at_utc": timestamp.isoformat(),
                "horizons": forecast,
            }

        history_count = len(history)
        warming_remaining = max(0, LOOKBACK - history_count)

        if forecast is None:
            status = "warming_up"
            message = (
                f"Collecting consecutive observations: "
                f"{history_count}/{LOOKBACK}."
            )
        else:
            status = "forecast_ready"
            message = "Four-horizon forecast generated."

        if history_reset:
            message += " A timestamp gap reset this node's history."

        return {
            "node_id": node_id,
            "timestamp_utc": timestamp.isoformat(),
            "status": status,
            "message": message,
            "history_count": history_count,
            "required_observations": LOOKBACK,
            "warmup_remaining": warming_remaining,
            "history_reset": history_reset,
            "model_name": "ResidualLSTMForecaster",
            "model_version": "lstm_v8_early_warning",
            "forecast": forecast,
            "warning": warning,
        }

    def ingest_batch(
        self,
        observations: list[Observation],
    ) -> list[dict[str, Any]]:
        # Preserve chronological order independently for each node.
        ordered = sorted(
            observations,
            key=lambda item: (item.node_id, item.timestamp_utc),
        )

        return [self.ingest(item) for item in ordered]

    def dashboard_state(self) -> dict[str, Any]:
        """Return the latest read-only state for all configured nodes."""
        if not self.is_loaded:
            raise RuntimeError("LSTM V8 models are not loaded")

        return {
            "service": "HPC LSTM V8 Early Warning API",
            "model_version": "lstm_v8_early_warning",
            "lookback_minutes": LOOKBACK,
            "forecast_horizons_minutes": HORIZONS,
            "nodes": {
                node_id: {
                    **self.node_status(node_id),
                    "latest_forecast": self.latest_forecasts.get(node_id),
                    "latest_warning": self.latest_warnings.get(node_id),
                }
                for node_id in sorted(self.models)
            },
        }

    def node_status(self, node_id: str) -> dict[str, Any]:
        if node_id not in self.models:
            raise ValueError(f"No LSTM V8 model configured for {node_id}")

        history_count = len(self.histories[node_id])

        return {
            "node_id": node_id,
            "history_count": history_count,
            "required_observations": LOOKBACK,
            "warmup_remaining": max(0, LOOKBACK - history_count),
            "last_timestamp_utc": (
                self.last_timestamps[node_id].isoformat()
                if node_id in self.last_timestamps
                else None
            ),
            "forecast_pending_validation": (
                node_id in self.pending_forecasts
            ),
            "warning_threshold": self.models[node_id].warn_threshold,
        }
