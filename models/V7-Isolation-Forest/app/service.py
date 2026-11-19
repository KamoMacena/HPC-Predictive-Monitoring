import logging
import math
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.exceptions import InconsistentVersionWarning

from app.config import (
    MODEL_PATH,
    EXPECTED_SKLEARN_VERSION,
    MODEL_VERSION,
)

logger = logging.getLogger(__name__)


class V7ModelService:

    def __init__(self):
        self.model = None
        self.features = []
        self.thresholds = {}
        self.medians = {}
        self.bundle = None
        self.load_error = None

    @property
    def is_loaded(self):
        return self.model is not None

    def load(self):
        try:
            if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
                raise RuntimeError(
                    f"Expected scikit-learn {EXPECTED_SKLEARN_VERSION}; "
                    f"found {sklearn.__version__}"
                )

            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                bundle = joblib.load(MODEL_PATH)

            if bundle.get("model_version") != MODEL_VERSION:
                raise ValueError("Unexpected V7 model version")

            model = bundle["model"]
            features = list(bundle["feature_columns"])
            medians = bundle["imputation_medians"]
            thresholds = {
                str(k): float(v)
                for k, v in bundle["node_thresholds"].items()
            }

            if len(features) != 28:
                raise ValueError(
                    f"Expected 28 features, received {len(features)}"
                )

            if len(set(features)) != len(features):
                raise ValueError("Duplicate model feature names")

            if model.n_features_in_ != len(features):
                raise ValueError("Model feature count mismatch")

            model_features = list(
                getattr(model, "feature_names_in_", [])
            )
            if model_features and model_features != features:
                raise ValueError("Model feature order mismatch")

            if set(medians) != set(features):
                raise ValueError("Imputation feature mapping mismatch")

            if not thresholds:
                raise ValueError("No node thresholds found")

            if not all(math.isfinite(v) for v in thresholds.values()):
                raise ValueError("Non-finite node threshold")

            # Smoke test using the saved training medians.
            sample = pd.DataFrame(
                [[float(medians[name]) for name in features]],
                columns=features,
            )
            score = float(-model.score_samples(sample)[0])

            if not math.isfinite(score):
                raise ValueError("Model smoke test returned invalid score")

            self.model = model
            self.features = features
            self.medians = medians
            self.thresholds = thresholds
            self.bundle = bundle
            self.load_error = None

            logger.info(
                "Loaded V7 model: %d features, %d node thresholds",
                len(features),
                len(thresholds),
            )

        except Exception as exc:
            self.model = None
            self.load_error = str(exc)
            logger.exception("V7 model loading failed")
            raise

    def score(self, observation):

        if not self.is_loaded:
            raise RuntimeError("V7 model is not loaded")

        node = observation.node_id

        if node not in self.thresholds:
            raise ValueError(f"Unknown node: {node}")

        supplied = observation.features
        expected = set(self.features)
        actual = set(supplied)

        missing = sorted(expected - actual)
        extra = sorted(actual - expected)

        if missing or extra:
            raise ValueError(
                f"Feature mismatch. Missing={missing}; extra={extra}"
            )

        values = [float(supplied[name]) for name in self.features]

        if not np.isfinite(values).all():
            raise ValueError("Feature values must all be finite")

        frame = pd.DataFrame([values], columns=self.features)

        # Higher score means more anomalous.
        anomaly_score = float(-self.model.score_samples(frame)[0])
        threshold = self.thresholds[node]
        is_anomaly = anomaly_score >= threshold

        return {
            "node_id": node,
            "timestamp_utc": observation.timestamp_utc.isoformat(),
            "status": "scored",
            "model_version": MODEL_VERSION,
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            "is_anomaly": bool(is_anomaly),
            "classification": (
                "anomaly" if is_anomaly else "normal"
            ),
            "feature_count": len(self.features),
        }

    def info(self):
        return {
            "loaded": self.is_loaded,
            "model_version": MODEL_VERSION,
            "sklearn_version": sklearn.__version__,
            "feature_count": len(self.features),
            "feature_columns": self.features,
            "node_thresholds": self.thresholds,
            "score_direction": "higher_is_more_anomalous",
        }
