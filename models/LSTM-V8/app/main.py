from __future__ import annotations

import hmac
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status

from app.model_service import LSTMv8Service
from app.schemas import Observation, ObservationBatch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

service = LSTMv8Service()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting LSTM V8 Early Warning API")

    service.load()

    if not service.is_loaded:
        logger.error(
            "LSTM V8 API starting in degraded mode: %s",
            service.load_error,
        )

    yield

    logger.info("LSTM V8 API shutting down")


app = FastAPI(
    title="HPC LSTM V8 Early Warning API",
    version="1.0.0",
    description=(
        "CPU inference API for four node-specific LSTM V8 models. "
        "Uses 60 consecutive one-minute observations per node to "
        "forecast resource metrics at 1, 15, 30 and 60 minutes."
    ),
    lifespan=lifespan,
)


def require_api_key(
    x_api_key: str | None = Header(default=None),
) -> None:
    api_key = os.getenv("LSTM_V8_API_KEY", "")

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LSTM_V8_API_KEY is not configured",
        )

    if x_api_key is None or not hmac.compare_digest(x_api_key, api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key",
        )


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {
        "service": "HPC LSTM V8 Early Warning API",
        "model": "ResidualLSTMForecaster",
        "version": "lstm_v8_early_warning",
        "docs": "/docs",
    }


@app.get("/health", tags=["service"])
def health() -> dict[str, Any]:
    return service.health()


@app.get("/ready", tags=["service"])
def ready() -> dict[str, Any]:
    result = service.health()

    if not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=result,
        )

    return result


@app.get("/model/info", tags=["model"])
def model_info() -> dict[str, Any]:
    return service.info()


@app.post(
    "/observations",
    tags=["inference"],
    dependencies=[Depends(require_api_key)],
)
def submit_observation(observation: Observation) -> dict[str, Any]:
    try:
        return service.ingest(observation)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("LSTM V8 observation processing failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Observation processing failed",
        ) from exc


@app.post(
    "/observations/batch",
    tags=["inference"],
    dependencies=[Depends(require_api_key)],
)
def submit_observation_batch(
    batch: ObservationBatch,
) -> dict[str, Any]:
    try:
        results = service.ingest_batch(batch.observations)

        return {
            "count": len(results),
            "results": results,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("LSTM V8 batch processing failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch processing failed",
        ) from exc


@app.get(
    "/nodes/{node_id}/status",
    tags=["inference"],
    dependencies=[Depends(require_api_key)],
)
def get_node_status(node_id: str) -> dict[str, Any]:
    try:
        return service.node_status(node_id)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.get(
    "/dashboard/state",
    tags=["dashboard"],
    dependencies=[Depends(require_api_key)],
)
def get_dashboard_state() -> dict[str, Any]:
    try:
        return service.dashboard_state()

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Failed to retrieve LSTM V8 dashboard state")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dashboard state retrieval failed",
        ) from exc
