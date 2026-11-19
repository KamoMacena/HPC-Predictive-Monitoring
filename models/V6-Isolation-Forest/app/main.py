from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status

from app.config import API_KEY, MODEL_NAME
from app.model_service import V6ModelService
from app.schemas import Observation, ObservationBatch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
service = V6ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    if not service.is_loaded:
        logger.error("V6 API starting in degraded mode: %s", service.load_error)
    yield


app = FastAPI(
    title="HPC V6 Anomaly Detection API",
    version="1.0.0",
    description=(
        "Inference API for the V6 HPC Isolation Forest. Accepts one-minute "
        "per-node aggregates and performs the exact V6 feature engineering."
    ),
    lifespan=lifespan,
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    # Health/docs stay discoverable, but inference is closed until a key is configured.
    if not API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API_KEY is not configured on the model service",
        )
    if x_api_key is None or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key",
        )


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {"service": "HPC V6 Anomaly Detection API", "model": MODEL_NAME, "docs": "/docs"}


@app.get("/health", tags=["service"])
def health() -> dict[str, Any]:
    return service.health()


@app.get("/ready", tags=["service"])
def ready() -> dict[str, Any]:
    result = service.health()
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail=result)
    return result


@app.get("/model/info", tags=["model"])
def model_info() -> dict[str, Any]:
    return service.info()


@app.post("/observations", tags=["inference"], dependencies=[Depends(require_api_key)])
def submit_observation(observation: Observation) -> dict[str, Any]:
    try:
        return service.ingest(observation)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Observation processing failed")
        raise HTTPException(status_code=500, detail="Observation processing failed") from exc


@app.post("/observations/batch", tags=["inference"], dependencies=[Depends(require_api_key)])
def submit_observation_batch(batch: ObservationBatch) -> dict[str, Any]:
    try:
        results = service.ingest_batch(batch.observations)
        return {"count": len(results), "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch processing failed")
        raise HTTPException(status_code=500, detail="Batch processing failed") from exc


@app.get(
    "/nodes/{node_id}/status",
    tags=["inference"],
    dependencies=[Depends(require_api_key)],
)
def get_node_status(node_id: str) -> dict[str, Any]:
    return service.node_status(node_id)


@app.post("/model/reload", tags=["model"], dependencies=[Depends(require_api_key)])
def reload_model() -> dict[str, Any]:
    service.load()
    result = service.health()
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail=result)
    return result
