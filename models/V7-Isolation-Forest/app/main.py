import hmac
import logging
import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Depends

from app.config import API_KEY, MODEL_VERSION
from app.schemas import FeatureRequest, FeatureBatch
from app.service import V7ModelService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

service = V7ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="HPC V7 Isolation Forest API",
    version="7.0.0",
    description=(
        "Global Isolation Forest with node-specific anomaly thresholds."
    ),
    lifespan=lifespan,
)


def require_api_key(x_api_key: str | None = Header(default=None)):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="V7 API key is not configured",
        )

    if x_api_key is None or not hmac.compare_digest(
        x_api_key, API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
        )


@app.get("/")
def root():
    return {
        "service": "HPC V7 Isolation Forest API",
        "model": MODEL_VERSION,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "loaded": service.is_loaded,
        "model_version": MODEL_VERSION,
        "error": service.load_error,
    }


@app.get("/ready")
def ready():
    if not service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=service.load_error or "Model unavailable",
        )
    return {"ready": True, "model_version": MODEL_VERSION}


@app.get("/model/info")
def model_info():
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return service.info()


@app.post(
    "/score",
    dependencies=[Depends(require_api_key)],
)
def score(observation: FeatureRequest):
    try:
        return service.score(observation)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("V7 scoring failed")
        raise HTTPException(status_code=500, detail="Scoring failed") from exc


@app.post(
    "/score/batch",
    dependencies=[Depends(require_api_key)],
)
def score_batch(batch: FeatureBatch):
    try:
        results = [
            service.score(item)
            for item in batch.observations
        ]
        return {"count": len(results), "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("V7 batch scoring failed")
        raise HTTPException(status_code=500, detail="Batch scoring failed") from exc

@app.get(
    "/scores/latest",
    dependencies=[Depends(require_api_key)],
)
def latest_scores():
    """Return the latest stored V7 prediction for each cluster node."""
    db_path = "/home/ubuntu/v7-iforest-api/logs/v7_live_scores.sqlite3"
    connection = None

    try:
        connection = sqlite3.connect(
            f"file:{db_path}?mode=ro",
            uri=True,
            timeout=5,
        )
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                node_id,
                timestamp_utc,
                status,
                model_version,
                anomaly_score,
                threshold,
                is_anomaly,
                classification,
                feature_count
            FROM score_history
            WHERE (node_id, timestamp_utc) IN (
                SELECT node_id, MAX(timestamp_utc)
                FROM score_history
                GROUP BY node_id
            )
            ORDER BY node_id
        """).fetchall()

        nodes = [dict(row) for row in rows]

        return {
            "model_version": MODEL_VERSION,
            "feature_count": 28,
            "generated_at_utc": max(
                (row["timestamp_utc"] for row in nodes),
                default=None,
            ),
            "nodes": nodes,
        }

    except sqlite3.Error as exc:
        logger.exception("Unable to read V7 prediction history")
        raise HTTPException(
            status_code=503,
            detail="V7 prediction history is temporarily unavailable",
        ) from exc

    finally:
        if connection is not None:
            connection.close()

