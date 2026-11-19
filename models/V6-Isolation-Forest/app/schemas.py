from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RawMetrics(BaseModel):
    """One-minute aggregated inputs used by the V6 training pipeline.

    Rates are MiB/s, percentages are percentage points, and process/load
    fields are node-exporter one-minute means.
    """

    model_config = ConfigDict(extra="forbid")

    cpu_utilisation_pct_mean: float = Field(ge=0, le=100)
    iowait_pct_mean: float = Field(ge=0, le=100)
    memory_used_pct_mean: float = Field(ge=0, le=100)
    memory_free_pct_mean: float = Field(ge=0, le=100)
    network_rx_mib_s_mean: float = Field(ge=0)
    network_tx_mib_s_mean: float = Field(ge=0)
    tcp_retrans_per_s_mean: float = Field(ge=0)
    disk_read_mib_s_mean: float = Field(ge=0)
    disk_write_mib_s_mean: float = Field(ge=0)
    # These three are clipped to the training caps during preprocessing.
    disk_io_time_pct_sum_mean: float = Field(ge=0)
    disk_io_now_mean: float = Field(ge=0)
    node_load1_per_core_mean: float = Field(ge=0)
    node_load5_per_core_mean: float = Field(ge=0)
    node_load15_per_core_mean: float = Field(ge=0)
    node_procs_running_mean: float = Field(ge=0)
    node_procs_blocked_mean: float = Field(ge=0)
    root_filesystem_used_pct_mean: float = Field(ge=0, le=100)


class Observation(BaseModel):
    """A complete, one-minute aggregate for a single node."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    timestamp_utc: datetime
    metrics: RawMetrics

    @field_validator("node_id")
    @classmethod
    def clean_node_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("node_id must not be blank")
        return value

    @field_validator("timestamp_utc")
    @classmethod
    def normalise_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp_utc must include a timezone, preferably Z/UTC")
        value = value.astimezone(timezone.utc)
        if value.second != 0 or value.microsecond != 0:
            raise ValueError("timestamp_utc must be aligned to an exact minute (seconds=0)")
        return value


class ObservationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observations: list[Observation] = Field(min_length=1, max_length=5000)


class PredictionResponse(BaseModel):
    node_id: str
    timestamp_utc: datetime
    status: Literal["warming_up", "scored", "duplicate", "model_unavailable"]
    message: str | None = None
    history_count: int
    required_observations: int
    warmup_remaining: int
    model_name: str = "IsolationForest-V6"
    model_version: str = "v6"
    anomaly_score: float | None = None
    threshold: float | None = None
    is_anomaly: bool | None = None
    classification: Literal["anomaly", "normal"] | None = None
    feature_count: int | None = None
