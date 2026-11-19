from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RawMetrics(BaseModel):
    """One-minute aggregate using the existing V6 collector payload."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    cpu_utilisation_pct_mean: float = Field(ge=0, le=100)
    iowait_pct_mean: float = Field(ge=0, le=100)
    memory_used_pct_mean: float = Field(ge=0, le=100)
    memory_free_pct_mean: float = Field(ge=0, le=100)
    network_rx_mib_s_mean: float = Field(ge=0)
    network_tx_mib_s_mean: float = Field(ge=0)
    tcp_retrans_per_s_mean: float = Field(ge=0)
    disk_read_mib_s_mean: float = Field(ge=0)
    disk_write_mib_s_mean: float = Field(ge=0)
    disk_io_time_pct_sum_mean: float = Field(ge=0)
    disk_io_now_mean: float = Field(ge=0)
    node_load1_per_core_mean: float = Field(ge=0)
    node_load5_per_core_mean: float = Field(ge=0)
    node_load15_per_core_mean: float = Field(ge=0)
    node_procs_running_mean: float = Field(ge=0)
    node_procs_blocked_mean: float = Field(ge=0)
    root_filesystem_used_pct_mean: float = Field(ge=0, le=100)


class Observation(BaseModel):
    """One complete, one-minute observation for a cluster node."""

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
            raise ValueError("timestamp_utc must include a timezone")

        value = value.astimezone(timezone.utc)

        if value.second != 0 or value.microsecond != 0:
            raise ValueError(
                "timestamp_utc must be aligned to an exact minute"
            )

        return value


class ObservationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: list[Observation] = Field(
        min_length=1,
        max_length=5000,
    )
