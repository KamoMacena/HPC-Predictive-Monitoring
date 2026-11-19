from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FeatureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    timestamp_utc: datetime
    features: dict[str, float]

    @field_validator("node_id")
    @classmethod
    def validate_node(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("node_id cannot be empty")
        return value

    @field_validator("timestamp_utc")
    @classmethod
    def validate_timestamp(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp_utc must include a timezone")

        value = value.astimezone(timezone.utc)

        if value.second != 0 or value.microsecond != 0:
            raise ValueError("timestamp must be aligned to a minute")

        return value


class FeatureBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: list[FeatureRequest] = Field(
        min_length=1, max_length=1000
    )
