"""Data models for reference object detections."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from medidor.catalog.models import Shape


class Detection(BaseModel):
    """A detected candidate reference object in image pixel coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    shape: Shape
    confidence: float = Field(ge=0.0, le=1.0)
    area_px: float = Field(gt=0.0)
    aspect_ratio: float = Field(gt=0.0)
    reference_id: str | None = None
    corners: tuple[tuple[float, float], ...] | None = None
    center: tuple[float, float] | None = None
    axes: tuple[float, float] | None = None
    angle_deg: float = 0.0
    notes: str | None = None
