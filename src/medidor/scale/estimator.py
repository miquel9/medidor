"""Scale estimation and basic uncertainty propagation."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from medidor.catalog.models import Reference, Shape
from medidor.detection.models import Detection
from medidor.geometry.homography import (
    compute_rectangle_homography,
    estimate_circle_scale_mm_per_px,
)


class ScaleEstimate(BaseModel):
    """Estimated scale in ``mm/px`` with propagated 1-sigma uncertainty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mm_per_px: float = Field(gt=0.0)
    uncertainty_mm_per_px: float = Field(ge=0.0)
    reference_id: str
    tilt_deg: float = 0.0


def estimate_scale_from_detection(
    detection: Detection,
    reference: Reference,
    *,
    corner_sigma_px: float = 0.5,
) -> ScaleEstimate:
    """Estimate ``mm/px`` scale and uncertainty from a detected catalog reference."""
    dims = reference.dimensions_mm

    if reference.shape == Shape.RECTANGLE:
        if detection.corners is None or len(detection.corners) != 4:
            raise ValueError("Rectangle detection must provide 4 corners")
        if dims.width is None or dims.height is None:
            raise ValueError("Rectangle reference must define width and height")

        hom = compute_rectangle_homography(
            detection.corners,
            dims.width,
            dims.height,
        )
        mm_per_px = 1.0 / hom.px_per_mm
        major_mm = max(dims.width, dims.height)
        major_px = major_mm / mm_per_px

        rel_ref = reference.tolerance_mm / major_mm
        rel_px = (math.sqrt(2.0) * corner_sigma_px) / max(major_px, 1.0)
        rel_unc = math.hypot(rel_ref, rel_px)
        return ScaleEstimate(
            mm_per_px=mm_per_px,
            uncertainty_mm_per_px=mm_per_px * rel_unc,
            reference_id=reference.id,
        )

    if reference.shape == Shape.CIRCLE:
        if detection.axes is None:
            raise ValueError("Circle detection must provide ellipse axes")
        if dims.diameter is None:
            raise ValueError("Circle reference must define diameter")

        mm_per_px, tilt_deg = estimate_circle_scale_mm_per_px(
            detection.axes,
            dims.diameter,
        )
        major_px = float(np.max(detection.axes))
        rel_ref = reference.tolerance_mm / dims.diameter
        rel_px = (math.sqrt(2.0) * corner_sigma_px) / max(major_px, 1.0)
        rel_unc = math.hypot(rel_ref, rel_px)
        return ScaleEstimate(
            mm_per_px=mm_per_px,
            uncertainty_mm_per_px=mm_per_px * rel_unc,
            reference_id=reference.id,
            tilt_deg=tilt_deg,
        )

    raise ValueError(f"Unsupported reference shape for planar scale: {reference.shape.value}")
