"""Planar geometry, homography, rectification, and ellipse scale utilities."""

from medidor.geometry.homography import (
    HomographyResult,
    compute_rectangle_homography,
    estimate_circle_scale_mm_per_px,
    image_points_to_world_mm,
    measure_distance_mm,
    rectify_image,
)

__all__ = [
    "HomographyResult",
    "compute_rectangle_homography",
    "estimate_circle_scale_mm_per_px",
    "image_points_to_world_mm",
    "measure_distance_mm",
    "rectify_image",
]
