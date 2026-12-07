"""Reference object detection (classical and ML)."""

from medidor.detection.classical import (
    detect_circles,
    detect_from_catalog,
    detect_from_catalog_preprocessed,
    detect_rectangles,
    draw_detections,
    order_quad_points,
    refine_corners_subpixel,
)
from medidor.detection.models import Detection
from medidor.detection.preprocess import PreprocessConfig, preprocess_for_edges

__all__ = [
    "Detection",
    "PreprocessConfig",
    "detect_circles",
    "detect_from_catalog",
    "detect_from_catalog_preprocessed",
    "detect_rectangles",
    "draw_detections",
    "order_quad_points",
    "preprocess_for_edges",
    "refine_corners_subpixel",
]
