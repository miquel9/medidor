"""Image preprocessing utilities for classical reference detection."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field


class PreprocessConfig(BaseModel):
    """Configuration for classical edge and illumination preprocessing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_dimension: int | None = Field(default=1600, gt=0)
    use_bilateral: bool = True
    bilateral_d: int = Field(default=7, ge=1)
    bilateral_sigma: float = Field(default=60.0, gt=0.0)
    clahe_clip_limit: float = Field(default=1.5, gt=0.0)
    clahe_tile_size: tuple[int, int] = (8, 8)
    blur_ksize: int = Field(default=5, ge=1)
    canny_low: int = Field(default=55, ge=0)
    canny_high: int = Field(default=165, ge=1)
    morph_close_ksize: int = Field(default=3, ge=1)


def preprocess_for_edges(
    image_bgr: NDArray[np.uint8],
    config: PreprocessConfig | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
    """Convert a BGR (or already grayscale) image to normalized grayscale and closed edges.

    Grayscale input is accepted directly so live camera frames can pass the
    luminance (Y) plane of a YUV420 frame without a colour conversion.

    Optionally downscales large images so detection runs in bounded time,
    returning ``scale_to_original`` to map detected coordinates back to the
    original pixel space. Uses bilateral filtering by default to suppress
    surface texture while preserving sharp object boundaries.

    Returns:
        Tuple of ``(gray_normalized, edges, scale_to_original)``.
    """
    cfg = config or PreprocessConfig()
    height, width = image_bgr.shape[:2]

    scale_to_original = 1.0
    work_bgr = image_bgr
    if cfg.max_dimension is not None and max(height, width) > cfg.max_dimension:
        ratio = cfg.max_dimension / float(max(height, width))
        new_w = max(1, int(round(width * ratio)))
        new_h = max(1, int(round(height * ratio)))
        work_bgr = np.asarray(
            cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
        scale_to_original = float(width) / float(new_w)

    gray = work_bgr if work_bgr.ndim == 2 else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=cfg.clahe_tile_size,
    )
    gray_norm = np.asarray(clahe.apply(gray), dtype=np.uint8)

    if cfg.use_bilateral:
        smoothed = cv2.bilateralFilter(
            gray_norm,
            cfg.bilateral_d,
            cfg.bilateral_sigma,
            cfg.bilateral_sigma,
        )
    else:
        ksize = cfg.blur_ksize if cfg.blur_ksize % 2 == 1 else cfg.blur_ksize + 1
        smoothed = cv2.GaussianBlur(gray_norm, (ksize, ksize), 0)

    edges = cv2.Canny(smoothed, cfg.canny_low, cfg.canny_high)

    if cfg.morph_close_ksize > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (cfg.morph_close_ksize, cfg.morph_close_ksize),
        )
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return gray_norm, np.asarray(edges, dtype=np.uint8), scale_to_original
