"""Classical segmentation of the objects to be measured (no ML)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field


class Segment(BaseModel):
    """An object outline in original image pixel coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contour_px: tuple[tuple[float, float], ...]
    area_px: float = Field(ge=0.0)
    touches_border: bool = False

    def contour_ndarray(self) -> NDArray[np.float64]:
        """Return the outline as an ``(N, 2)`` float64 array."""
        return np.asarray(self.contour_px, dtype=np.float64).reshape(-1, 2)


def _to_segment(
    contour_work: NDArray[np.int32],
    scale: float,
    work_shape: tuple[int, int],
    border_margin: int = 2,
) -> Segment:
    x, y, w, h = cv2.boundingRect(contour_work)
    height, width = work_shape
    touches = (
        x <= border_margin
        or y <= border_margin
        or x + w >= width - border_margin
        or y + h >= height - border_margin
    )
    pts = contour_work.reshape(-1, 2).astype(np.float64) * scale
    return Segment(
        contour_px=tuple((float(px), float(py)) for px, py in pts),
        area_px=float(cv2.contourArea(contour_work)) * scale * scale,
        touches_border=bool(touches),
    )


def _centroid_inside(contour: NDArray[np.int32], polygons: Sequence[NDArray[np.float32]]) -> bool:
    if not polygons:
        return False
    m = cv2.moments(contour)
    if abs(m["m00"]) < 1e-9:
        return False
    centroid = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
    return any(cv2.pointPolygonTest(poly, centroid, False) >= 0 for poly in polygons)


def segment_objects(
    edges: NDArray[np.uint8],
    scale: float,
    *,
    exclude_polygons_px: Sequence[ArrayLike] = (),
    exclude_margin_px: float = 6.0,
    close_ksize: int = 7,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.85,
    drop_border_touching: bool = True,
    max_objects: int = 5,
) -> list[Segment]:
    """Find candidate objects as filled regions bounded by edges.

    Works on the edge map produced by
    :func:`medidor.detection.preprocess_for_edges` (downscaled "work"
    resolution), so a frame is preprocessed only once for both reference
    detection and object segmentation.

    Args:
        edges: Binary edge map at work resolution.
        scale: Factor mapping work coordinates to original image pixels.
        exclude_polygons_px: Regions (original pixels) to remove, e.g. the
            reference object, so it is not measured as an object.
        exclude_margin_px: Extra margin (original pixels) removed around each
            excluded polygon.
        close_ksize: Morphological closing kernel to bridge small edge gaps.
        min_area_ratio: Minimum object area as a fraction of the image.
        max_area_ratio: Maximum object area as a fraction of the image.
        drop_border_touching: Discard regions clipped by the image border
            (usually background, and impossible to measure completely).
        max_objects: Maximum number of objects returned (largest first).
    """
    work_h, work_w = edges.shape[:2]
    img_area = float(work_h * work_w)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    margin_work = max(1, int(round(exclude_margin_px / scale)))
    excluded_work: list[NDArray[np.float32]] = []
    for poly in exclude_polygons_px:
        pts = (np.asarray(poly, dtype=np.float64).reshape(-1, 2) / scale).round().astype(np.int32)
        excluded_work.append(pts.astype(np.float32).reshape(-1, 1, 2))
        cv2.fillPoly(filled, [pts], 0)
        cv2.polylines(filled, [pts], isClosed=True, color=0, thickness=2 * margin_work + 1)

    # Opening removes thin bridges left after carving out excluded regions.
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    # The filled region includes the edge pixels themselves, which inflates each
    # dimension by ~2 px. A 3x3 erosion removes that bias (measured on synthetic
    # rectangles at several sizes/angles: mean -0.2 px, std 0.3 px).
    filled = cv2.erode(filled, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    segments: list[Segment] = []
    for raw_cnt in contours:
        cnt = np.asarray(raw_cnt, dtype=np.int32)
        area = float(cv2.contourArea(cnt))
        if area < img_area * min_area_ratio or area > img_area * max_area_ratio:
            continue
        if _centroid_inside(cnt, excluded_work):
            # Leftovers of an excluded region (e.g. a coin rim just outside the
            # fitted reference outline) are not objects.
            continue
        seg = _to_segment(cnt, scale, (work_h, work_w))
        if drop_border_touching and seg.touches_border:
            continue
        segments.append(seg)

    segments.sort(key=lambda s: s.area_px, reverse=True)
    return segments[:max_objects]


def segment_grabcut(
    image_bgr: NDArray[np.uint8],
    roi_px: tuple[int, int, int, int],
    *,
    max_dimension: int = 800,
    iterations: int = 5,
) -> Segment | None:
    """Segment the main object inside a user-given box ``(x, y, w, h)`` with GrabCut.

    The ROI is cropped (with a margin) and downscaled to ``max_dimension`` so
    the cost is bounded regardless of the photo resolution.
    """
    if image_bgr.ndim == 2:
        image_bgr = np.asarray(cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    img_h, img_w = image_bgr.shape[:2]
    x, y, w, h = roi_px
    if w <= 2 or h <= 2:
        raise ValueError("ROI must be larger than 2x2 pixels")

    margin = int(round(0.1 * max(w, h))) + 2
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(img_w, x + w + margin), min(img_h, y + h + margin)
    crop = image_bgr[y0:y1, x0:x1]

    ratio = min(1.0, max_dimension / float(max(crop.shape[:2])))
    if ratio < 1.0:
        crop = np.asarray(
            cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )

    rect = (
        max(1, int(round((x - x0) * ratio))),
        max(1, int(round((y - y0) * ratio))),
        max(2, int(round(w * ratio))),
        max(2, int(round(h * ratio))),
    )
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(crop, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    pts = best.reshape(-1, 2).astype(np.float64) / ratio + np.array([x0, y0], dtype=np.float64)
    return Segment(
        contour_px=tuple((float(px), float(py)) for px, py in pts),
        area_px=float(cv2.contourArea(best)) / (ratio * ratio),
        touches_border=False,
    )
