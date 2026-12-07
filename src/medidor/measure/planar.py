"""Measurement of flat objects lying on the same plane as the reference."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from medidor.measure.models import COVERAGE_FACTOR, ObjectMeasurement, Quantity


def _project(
    points_px: NDArray[np.float64], h_img_to_world: NDArray[np.float64]
) -> NDArray[np.float64]:
    out = cv2.perspectiveTransform(points_px.reshape(1, -1, 2), h_img_to_world)
    return np.asarray(out.reshape(-1, 2), dtype=np.float64)


def _robust_box(
    world: NDArray[np.float64], band_mm: float
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """``minAreaRect`` whose sides sit on the *median* of the outermost points.

    The plain minimum-area rectangle is set by the single most extreme point
    of each side, so edge noise always inflates it. Here, with the orientation
    of the minimum rectangle, each side is placed at the median of the points
    lying within ``band_mm`` of the extreme (taken at the 2 % / 98 %
    percentile, robust to a few stray points): a straight side is located with
    all its points (noise averages out), while a curved object loses at most
    ``band_mm / 2`` plus a negligible percentile cut.
    """
    (cx, cy), (w, h), angle = cv2.minAreaRect(world.astype(np.float32))
    t = math.radians(angle)
    axis_a = np.array([math.cos(t), math.sin(t)])
    axis_b = np.array([-math.sin(t), math.cos(t)])
    rel = world - np.array([cx, cy])
    extents: list[tuple[float, float]] = []
    for axis in (axis_a, axis_b):
        proj = rel @ axis
        # Extremes from the 2nd/98th percentiles: a handful of stray outline points
        # (a speck of shadow, a burr) must not decide where a side is.
        lo_raw, hi_raw = (float(v) for v in np.percentile(proj, [2.0, 98.0]))
        lo = float(np.median(proj[proj <= lo_raw + band_mm]))
        hi = float(np.median(proj[proj >= hi_raw - band_mm]))
        extents.append((lo, hi))
    (a0, a1), (b0, b1) = extents
    center = np.array([cx, cy]) + axis_a * (a0 + a1) / 2.0 + axis_b * (b0 + b1) / 2.0
    return (float(center[0]), float(center[1])), (a1 - a0, b1 - b0), float(angle)


def measure_contour(
    contour_px: ArrayLike,
    h_img_to_world: ArrayLike,
    *,
    scale_rel_uncertainty: float,
    edge_sigma_px: float = 1.0,
    touches_border: bool = False,
    side_band_px: float = 0.5,
) -> ObjectMeasurement:
    """Measure the oriented length/width of an image contour on the world plane.

    The contour is projected onto the reference plane with ``h_img_to_world``
    (pixels → mm) and its minimum-area rectangle is taken *there*, so
    perspective does not distort the result as long as the object is flat and
    lies on the same plane as the reference.

    Uncertainty (1σ, then expanded with ``k = 2``) combines in quadrature:

    - the scale uncertainty of the reference (relative, applied to the value), and
    - edge localisation: two edges, each with ``edge_sigma_px`` pixels of error,
      converted to mm with the local scale along that side.

    Args:
        contour_px: ``(N, 2)`` object outline in image pixels.
        h_img_to_world: 3x3 homography from image pixels to plane millimetres.
        scale_rel_uncertainty: 1σ relative uncertainty of the scale estimate.
        edge_sigma_px: 1σ localisation error of an object edge in pixels.
        touches_border: whether the outline is clipped by the image border.
        side_band_px: Width (image pixels) of the band of outermost points used
            to place each side robustly (see :func:`_robust_box`).
    """
    pts = np.asarray(contour_px, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("contour needs at least 3 points")
    h = np.asarray(h_img_to_world, dtype=np.float64).reshape(3, 3)

    world = _project(pts, h)
    area_px = float(cv2.contourArea(pts.astype(np.float32)))
    area_mm = float(cv2.contourArea(world.astype(np.float32)))
    mm_per_px = math.sqrt(area_mm / area_px) if area_px > 1e-9 else 0.0
    (cx, cy), (w_mm, h_mm), angle = _robust_box(world, side_band_px * mm_per_px)
    box_world = np.asarray(cv2.boxPoints(((cx, cy), (w_mm, h_mm), angle)), dtype=np.float64)
    box_px = _project(box_world, np.linalg.inv(h))
    center_px = _project(np.array([[cx, cy]], dtype=np.float64), np.linalg.inv(h))[0]

    # Side lengths in pixels of the projected box, to get the local mm/px per side.
    side_a_px = float(np.linalg.norm(box_px[1] - box_px[0]))
    side_b_px = float(np.linalg.norm(box_px[2] - box_px[1]))
    side_a_mm = float(np.linalg.norm(box_world[1] - box_world[0]))
    side_b_mm = float(np.linalg.norm(box_world[2] - box_world[1]))

    def _quantity(value_mm: float, side_px: float) -> Quantity:
        local_mm_per_px = value_mm / side_px if side_px > 1e-9 else 0.0
        sigma_edges = math.sqrt(2.0) * edge_sigma_px * local_mm_per_px
        sigma = math.hypot(value_mm * scale_rel_uncertainty, sigma_edges)
        return Quantity(value=value_mm, uncertainty=COVERAGE_FACTOR * sigma)

    qa = _quantity(side_a_mm, side_a_px)
    qb = _quantity(side_b_mm, side_b_px)
    if side_a_mm >= side_b_mm:
        length, width = qa, qb
        long_vec = box_world[1] - box_world[0]
    else:
        length, width = qb, qa
        long_vec = box_world[2] - box_world[1]
    long_angle = float(np.degrees(np.arctan2(long_vec[1], long_vec[0]))) % 180.0

    return ObjectMeasurement(
        length=length,
        width=width,
        angle_deg=round(long_angle, 2),
        box_px=tuple((float(x), float(y)) for x, y in box_px),
        center_px=(float(center_px[0]), float(center_px[1])),
        area_px=area_px,
        touches_border=touches_border,
    )
