"""Classical OpenCV detectors for planar rectangular and circular references."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from medidor.catalog.models import Reference, Shape
from medidor.detection.models import Detection
from medidor.detection.preprocess import PreprocessConfig, preprocess_for_edges
from medidor.detection.subpixel import refine_quad_edges


def order_quad_points(pts: NDArray[np.float32]) -> NDArray[np.float32]:
    """Order 4 2D points as (top-left, top-right, bottom-right, bottom-left)."""
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered[0] = pts[int(np.argmin(sums))]
    ordered[2] = pts[int(np.argmax(sums))]
    ordered[1] = pts[int(np.argmin(diffs))]
    ordered[3] = pts[int(np.argmax(diffs))]
    return ordered


def refine_corners_subpixel(
    gray: NDArray[np.uint8],
    corners: NDArray[np.float32],
    win_size: int = 5,
) -> NDArray[np.float32]:
    """Refine corner coordinates to subpixel accuracy using ``cv2.cornerSubPix``."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    refined = cv2.cornerSubPix(gray, pts, (win_size, win_size), (-1, -1), criteria)
    return np.asarray(refined.reshape(-1, 2), dtype=np.float32)


DEFAULT_FOCAL_FACTOR = 0.75
"""Focal length prior, as a fraction of the larger image side: phone main cameras
(~26 mm equivalent, ~65-70° horizontal field of view) have f ≈ 0.72-0.78 × width."""


def rectified_aspect_ratio(
    ordered: NDArray[np.floating[Any]],
    image_size: tuple[int, int],
    focal_px: float | None = None,
) -> float:
    """True aspect ratio (long / short) of a rectangle seen in perspective.

    The apparent ratio of the quad in the image is distorted by perspective
    (a card seen at 45° looks ~40 % more elongated). Following Zhang & He,
    *Whiteboard scanning and image enhancement* (2007), the projective geometry
    of the 4 corners gives the real ratio once the focal length is known. The
    paper also estimates the focal from the quad itself, but on the Phase 6
    evaluation that estimate was unstable (ratios off by up to 25 %), while a
    typical phone focal keeps the error within ~2 %: use ``focal_px`` from a
    calibration when available, otherwise :data:`DEFAULT_FOCAL_FACTOR`. In a
    fronto-parallel view the result equals the apparent ratio for any focal.

    Args:
        ordered: Corners as (top-left, top-right, bottom-right, bottom-left).
        image_size: ``(width, height)`` of the image the corners live in.
        focal_px: Known focal length in pixels of that image (calibration).
    """
    w_img, h_img = image_size
    pts = np.asarray(ordered, dtype=np.float64) - np.array([w_img / 2.0, h_img / 2.0])
    m1, m2, m4, m3 = (np.array([p[0], p[1], 1.0]) for p in pts)  # TL, TR, BR, BL

    def _apparent() -> float:
        top, right, bottom, left = (
            float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)
        )
        a, b = 0.5 * (top + bottom), 0.5 * (left + right)
        return max(a, b) / max(min(a, b), 1e-9)

    d2 = float(np.dot(np.cross(m2, m4), m3))
    d3 = float(np.dot(np.cross(m3, m4), m2))
    if abs(d2) < 1e-9 or abs(d3) < 1e-9:
        return _apparent()
    k2 = float(np.dot(np.cross(m1, m4), m3)) / d2
    k3 = float(np.dot(np.cross(m1, m4), m2)) / d3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1

    f = focal_px if focal_px is not None else DEFAULT_FOCAL_FACTOR * float(max(w_img, h_img))
    inv = np.array([1.0 / f**2, 1.0 / f**2, 1.0])
    num = float(np.sum(n2 * n2 * inv))
    den = float(np.sum(n3 * n3 * inv))
    if num <= 0 or den <= 0:
        return _apparent()
    ratio = math.sqrt(num / den)
    return max(ratio, 1.0 / ratio)


def _quad_edge_lengths(ordered: NDArray[np.float32]) -> tuple[float, float, float, float]:
    top = float(np.linalg.norm(ordered[1] - ordered[0]))
    right = float(np.linalg.norm(ordered[2] - ordered[1]))
    bottom = float(np.linalg.norm(ordered[3] - ordered[2]))
    left = float(np.linalg.norm(ordered[0] - ordered[3]))
    return top, right, bottom, left


def _score_quad(
    ordered: NDArray[np.float32],
    aspect_ratio: float,
    target_aspect_ratio: float | None,
) -> float:
    top, right, bottom, left = _quad_edge_lengths(ordered)
    if min(top, right, bottom, left) <= 1.0:
        return 0.0

    # Symmetry of opposite sides (1.0 when parallel & equal length)
    sym_horiz = min(top, bottom) / max(top, bottom)
    sym_vert = min(left, right) / max(left, right)
    symmetry_score = 0.5 * (sym_horiz + sym_vert)

    # Corner orthogonality (penalize extreme skew)
    cosines: list[float] = []
    for idx in range(4):
        p_prev = ordered[(idx - 1) % 4]
        p_curr = ordered[idx]
        p_next = ordered[(idx + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > 1e-6:
            cosines.append(abs(float(np.dot(v1, v2)) / denom))
    ortho_score = 1.0 - (sum(cosines) / len(cosines)) if cosines else 0.0

    base_score = 0.6 * symmetry_score + 0.4 * ortho_score
    if target_aspect_ratio is not None:
        ratio_err = abs(aspect_ratio - target_aspect_ratio) / target_aspect_ratio
        ratio_score = max(0.0, 1.0 - ratio_err)
        base_score = 0.5 * base_score + 0.5 * ratio_score

    return float(np.clip(base_score, 0.0, 1.0))


def _detect_rectangles_from_preprocessed(
    gray: NDArray[np.uint8],
    edges: NDArray[np.uint8],
    scale: float,
    *,
    target_aspect_ratio: float | None = None,
    aspect_tolerance: float = 0.25,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.90,
    reference_id: str | None = None,
) -> list[Detection]:
    img_area = float(gray.shape[0] * gray.shape[1])
    min_area = img_area * min_area_ratio
    max_area = img_area * max_area_ratio

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[Detection] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue

        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        ordered = order_quad_points(approx.reshape(4, 2).astype(np.float32))
        # Side-line fit handles rounded corners; cornerSubPix is the fallback.
        line_quad = refine_quad_edges(gray, ordered)
        refined = line_quad if line_quad is not None else refine_corners_subpixel(gray, ordered)

        top, right, bottom, left = _quad_edge_lengths(refined)
        mean_w = 0.5 * (top + bottom)
        mean_h = 0.5 * (left + right)
        if min(mean_w, mean_h) <= 1.0:
            continue

        # Perspective-corrected ratio: a tilted card must still match its catalog entry.
        ratio = rectified_aspect_ratio(refined, (gray.shape[1], gray.shape[0]))
        if target_aspect_ratio is not None:
            rel_diff = abs(ratio - target_aspect_ratio) / target_aspect_ratio
            if rel_diff > aspect_tolerance:
                continue

        conf = _score_quad(refined, ratio, target_aspect_ratio)
        scaled_pts = refined * scale
        corners_tuple = tuple((float(pt[0]), float(pt[1])) for pt in scaled_pts)
        dx = float(refined[1, 0] - refined[0, 0])
        dy = float(refined[1, 1] - refined[0, 1])
        angle = float(np.degrees(np.arctan2(dy, dx)))

        detections.append(
            Detection(
                shape=Shape.RECTANGLE,
                confidence=round(conf, 4),
                area_px=round(area * (scale**2), 2),
                aspect_ratio=round(ratio, 4),
                reference_id=reference_id,
                corners=corners_tuple,
                angle_deg=round(angle, 2),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def _refit_ellipse_inliers(
    contour: NDArray[Any],
    initial_ellipse: tuple[Sequence[float], Sequence[float], float],
) -> tuple[Sequence[float], Sequence[float], float]:
    """Reject contour outlier bumps (e.g. shadows) and refit the ellipse."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    (cx, cy), (w, h), ang = initial_ellipse
    a, b = w / 2.0, h / 2.0
    if min(a, b) <= 1.0 or len(pts) < 10:
        return initial_ellipse

    rad = np.deg2rad(ang)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    norm_r = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    err_px = np.abs(norm_r - 1.0) * min(a, b)

    thresh = max(3.0, 0.02 * min(a, b))
    inliers = pts[err_px <= thresh]
    if len(inliers) < 8 or len(inliers) == len(pts):
        return initial_ellipse

    return cv2.fitEllipse(inliers.astype(np.float32))


def refine_ellipse_outer_edge(
    gray: NDArray[np.uint8],
    ellipse: tuple[Sequence[float], Sequence[float], float],
    *,
    search: tuple[float, float] = (0.92, 1.15),
    n_rays: int = 180,
    rel_threshold: float = 0.35,
    min_ray_fraction: float = 0.5,
) -> tuple[Sequence[float], Sequence[float], float]:
    """Snap an ellipse to the *outermost* strong edge around it (subpixel).

    Contour-based fits can lock onto an inner ring (e.g. the inner edge of a
    bimetallic coin's rim) when the outer boundary has small gaps. Rays are cast
    from the centre across ``search`` (fractions of the current radius); along
    each one the outermost gradient peak above ``rel_threshold`` times the
    strongest response is kept, refined with a parabolic fit, and the ellipse
    is refitted to those points. Returns the input ellipse if too few rays agree.
    """
    (cx, cy), (w, h), ang = ellipse
    a, b = w / 2.0, h / 2.0
    if min(a, b) < 6.0:
        return ellipse

    smoothed = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)

    n_samples = max(16, int(round((search[1] - search[0]) * max(a, b) * 2)))
    ts = np.linspace(search[0], search[1], n_samples, dtype=np.float32)
    phis = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    rad = np.deg2rad(ang)
    cos_r, sin_r = np.cos(rad), np.sin(rad)
    # Boundary point of the current ellipse for each ray (parametric form).
    ex = a * np.cos(phis)
    ey = b * np.sin(phis)
    bx = (cx + ex * cos_r - ey * sin_r).astype(np.float32)
    by = (cy + ex * sin_r + ey * cos_r).astype(np.float32)
    dir_x = bx - np.float32(cx)
    dir_y = by - np.float32(cy)

    map_x = (np.float32(cx) + dir_x[:, None] * ts[None, :]).astype(np.float32)
    map_y = (np.float32(cy) + dir_y[:, None] * ts[None, :]).astype(np.float32)
    sgx = cv2.remap(gx, map_x, map_y, cv2.INTER_LINEAR, borderValue=0.0)
    sgy = cv2.remap(gy, map_x, map_y, cv2.INTER_LINEAR, borderValue=0.0)
    norm = np.hypot(dir_x, dir_y)[:, None] + 1e-6
    # Gradient magnitude projected on the ray direction (radial edges only).
    radial = np.abs(sgx * dir_x[:, None] + sgy * dir_y[:, None]) / norm

    thresh = rel_threshold * float(np.percentile(radial.max(axis=1), 90))
    if thresh <= 1e-3:
        return ellipse

    points: list[tuple[float, float]] = []
    for i in range(n_rays):
        prof = radial[i]
        peaks = np.where(
            (prof[1:-1] >= prof[:-2]) & (prof[1:-1] > prof[2:]) & (prof[1:-1] >= thresh)
        )[0]
        if len(peaks) == 0:
            continue
        k = int(peaks[-1]) + 1  # outermost peak
        y0, y1, y2 = float(prof[k - 1]), float(prof[k]), float(prof[k + 1])
        denom = y0 - 2.0 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
        t = float(np.interp(k + np.clip(offset, -0.5, 0.5), np.arange(n_samples), ts))
        points.append((float(cx + dir_x[i] * t), float(cy + dir_y[i] * t)))

    if len(points) < max(8, int(min_ray_fraction * n_rays)):
        return ellipse
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    refined = cv2.fitEllipse(pts)
    return _refit_ellipse_inliers(pts, refined)


def _deduplicate_circles(detections: list[Detection]) -> list[Detection]:
    """Suppress duplicate overlapping circle detections, keeping highest confidence."""
    kept: list[Detection] = []
    for det in detections:
        if det.center is None or det.axes is None:
            kept.append(det)
            continue
        r_det = 0.5 * max(det.axes)
        duplicate = False
        for prev in kept:
            if prev.center is None or prev.axes is None:
                continue
            r_prev = 0.5 * max(prev.axes)
            dist = float(np.hypot(det.center[0] - prev.center[0], det.center[1] - prev.center[1]))
            if dist < 0.5 * max(r_det, r_prev):
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def _detect_circles_from_preprocessed(
    gray: NDArray[np.uint8],
    edges: NDArray[np.uint8],
    scale: float,
    *,
    min_radius_px: int = 10,
    max_radius_px: int | None = None,
    min_circularity: float = 0.65,
    reference_id: str | None = None,
) -> list[Detection]:
    work_min_r = max(4.0, float(min_radius_px) / scale)
    work_max_r = (
        float(max_radius_px) / scale if max_radius_px is not None else 0.45 * min(gray.shape[:2])
    )
    min_area = float(np.pi * (work_min_r**2))
    max_area = float(np.pi * (work_max_r**2))

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[Detection] = []

    for cnt in contours:
        if len(cnt) < 5:
            continue
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(cnt)
        if len(hull) < 5:
            continue
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1e-6 or (area / hull_area) < 0.60:
            continue

        hull_peri = float(cv2.arcLength(hull, True))
        if hull_peri <= 1e-6:
            continue

        circularity = 4.0 * np.pi * hull_area / (hull_peri * hull_peri)
        if circularity < min_circularity:
            continue

        initial_ellipse = cv2.fitEllipse(hull)
        fitted = _refit_ellipse_inliers(hull, initial_ellipse)
        (cx, cy), (axis1, axis2), angle = refine_ellipse_outer_edge(gray, fitted)
        if min(axis1, axis2) <= 1.0:
            continue

        major = max(axis1, axis2)
        minor = min(axis1, axis2)
        # fitEllipse's angle refers to its first axis; normalise it so that
        # ``angle_deg`` always gives the orientation of the major axis.
        if axis1 < axis2:
            angle += 90.0
        angle = angle % 180.0
        ellipse_area = 0.25 * np.pi * major * minor
        if ellipse_area <= 1e-6:
            continue

        area_fit = min(hull_area, ellipse_area) / max(hull_area, ellipse_area)
        conf = float(np.clip(0.55 * min(circularity, 1.0) + 0.45 * area_fit, 0.0, 1.0))

        detections.append(
            Detection(
                shape=Shape.CIRCLE,
                confidence=round(conf, 4),
                area_px=round(area * (scale**2), 2),
                aspect_ratio=round(major / minor, 4),
                reference_id=reference_id,
                center=(round(float(cx * scale), 2), round(float(cy * scale), 2)),
                axes=(round(float(major * scale), 2), round(float(minor * scale), 2)),
                angle_deg=round(float(angle), 2),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return _deduplicate_circles(detections)


def detect_rectangles(
    image_bgr: NDArray[np.uint8],
    *,
    target_aspect_ratio: float | None = None,
    aspect_tolerance: float = 0.25,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.90,
    reference_id: str | None = None,
    config: PreprocessConfig | None = None,
) -> list[Detection]:
    """Detect planar rectangular reference candidates in a BGR image."""
    gray, edges, scale = preprocess_for_edges(image_bgr, config)
    return _detect_rectangles_from_preprocessed(
        gray,
        edges,
        scale,
        target_aspect_ratio=target_aspect_ratio,
        aspect_tolerance=aspect_tolerance,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        reference_id=reference_id,
    )


def detect_circles(
    image_bgr: NDArray[np.uint8],
    *,
    min_radius_px: int = 10,
    max_radius_px: int | None = None,
    min_circularity: float = 0.65,
    reference_id: str | None = None,
    config: PreprocessConfig | None = None,
) -> list[Detection]:
    """Detect circular/elliptical reference candidates in a BGR image."""
    gray, edges, scale = preprocess_for_edges(image_bgr, config)
    return _detect_circles_from_preprocessed(
        gray,
        edges,
        scale,
        min_radius_px=min_radius_px,
        max_radius_px=max_radius_px,
        min_circularity=min_circularity,
        reference_id=reference_id,
    )


def detect_from_catalog(
    image_bgr: NDArray[np.uint8],
    references: Sequence[Reference],
    *,
    aspect_tolerance: float = 0.20,
    config: PreprocessConfig | None = None,
) -> list[Detection]:
    """Detect candidates matching a set of catalog references in a single image pass."""
    gray, edges, scale = preprocess_for_edges(image_bgr, config)
    return detect_from_catalog_preprocessed(
        gray, edges, scale, references, aspect_tolerance=aspect_tolerance
    )


def detect_from_catalog_preprocessed(
    gray: NDArray[np.uint8],
    edges: NDArray[np.uint8],
    scale: float,
    references: Sequence[Reference],
    *,
    aspect_tolerance: float = 0.20,
) -> list[Detection]:
    """Like :func:`detect_from_catalog`, reusing an already computed edge map.

    Lets a pipeline preprocess a frame once and share the edges between the
    reference detector and the object segmenter (important for live video).
    """
    rect_refs = [r for r in references if r.shape == Shape.RECTANGLE]
    circle_refs = [r for r in references if r.shape == Shape.CIRCLE]

    results: list[Detection] = []
    if rect_refs:
        raw_rects = _detect_rectangles_from_preprocessed(gray, edges, scale)
        for det in raw_rects:
            best_ref: Reference | None = None
            best_err = aspect_tolerance
            for ref in rect_refs:
                if ref.aspect_ratio is None:
                    continue
                err = abs(det.aspect_ratio - ref.aspect_ratio) / ref.aspect_ratio
                if err <= best_err:
                    best_err = err
                    best_ref = ref
            if best_ref is not None:
                results.append(det.model_copy(update={"reference_id": best_ref.id}))

    if circle_refs:
        raw_circles = _detect_circles_from_preprocessed(gray, edges, scale)
        default_circle_id = circle_refs[0].id if len(circle_refs) == 1 else None
        for det in raw_circles:
            results.append(det.model_copy(update={"reference_id": default_circle_id}))

    results.sort(key=lambda d: d.confidence, reverse=True)
    return results


def draw_detections(
    image_bgr: NDArray[np.uint8],
    detections: Sequence[Detection],
) -> NDArray[np.uint8]:
    """Render detected rectangles, ellipses, and confidence labels onto a copy of ``image_bgr``."""
    canvas = image_bgr.copy()
    for det in detections:
        label = f"{det.reference_id or det.shape.value} ({det.confidence:.2f})"
        if det.corners is not None:
            pts = np.array(det.corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
            for cx, cy in det.corners:
                cv2.circle(canvas, (int(round(cx)), int(round(cy))), 4, (0, 0, 255), -1)
            anchor = (int(round(det.corners[0][0])), max(20, int(round(det.corners[0][1])) - 8))
            cv2.putText(canvas, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
        elif det.center is not None and det.axes is not None:
            center_i = (int(round(det.center[0])), int(round(det.center[1])))
            axes_i = (
                max(1, int(round(det.axes[0] / 2.0))),
                max(1, int(round(det.axes[1] / 2.0))),
            )
            cv2.ellipse(canvas, center_i, axes_i, det.angle_deg, 0, 360, (255, 180, 0), 2)
            cv2.circle(canvas, center_i, 4, (0, 0, 255), -1)
            anchor = (center_i[0] - axes_i[0], max(20, center_i[1] - axes_i[1] - 8))
            cv2.putText(canvas, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)

    return canvas
