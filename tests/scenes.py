"""Synthetic scenes with exactly known geometry for end-to-end tests."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from medidor.evaluation.synthetic import fill_polygon_exact

CARD_MM = (85.60, 53.98)


def draw_rect_mm(
    img: NDArray[np.uint8],
    top_left_px: tuple[float, float],
    size_mm: tuple[float, float],
    px_per_mm: float,
    color: tuple[int, int, int],
    angle_deg: float = 0.0,
) -> NDArray[np.float64]:
    """Draw an exactly anti-aliased (optionally rotated) rectangle; return its corners in px."""
    w, h = size_mm[0] * px_per_mm, size_mm[1] * px_per_mm
    cx, cy = top_left_px[0] + w / 2.0, top_left_px[1] + h / 2.0
    corners = np.asarray(cv2.boxPoints(((cx, cy), (w, h), angle_deg)), dtype=np.float64)
    fill_polygon_exact(img, corners, color)
    return corners


def draw_circle_mm(
    img: NDArray[np.uint8],
    center_px: tuple[float, float],
    diameter_mm: float,
    px_per_mm: float,
    color: tuple[int, int, int],
) -> None:
    """Draw an exactly anti-aliased filled circle of the given physical diameter."""
    r = diameter_mm * px_per_mm / 2.0
    t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    poly = np.column_stack([center_px[0] + r * np.cos(t), center_px[1] + r * np.sin(t)])
    fill_polygon_exact(img, poly, color)


def card_and_object_scene(
    object_mm: tuple[float, float] = (60.0, 30.0),
    *,
    px_per_mm: float = 5.0,
    object_angle_deg: float = 0.0,
    size: tuple[int, int] = (1400, 1000),
    background: int = 228,
) -> NDArray[np.uint8]:
    """Top-down scene: an ID-1 card plus one dark rectangular object."""
    img = np.full((size[1], size[0], 3), background, dtype=np.uint8)
    draw_rect_mm(img, (120.3, 110.6), CARD_MM, px_per_mm, (60, 90, 170))
    draw_rect_mm(img, (700.4, 520.2), object_mm, px_per_mm, (40, 40, 40), object_angle_deg)
    return img


def warp_perspective(img: NDArray[np.uint8], strength: float = 1.0) -> NDArray[np.uint8]:
    """Apply a camera-tilt-like perspective warp (the plane stays a plane)."""
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    d = strength
    dst = np.array(
        [[110 * d, 50 * d], [w - 70 * d, 0], [w, h - 30 * d], [0, h - 60 * d]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    return np.asarray(
        cv2.warpPerspective(img, mat, (w, h), borderValue=(228, 228, 228)), dtype=np.uint8
    )
