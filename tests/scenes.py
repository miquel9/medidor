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


def rounded_rect_polygon(
    center_px: tuple[float, float],
    size_px: tuple[float, float],
    radius_px: float,
    angle_deg: float = 0.0,
    arc_points: int = 24,
) -> NDArray[np.float64]:
    """Outline of a rectangle with rounded corners (like a bank card)."""
    w, h = size_px[0] / 2.0, size_px[1] / 2.0
    r = radius_px
    pts: list[tuple[float, float]] = []
    corners = [
        (w - r, -h + r, -90.0),
        (w - r, h - r, 0.0),
        (-w + r, h - r, 90.0),
        (-w + r, -h + r, 180.0),
    ]
    for cx, cy, start in corners:
        for t in np.linspace(start, start + 90.0, arc_points):
            a = np.deg2rad(t)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    poly = np.asarray(pts, dtype=np.float64)
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(poly @ rot.T + np.asarray(center_px), dtype=np.float64)


def cast_shadow(
    img: NDArray[np.uint8],
    poly_px: NDArray[np.float64],
    offset_px: tuple[float, float],
    *,
    darkness: float = 0.3,
    softness_px: float = 2.0,
) -> None:
    """Darken the surface under ``poly`` shifted by ``offset`` (soft cast shadow)."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    fill_polygon_exact(mask, poly_px + np.asarray(offset_px), (255,))
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), softness_px)
    factor = 1.0 - (1.0 - darkness) * alpha
    out = img.astype(np.float32) * (factor[..., None] if img.ndim == 3 else factor)
    img[...] = np.clip(np.round(out), 0, 255).astype(np.uint8)


def table_photo_scene(
    object_mm: tuple[float, float] = (60.0, 30.0),
    *,
    px_per_mm: float = 3.0,
    object_color: tuple[int, int, int] = (40, 40, 200),
    object_shadow: tuple[float, float] | None = (9.0, 7.0),
    table: tuple[int, int, int] = (150, 175, 205),
) -> NDArray[np.uint8]:
    """Realistic top-down photo: wood-coloured table, a bank card with rounded corners
    and its thin edge shadow, and an object casting a soft shadow."""
    size = (900, 700)
    img = np.full((size[1], size[0], 3), table, dtype=np.uint8)
    card = rounded_rect_polygon(
        (250.3, 350.6), (CARD_MM[0] * px_per_mm, CARD_MM[1] * px_per_mm), 3.18 * px_per_mm, 3.0
    )
    cast_shadow(img, card, (0.8, 1.6), darkness=0.25, softness_px=0.6)
    fill_polygon_exact(img, card, (120, 40, 60))
    obj = np.asarray(
        cv2.boxPoints(((620.4, 330.2), (object_mm[0] * px_per_mm, object_mm[1] * px_per_mm), -4.0)),
        dtype=np.float64,
    )
    if object_shadow is not None:
        cast_shadow(img, obj, object_shadow, darkness=0.3, softness_px=2.5)
    fill_polygon_exact(img, obj, object_color)
    return np.asarray(cv2.GaussianBlur(img, (0, 0), 0.7), dtype=np.uint8)
