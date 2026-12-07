"""Tests for classical OpenCV reference detection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from medidor.catalog import Shape, load_catalog
from medidor.detection import (
    PreprocessConfig,
    detect_circles,
    detect_from_catalog,
    detect_rectangles,
    draw_detections,
    preprocess_for_edges,
)


def _make_card_scene(
    width: int = 1000,
    height: int = 700,
    pts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    if pts is None:
        # 85.60 x 53.98 scaled by 4 -> 342.4 x 215.9 px (aspect ratio ~1.586)
        pts = np.array(
            [[200, 180], [542, 180], [542, 396], [200, 396]],
            dtype=np.float32,
        )
    cv2.fillPoly(img, [pts.astype(np.int32)], (50, 90, 170))
    return img, pts


def test_preprocess_downscales_large_images() -> None:
    """Images larger than max_dimension are downscaled and return scale > 1."""
    large = np.full((2400, 3200, 3), 128, dtype=np.uint8)
    gray, edges, scale = preprocess_for_edges(large, PreprocessConfig(max_dimension=1600))
    assert gray.shape == (1200, 1600)
    assert edges.shape == (1200, 1600)
    assert scale == 2.0


def test_detect_rectangles_finds_upright_card() -> None:
    """Detect an upright ID-1 card with subpixel corner precision."""
    img, gt_pts = _make_card_scene()
    dets = detect_rectangles(img, target_aspect_ratio=1.586, aspect_tolerance=0.15)
    assert len(dets) == 1
    det = dets[0]
    assert det.shape == Shape.RECTANGLE
    assert det.confidence > 0.85
    assert det.corners is not None
    corner_err = np.linalg.norm(np.array(det.corners) - gt_pts, axis=1)
    assert float(np.max(corner_err)) < 2.0


def test_detect_rectangles_handles_perspective_tilt() -> None:
    """Detect a card with mild perspective tilt."""
    tilted_pts = np.array(
        [[210, 170], [540, 155], [565, 375], [190, 385]],
        dtype=np.float32,
    )
    img, _ = _make_card_scene(pts=tilted_pts)
    dets = detect_rectangles(img, target_aspect_ratio=1.586, aspect_tolerance=0.25)
    assert len(dets) == 1
    assert dets[0].confidence > 0.70


def test_detect_rectangles_filters_by_aspect_ratio() -> None:
    """A square should be rejected when filtering for a narrow aspect ratio."""
    img = np.full((600, 600, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (150, 150), (350, 350), (40, 80, 160), -1)
    dets = detect_rectangles(img, target_aspect_ratio=1.8, aspect_tolerance=0.1)
    assert dets == []


def test_detect_circles_finds_coin_and_tilted_ellipse() -> None:
    """Detect both a circular coin and an elliptical tilted coin."""
    img = np.full((600, 800, 3), 235, dtype=np.uint8)
    cv2.circle(img, (220, 300), 60, (120, 120, 130), -1)
    cv2.ellipse(img, (560, 300), (70, 50), 25.0, 0, 360, (110, 110, 120), -1)

    dets = detect_circles(img, min_radius_px=20)
    assert len(dets) == 2
    assert all(d.shape == Shape.CIRCLE for d in dets)
    assert all(d.center is not None and d.axes is not None for d in dets)
    assert all(d.confidence > 0.70 for d in dets)


def test_detect_from_catalog_single_pass_matches_card_and_coin() -> None:
    """detect_from_catalog matches both rectangle and circle references."""
    catalog = load_catalog()
    card_ref = catalog.by_id("card_id1")
    coin_ref = catalog.by_id("coin_eur_2")

    img, _ = _make_card_scene()
    cv2.circle(img, (780, 320), 55, (120, 120, 130), -1)

    dets = detect_from_catalog(img, [card_ref, coin_ref])
    ids = {d.reference_id for d in dets}
    assert "card_id1" in ids
    assert "coin_eur_2" in ids


def test_draw_detections_returns_copy_without_mutating_input() -> None:
    """draw_detections annotates a copy and leaves the input image unchanged."""
    img, _ = _make_card_scene()
    original = img.copy()
    dets = detect_rectangles(img, reference_id="card_id1")
    annotated = draw_detections(img, dets)

    assert annotated.shape == img.shape
    assert np.array_equal(img, original)
    assert not np.array_equal(annotated, original)


def test_circle_snaps_to_outer_edge_of_bimetallic_coin() -> None:
    """A thin, broken outer rim must win over a strong, closed inner ring."""
    img = np.full((700, 900, 3), 40, dtype=np.uint8)
    center = (450, 350)
    cv2.circle(img, center, 200, (120, 170, 200), -1, cv2.LINE_AA)  # outer gold ring
    cv2.circle(img, center, 186, (230, 230, 230), 3, cv2.LINE_AA)  # bright inner rim edge
    cv2.circle(img, center, 130, (170, 170, 170), -1, cv2.LINE_AA)  # silver centre
    for ang in range(0, 360, 45):  # gaps in the outer boundary
        cv2.ellipse(img, center, (200, 200), 0, ang, ang + 4, (40, 40, 40), 6)

    dets = detect_circles(img)
    assert dets
    assert dets[0].axes is not None
    assert max(dets[0].axes) == pytest.approx(400.0, abs=4.0)
