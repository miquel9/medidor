"""Tests for planar homography, rectification, circle ellipse scale, and scale estimation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from medidor.calibration import CameraIntrinsics
from medidor.catalog import load_catalog
from medidor.detection import Detection
from medidor.geometry import (
    compute_rectangle_homography,
    estimate_circle_scale_mm_per_px,
    image_points_to_world_mm,
    measure_distance_mm,
    rectify_image,
)
from medidor.scale import estimate_scale_from_detection


def test_synthetic_camera_homography_and_undistortion_accuracy() -> None:
    """Virtual camera projection with tilt + distortion recovers true object size."""
    intrinsics = CameraIntrinsics(
        camera_matrix=(
            (2800.0, 0.0, 960.0),
            (0.0, 2800.0, 540.0),
            (0.0, 0.0, 1.0),
        ),
        dist_coeffs=(-0.18, 0.05, 0.0, 0.0, 0.0),
        image_width=1920,
        image_height=1080,
        source="synthetic",
    )

    theta = np.deg2rad(25.0)
    rot = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta)],
            [0.0, np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )
    rvec, _ = cv2.Rodrigues(rot)
    tvec = np.array([[-60.0], [-30.0], [420.0]], dtype=np.float64)

    # ID-1 card (85.60 x 53.98 mm) + target object (40.00 x 25.00 mm)
    card_3d = np.array(
        [[0.0, 0.0, 0.0], [85.60, 0.0, 0.0], [85.60, 53.98, 0.0], [0.0, 53.98, 0.0]],
        dtype=np.float64,
    )
    obj_3d = np.array([[100.0, 10.0, 0.0], [140.0, 10.0, 0.0]], dtype=np.float64)

    card_dist, _ = cv2.projectPoints(
        card_3d, rvec, tvec, intrinsics.k_ndarray(), intrinsics.dist_ndarray()
    )
    obj_dist, _ = cv2.projectPoints(
        obj_3d, rvec, tvec, intrinsics.k_ndarray(), intrinsics.dist_ndarray()
    )

    # Without undistortion, error is noticeably larger
    hom_raw = compute_rectangle_homography(card_dist.reshape(4, 2), 85.60, 53.98)
    dist_raw = measure_distance_mm(
        (float(obj_dist[0, 0, 0]), float(obj_dist[0, 0, 1])),
        (float(obj_dist[1, 0, 0]), float(obj_dist[1, 0, 1])),
        hom_raw,
    )

    # With undistortion, error is negligible (< 0.01 mm)
    hom_undist = compute_rectangle_homography(
        card_dist.reshape(4, 2),
        85.60,
        53.98,
        intrinsics=intrinsics,
    )
    dist_undist = measure_distance_mm(
        (float(obj_dist[0, 0, 0]), float(obj_dist[0, 0, 1])),
        (float(obj_dist[1, 0, 0]), float(obj_dist[1, 0, 1])),
        hom_undist,
        intrinsics=intrinsics,
    )

    assert abs(dist_undist - 40.0) < 0.01
    assert abs(dist_raw - 40.0) > abs(dist_undist - 40.0)


def test_homography_handles_portrait_card_orientation() -> None:
    """Portrait placement of a rectangular reference aligns long edge to long mm side."""
    # Portrait corners in image: width=200 px, height=317.15 px
    corners = [(100.0, 100.0), (300.0, 100.0), (300.0, 417.15), (100.0, 417.15)]
    hom = compute_rectangle_homography(corners, 85.60, 53.98)
    world = image_points_to_world_mm(corners, hom)
    w_mm = float(np.linalg.norm(world[1] - world[0]))
    h_mm = float(np.linalg.norm(world[3] - world[0]))
    assert w_mm == pytest.approx(53.98, abs=1e-2)
    assert h_mm == pytest.approx(85.60, abs=1e-2)


def test_rectify_image_outputs_expected_dimensions() -> None:
    """rectify_image produces a top-down image at the requested px_per_mm."""
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    corners = [(50.0, 50.0), (450.0, 50.0), (450.0, 300.0), (50.0, 300.0)]
    hom = compute_rectangle_homography(corners, 85.60, 53.98)
    rectified, mm_per_px = rectify_image(
        img,
        hom,
        output_size_mm=(85.60, 53.98),
        px_per_mm=5.0,
    )
    assert rectified.shape == (270, 428, 3)
    assert mm_per_px == pytest.approx(0.2)


def test_estimate_circle_scale_and_scale_estimator() -> None:
    """Ellipse major axis estimates mm/px and minor/major estimates tilt."""
    mm_per_px, tilt = estimate_circle_scale_mm_per_px((200.0, 100.0), 25.75)
    assert mm_per_px == pytest.approx(25.75 / 200.0)
    assert tilt == pytest.approx(60.0, abs=0.1)

    catalog = load_catalog()
    coin_ref = catalog.by_id("coin_eur_2")
    det = Detection(
        shape=coin_ref.shape,
        confidence=0.95,
        area_px=15700.0,
        aspect_ratio=2.0,
        reference_id=coin_ref.id,
        center=(400.0, 300.0),
        axes=(200.0, 100.0),
    )
    scale = estimate_scale_from_detection(det, coin_ref)
    assert scale.mm_per_px == pytest.approx(25.75 / 200.0)
    assert scale.uncertainty_mm_per_px > 0.0
    assert scale.tilt_deg == pytest.approx(60.0, abs=0.1)
