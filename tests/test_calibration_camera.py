"""Tests for chessboard calibration, EXIF focal estimation, and undistortion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from medidor.calibration import (
    CameraIntrinsics,
    calibrate_from_chessboard,
    estimate_intrinsics_from_exif,
    undistort_image,
    undistort_points,
)


def _render_synthetic_chessboard_views(
    k_true: np.ndarray,
    dist_true: np.ndarray,
    pattern_size: tuple[int, int] = (7, 5),
    square_mm: float = 25.0,
    width: int = 800,
    height: int = 600,
) -> list[np.ndarray]:
    """Render synthetic chessboard views from varied camera poses."""
    cols, rows = pattern_size
    board_w_px = (cols + 1) * 50
    board_h_px = (rows + 1) * 50
    board_img = np.full((board_h_px, board_w_px, 3), 255, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0, y0 = c * 50, r * 50
                board_img[y0 : y0 + 50, x0 : x0 + 50] = (0, 0, 0)

    src_quad = np.array(
        [
            [50.0, 50.0],
            [cols * 50.0, 50.0],
            [cols * 50.0, rows * 50.0],
            [50.0, rows * 50.0],
        ],
        dtype=np.float32,
    )
    obj_quad_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [(cols - 1) * square_mm, 0.0, 0.0],
            [(cols - 1) * square_mm, (rows - 1) * square_mm, 0.0],
            [0.0, (rows - 1) * square_mm, 0.0],
        ],
        dtype=np.float64,
    )

    poses = [
        ((0.0, 0.0, 0.0), (-75.0, -50.0, 420.0)),
        ((0.25, 0.05, 0.0), (-75.0, -50.0, 450.0)),
        ((-0.20, 0.25, 0.1), (-70.0, -45.0, 440.0)),
        ((0.15, -0.25, -0.1), (-80.0, -55.0, 460.0)),
        ((0.05, 0.15, 0.3), (-70.0, -50.0, 430.0)),
        ((-0.25, -0.15, 0.15), (-75.0, -45.0, 470.0)),
    ]

    views: list[np.ndarray] = []
    for r_xyz, t_xyz in poses:
        rvec = np.array(r_xyz, dtype=np.float64).reshape(3, 1)
        tvec = np.array(t_xyz, dtype=np.float64).reshape(3, 1)
        dst_quad, _ = cv2.projectPoints(obj_quad_3d, rvec, tvec, k_true, dist_true)
        h_mat = cv2.getPerspectiveTransform(src_quad, dst_quad.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(
            board_img,
            h_mat,
            (width, height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(220, 220, 220),
        )
        views.append(np.asarray(warped, dtype=np.uint8))
    return views


def test_calibrate_from_chessboard_recovers_intrinsics_and_saves(tmp_path: Path) -> None:
    """Synthetic chessboard calibration recovers K accurately and roundtrips JSON."""
    k_true = np.array(
        [
            [900.0, 0.0, 400.0],
            [0.0, 900.0, 300.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_true = np.zeros(5, dtype=np.float64)
    views = _render_synthetic_chessboard_views(k_true, dist_true)

    intrinsics = calibrate_from_chessboard(views, pattern_size=(7, 5), square_size_mm=25.0)
    assert intrinsics.reprojection_error_px is not None
    assert intrinsics.reprojection_error_px < 1.0

    k_est = intrinsics.k_ndarray()
    assert abs(k_est[0, 0] - 900.0) < 35.0
    assert abs(k_est[0, 2] - 400.0) < 25.0

    out_json = tmp_path / "camera.json"
    intrinsics.save(out_json)
    loaded = CameraIntrinsics.load(out_json)
    assert loaded == intrinsics


def test_calibrate_from_chessboard_requires_at_least_3_views() -> None:
    """Fewer than 3 valid chessboard views raises ValueError."""
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="at least 3"):
        calibrate_from_chessboard([blank, blank, blank])


def test_undistort_image_and_points_correct_radial_distortion() -> None:
    """undistort_points brings distorted points back to pinhole coordinates."""
    intrinsics = CameraIntrinsics(
        camera_matrix=(
            (1000.0, 0.0, 500.0),
            (0.0, 1000.0, 400.0),
            (0.0, 0.0, 1.0),
        ),
        dist_coeffs=(-0.2, 0.05, 0.0, 0.0, 0.0),
        image_width=1000,
        image_height=800,
        source="synthetic",
    )
    pts_3d = np.array([[100.0, 50.0, 500.0], [-80.0, 120.0, 500.0]], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    ideal, _ = cv2.projectPoints(
        pts_3d, rvec, tvec, intrinsics.k_ndarray(), np.zeros(5, dtype=np.float64)
    )
    distorted, _ = cv2.projectPoints(
        pts_3d, rvec, tvec, intrinsics.k_ndarray(), intrinsics.dist_ndarray()
    )

    recovered = undistort_points(distorted.reshape(-1, 2), intrinsics)
    assert np.allclose(recovered, ideal.reshape(-1, 2), atol=1e-2)

    dummy_img = np.zeros((800, 1000, 3), dtype=np.uint8)
    undist_img = undistort_image(dummy_img, intrinsics)
    assert undist_img.shape == dummy_img.shape


def test_estimate_intrinsics_from_exif_35mm_equiv(tmp_path: Path) -> None:
    """EXIF FocalLengthIn35mmFilm computes expected focal length in pixels."""
    img_path = tmp_path / "exif_26mm.jpg"
    img = Image.new("RGB", (4000, 3000), color=(128, 128, 128))
    exif = img.getexif()
    exif[0xA405] = 26  # FocalLengthIn35mmFilm
    img.save(img_path, format="JPEG", exif=exif)

    intrinsics = estimate_intrinsics_from_exif(img_path)
    expected_f = 4000.0 * (26.0 / 36.0)
    assert intrinsics.source == "exif_35mm"
    assert intrinsics.k_ndarray()[0, 0] == pytest.approx(expected_f, rel=1e-4)
    assert intrinsics.image_width == 4000
    assert intrinsics.image_height == 3000
