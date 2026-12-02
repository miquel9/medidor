"""Camera calibration, EXIF focal length estimation, and distortion correction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic matrix and lens distortion coefficients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    reprojection_error_px: float | None = Field(default=None, ge=0.0)
    source: str = "calibrated"

    def k_ndarray(self) -> NDArray[np.float64]:
        """Return the 3x3 intrinsic matrix ``K`` as float64."""
        return np.array(self.camera_matrix, dtype=np.float64)

    def dist_ndarray(self) -> NDArray[np.float64]:
        """Return the 5-element distortion vector as float64."""
        return np.array(self.dist_coeffs, dtype=np.float64)

    def save(self, path: str | Path) -> None:
        """Persist camera intrinsics to a JSON file."""
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CameraIntrinsics:
        """Load camera intrinsics from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def calibrate_from_chessboard(
    images_bgr: Sequence[NDArray[np.uint8]],
    *,
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> CameraIntrinsics:
    """Calibrate camera intrinsics from multiple chessboard views.

    Args:
        images_bgr: Sequence of BGR images showing the chessboard from varied poses.
        pattern_size: Inner corners ``(cols, rows)`` of the chessboard.
        square_size_mm: Physical side length of one chessboard square in mm.

    Raises:
        ValueError: If fewer than 3 valid chessboard views are detected.
    """
    if not images_bgr:
        raise ValueError("At least 3 chessboard images are required for calibration")

    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * np.float32(square_size_mm)

    obj_points: list[NDArray[np.float32]] = []
    img_points: list[NDArray[np.float32]] = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    height, width = images_bgr[0].shape[:2]
    for img in images_bgr:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(np.asarray(refined, dtype=np.float32))

    if len(obj_points) < 3:
        raise ValueError(f"Only {len(obj_points)} valid chessboard views found; need at least 3")

    rms, k_mat, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        (width, height),
        np.eye(3, dtype=np.float64),
        np.zeros(5, dtype=np.float64),
    )

    dist_flat = dist.reshape(-1)
    k_tuple = (
        (float(k_mat[0, 0]), float(k_mat[0, 1]), float(k_mat[0, 2])),
        (float(k_mat[1, 0]), float(k_mat[1, 1]), float(k_mat[1, 2])),
        (float(k_mat[2, 0]), float(k_mat[2, 1]), float(k_mat[2, 2])),
    )
    dist_tuple = (
        float(dist_flat[0]),
        float(dist_flat[1]),
        float(dist_flat[2]),
        float(dist_flat[3]),
        float(dist_flat[4]) if len(dist_flat) > 4 else 0.0,
    )

    return CameraIntrinsics(
        camera_matrix=k_tuple,
        dist_coeffs=dist_tuple,
        image_width=width,
        image_height=height,
        reprojection_error_px=float(rms),
        source="calibrated",
    )


def undistort_image(
    image_bgr: NDArray[np.uint8],
    intrinsics: CameraIntrinsics,
) -> NDArray[np.uint8]:
    """Remove lens distortion from a BGR image using calibrated intrinsics."""
    undistorted = cv2.undistort(
        image_bgr,
        intrinsics.k_ndarray(),
        intrinsics.dist_ndarray(),
    )
    return np.asarray(undistorted, dtype=np.uint8)


def undistort_points(
    points_px: ArrayLike,
    intrinsics: CameraIntrinsics,
) -> NDArray[np.float64]:
    """Undistort 2D pixel coordinates ``(N, 2)`` back into pixel space."""
    k_mat = intrinsics.k_ndarray()
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(pts, k_mat, intrinsics.dist_ndarray(), P=k_mat)
    return np.asarray(undistorted.reshape(-1, 2), dtype=np.float64)


def estimate_intrinsics_from_exif(
    path: str | Path,
    *,
    default_sensor_width_mm: float = 6.4,
    fallback_35mm_equiv: float = 28.0,
) -> CameraIntrinsics:
    """Estimate pinhole intrinsics from image dimensions and EXIF focal length.

    Uses ``FocalLengthIn35mmFilm`` (tag 0xA405) when available, otherwise
    ``FocalLength`` (tag 0x920A) with ``default_sensor_width_mm``, or falls back
    to a nominal ``fallback_35mm_equiv`` lens.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        width, height = img.size
        exif = img.getexif()
        exif_ifd = exif.get_ifd(0x8769) if exif else {}

    focal_35mm = exif_ifd.get(0xA405) or (exif.get(0xA405) if exif else None)
    focal_raw = exif_ifd.get(0x920A) or (exif.get(0x920A) if exif else None)

    major_dim = float(max(width, height))
    if focal_35mm and float(focal_35mm) > 0:
        f_px = major_dim * (float(focal_35mm) / 36.0)
        source = "exif_35mm"
    elif focal_raw and float(focal_raw) > 0:
        f_px = major_dim * (float(focal_raw) / default_sensor_width_mm)
        source = "exif_focal_length"
    else:
        f_px = major_dim * (fallback_35mm_equiv / 36.0)
        source = "exif_fallback"

    cx = width / 2.0
    cy = height / 2.0
    return CameraIntrinsics(
        camera_matrix=(
            (f_px, 0.0, cx),
            (0.0, f_px, cy),
            (0.0, 0.0, 1.0),
        ),
        image_width=width,
        image_height=height,
        source=source,
    )
