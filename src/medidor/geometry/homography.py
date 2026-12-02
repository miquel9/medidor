"""Homography estimation, planar rectification, and circle ellipse geometry."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field

from medidor.calibration.camera import CameraIntrinsics, undistort_points


class HomographyResult(BaseModel):
    """Planar homography between image pixels and world millimeters (Z = 0)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    h_img_to_world: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    h_world_to_img: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    reprojection_error_px: float = Field(ge=0.0)
    px_per_mm: float = Field(gt=0.0)

    def img_to_world_ndarray(self) -> NDArray[np.float64]:
        """Return the 3x3 image-to-world homography matrix."""
        return np.array(self.h_img_to_world, dtype=np.float64)

    def world_to_img_ndarray(self) -> NDArray[np.float64]:
        """Return the 3x3 world-to-image homography matrix."""
        return np.array(self.h_world_to_img, dtype=np.float64)


def _to_matrix_tuple(
    mat: NDArray[np.float64],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    return (
        (float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])),
        (float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])),
        (float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])),
    )


def compute_rectangle_homography(
    image_corners_px: ArrayLike,
    width_mm: float,
    height_mm: float,
    *,
    intrinsics: CameraIntrinsics | None = None,
) -> HomographyResult:
    """Compute planar homography from 4 ordered rectangle corners ``(tl, tr, br, bl)``.

    Automatically aligns the longer physical dimension with the longer apparent
    edge in the image so both portrait and landscape placements work.
    """
    pts = np.asarray(image_corners_px, dtype=np.float64).reshape(4, 2)
    if intrinsics is not None:
        pts = undistort_points(pts, intrinsics)

    top_len = float(np.linalg.norm(pts[1] - pts[0]))
    left_len = float(np.linalg.norm(pts[3] - pts[0]))

    major_mm = max(width_mm, height_mm)
    minor_mm = min(width_mm, height_mm)
    if top_len >= left_len:
        world_w, world_h = major_mm, minor_mm
        nominal_px_per_mm = 0.5 * (top_len / world_w + left_len / world_h)
    else:
        world_w, world_h = minor_mm, major_mm
        nominal_px_per_mm = 0.5 * (top_len / world_w + left_len / world_h)

    world_pts = np.array(
        [
            [0.0, 0.0],
            [world_w, 0.0],
            [world_w, world_h],
            [0.0, world_h],
        ],
        dtype=np.float64,
    )

    h_raw, _ = cv2.findHomography(pts, world_pts, method=0)
    h_img_to_world = np.asarray(h_raw, dtype=np.float64)
    h_world_to_img = np.linalg.inv(h_img_to_world)

    reprojected = cv2.perspectiveTransform(world_pts.reshape(1, -1, 2), h_world_to_img).reshape(
        -1, 2
    )
    reproj_err = float(np.mean(np.linalg.norm(reprojected - pts, axis=1)))

    return HomographyResult(
        h_img_to_world=_to_matrix_tuple(h_img_to_world),
        h_world_to_img=_to_matrix_tuple(h_world_to_img),
        reprojection_error_px=reproj_err,
        px_per_mm=max(nominal_px_per_mm, 1e-6),
    )


def image_points_to_world_mm(
    points_px: ArrayLike,
    homography: HomographyResult,
    *,
    intrinsics: CameraIntrinsics | None = None,
) -> NDArray[np.float64]:
    """Project 2D image pixel points ``(N, 2)`` onto the world plane in millimeters."""
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    if intrinsics is not None:
        pts = undistort_points(pts, intrinsics)
    transformed = cv2.perspectiveTransform(
        pts.reshape(1, -1, 2),
        homography.img_to_world_ndarray(),
    )
    return np.asarray(transformed.reshape(-1, 2), dtype=np.float64)


def measure_distance_mm(
    p1_px: tuple[float, float],
    p2_px: tuple[float, float],
    homography: HomographyResult,
    *,
    intrinsics: CameraIntrinsics | None = None,
) -> float:
    """Measure Euclidean distance in millimeters between two pixel coordinates."""
    world = image_points_to_world_mm([p1_px, p2_px], homography, intrinsics=intrinsics)
    return float(np.linalg.norm(world[1] - world[0]))


def rectify_image(
    image_bgr: NDArray[np.uint8],
    homography: HomographyResult,
    *,
    output_size_mm: tuple[float, float],
    px_per_mm: float = 10.0,
) -> tuple[NDArray[np.uint8], float]:
    """Warp ``image_bgr`` to a top-down rectified view at fixed ``px_per_mm``.

    Returns:
        Tuple of ``(rectified_bgr, mm_per_px)``.
    """
    out_w = max(1, int(round(output_size_mm[0] * px_per_mm)))
    out_h = max(1, int(round(output_size_mm[1] * px_per_mm)))
    scale_mat = np.array(
        [
            [px_per_mm, 0.0, 0.0],
            [0.0, px_per_mm, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    warp_mat = scale_mat @ homography.img_to_world_ndarray()
    rectified = cv2.warpPerspective(image_bgr, warp_mat, (out_w, out_h))
    return np.asarray(rectified, dtype=np.uint8), 1.0 / px_per_mm


def estimate_circle_scale_mm_per_px(
    axes_px: tuple[float, float],
    diameter_mm: float,
) -> tuple[float, float]:
    """Estimate scale ``mm/px`` and tilt angle (deg) from a projected circle's ellipse axes.

    Under perspective tilt, the minor axis foreshortens approximately as
    ``major * cos(tilt)`` while the major axis preserves the apparent diameter.
    """
    major = max(axes_px)
    minor = min(axes_px)
    if major <= 0.0 or minor <= 0.0 or diameter_mm <= 0.0:
        raise ValueError("axes_px and diameter_mm must be strictly positive")

    mm_per_px = diameter_mm / major
    cos_tilt = float(np.clip(minor / major, 0.0, 1.0))
    tilt_deg = float(np.degrees(np.arccos(cos_tilt)))
    return mm_per_px, tilt_deg
