"""Tests for EXIF-aware image loading and OpenCV setup."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from medidor.calibration import load_image_bgr


def _save_jpeg_with_orientation(path: Path, orientation: int) -> None:
    """Create a 2x4 raw RGB image (top half red, bottom half blue) with an EXIF orientation tag."""
    # Stored raw pixels: height=2, width=4. Top row is red, bottom row is blue.
    raw = np.zeros((2, 4, 3), dtype=np.uint8)
    raw[0, :, :] = [255, 0, 0]
    raw[1, :, :] = [0, 0, 255]

    img = Image.fromarray(raw, mode="RGB")
    exif = img.getexif()
    exif[0x0112] = orientation  # Orientation tag
    img.save(path, format="JPEG", exif=exif, quality=100, subsampling=0)


def test_opencv_available() -> None:
    """OpenCV should be importable and expose core geometry primitives."""
    assert hasattr(cv2, "__version__")
    assert hasattr(cv2, "findHomography")
    assert hasattr(cv2, "projectPoints")


def test_load_image_bgr_applies_exif_orientation_90_cw(tmp_path: Path) -> None:
    """Orientation 6 (rotate 90 CW for display) turns a 2x4 image into 4x2."""
    img_path = tmp_path / "rotated_6.jpg"
    _save_jpeg_with_orientation(img_path, orientation=6)

    bgr = load_image_bgr(img_path)

    # Raw (H=2, W=4) rotated 90 deg CW -> (H=4, W=2).
    assert bgr.shape == (4, 2, 3)
    # After 90 deg CW rotation, the top row (red) becomes the right column (x=1),
    # and the bottom row (blue) becomes the left column (x=0).
    # In BGR: blue is [255, 0, 0] and red is [0, 0, 255].
    assert bgr[0, 0, 0] > 200 and bgr[0, 0, 2] < 50
    assert bgr[0, 1, 2] > 200 and bgr[0, 1, 0] < 50


def test_load_image_bgr_applies_exif_orientation_180(tmp_path: Path) -> None:
    """Orientation 3 (rotate 180) keeps 2x4 shape but flips top/bottom."""
    img_path = tmp_path / "rotated_3.jpg"
    _save_jpeg_with_orientation(img_path, orientation=3)

    bgr = load_image_bgr(img_path)

    assert bgr.shape == (2, 4, 3)
    # Top row is now blue, bottom row is red.
    assert bgr[0, 0, 0] > 200 and bgr[0, 0, 2] < 50
    assert bgr[1, 0, 2] > 200 and bgr[1, 0, 0] < 50


def test_load_image_bgr_missing_file(tmp_path: Path) -> None:
    """Missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_image_bgr(tmp_path / "does_not_exist.jpg")


def test_load_image_bgr_invalid_file(tmp_path: Path) -> None:
    """Corrupt or non-image file raises ValueError."""
    bad_path = tmp_path / "bad.jpg"
    bad_path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError):
        load_image_bgr(bad_path)
