"""Image loading utilities with EXIF orientation normalization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError


def load_image_bgr(path: str | Path) -> NDArray[np.uint8]:
    """Load an image from disk as a BGR uint8 array with EXIF orientation applied.

    Args:
        path: Path to the image file.

    Returns:
        Image array with shape ``(height, width, 3)`` in BGR channel order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        with Image.open(image_path) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb_image = oriented.convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode image: {image_path}") from exc

    bgr_array: NDArray[np.uint8] = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR).astype(np.uint8)
    return bgr_array
