"""Tests for classical object segmentation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from medidor.detection import PreprocessConfig, preprocess_for_edges
from medidor.segmentation import segment_grabcut, segment_objects
from tests.scenes import draw_rect_mm


def _size_px(contour: np.ndarray) -> tuple[float, float]:
    _, (w, h), _ = cv2.minAreaRect(contour.astype(np.float32))
    return max(w, h), min(w, h)


@pytest.mark.parametrize("angle", [0.0, 23.0, 67.0])
def test_segment_objects_size_is_unbiased(angle: float) -> None:
    """Edge-based outlines match the true size within ~1.5 px at any rotation."""
    img = np.full((900, 1200, 3), 225, dtype=np.uint8)
    draw_rect_mm(img, (450.3, 380.7), (250.0, 120.0), 1.0, (40, 40, 40), angle)
    _, edges, scale = preprocess_for_edges(img)
    segs = segment_objects(edges, scale)
    assert len(segs) == 1
    length, width = _size_px(segs[0].contour_ndarray())
    assert length == pytest.approx(250.0, abs=1.5)
    assert width == pytest.approx(120.0, abs=1.5)


def test_segment_objects_respects_downscaling() -> None:
    img = np.full((2000, 3000, 3), 225, dtype=np.uint8)
    draw_rect_mm(img, (1000.0, 800.0), (600.0, 300.0), 1.0, (40, 40, 40))
    _, edges, scale = preprocess_for_edges(img, PreprocessConfig(max_dimension=1000))
    assert scale == pytest.approx(3.0)
    seg = segment_objects(edges, scale)[0]
    length, width = _size_px(seg.contour_ndarray())
    assert length == pytest.approx(600.0, abs=3 * scale)
    assert width == pytest.approx(300.0, abs=3 * scale)


def test_segment_objects_excludes_reference_and_its_leftovers() -> None:
    img = np.full((800, 1000, 3), 225, dtype=np.uint8)
    ref = draw_rect_mm(img, (100.0, 100.0), (300.0, 200.0), 1.0, (60, 90, 170))
    draw_rect_mm(img, (600.0, 450.0), (200.0, 100.0), 1.0, (40, 40, 40))
    _, edges, scale = preprocess_for_edges(img)

    assert len(segment_objects(edges, scale)) == 2
    # Excluding a slightly *smaller* outline (like a coin fitted to its inner rim)
    # must not leave the remaining ring behind as an object.
    shrunk = ref.mean(axis=0) + 0.93 * (ref - ref.mean(axis=0))
    segs = segment_objects(edges, scale, exclude_polygons_px=[shrunk])
    assert len(segs) == 1
    assert float(np.min(segs[0].contour_ndarray()[:, 0])) > 550


def test_segment_objects_drops_border_touching_regions() -> None:
    img = np.full((600, 800, 3), 225, dtype=np.uint8)
    draw_rect_mm(img, (1.5, 200.0), (200.0, 100.0), 1.0, (40, 40, 40))
    _, edges, scale = preprocess_for_edges(img)
    assert segment_objects(edges, scale) == []
    kept = segment_objects(edges, scale, drop_border_touching=False)
    assert len(kept) == 1 and kept[0].touches_border


def test_segment_grabcut_with_roi() -> None:
    img = np.full((600, 800, 3), 200, dtype=np.uint8)
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    draw_rect_mm(img, (300.0, 250.0), (180.0, 90.0), 1.0, (30, 60, 150))
    seg = segment_grabcut(img, (270, 220, 240, 150))
    assert seg is not None
    length, width = _size_px(seg.contour_ndarray())
    assert length == pytest.approx(180.0, abs=4.0)
    assert width == pytest.approx(90.0, abs=4.0)


def test_segment_grabcut_rejects_tiny_roi() -> None:
    with pytest.raises(ValueError):
        segment_grabcut(np.zeros((50, 50, 3), dtype=np.uint8), (1, 1, 2, 2))
