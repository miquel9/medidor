"""Tests for the planar measurement engine and the Quantity type."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from medidor.measure import COVERAGE_FACTOR, Quantity, measure_contour


def _scale_h(mm_per_px: float) -> np.ndarray:
    return np.diag([mm_per_px, mm_per_px, 1.0])


def test_quantity_formatting() -> None:
    q = Quantity(value=85.6123, uncertainty=0.42)
    assert str(q) == "85.6 ± 0.4 mm"
    assert q.to_text(ascii_only=True) == "85.6 +/- 0.4 mm"
    assert str(Quantity(value=1.2345, uncertainty=0.034)) == "1.23 ± 0.03 mm"


def test_measure_contour_axis_aligned() -> None:
    # 200 x 100 px rectangle at 0.25 mm/px -> 50 x 25 mm.
    contour = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], dtype=np.float64)
    m = measure_contour(contour, _scale_h(0.25), scale_rel_uncertainty=0.0, edge_sigma_px=0.0)
    assert m.length.value == pytest.approx(50.0)
    assert m.width.value == pytest.approx(25.0)
    assert m.length.uncertainty == 0.0
    assert m.center_px == pytest.approx((200.0, 150.0))


@pytest.mark.parametrize("angle", [0.0, 17.0, 45.0, 120.0])
def test_measure_contour_rotation_invariant(angle: float) -> None:
    box = cv2.boxPoints(((400.0, 300.0), (240.0, 80.0), angle))
    m = measure_contour(box, _scale_h(0.5), scale_rel_uncertainty=0.0, edge_sigma_px=0.0)
    assert m.length.value == pytest.approx(120.0, abs=1e-3)
    assert m.width.value == pytest.approx(40.0, abs=1e-3)


def test_measure_contour_uncertainty_model() -> None:
    contour = np.array([[0, 0], [400, 0], [400, 100], [0, 100]], dtype=np.float64)
    m = measure_contour(contour, _scale_h(0.1), scale_rel_uncertainty=0.01, edge_sigma_px=1.0)
    # length 40 mm: scale part 0.4 mm, edges sqrt(2)*1*0.1 mm, k = 2.
    expected = COVERAGE_FACTOR * np.hypot(0.4, np.sqrt(2.0) * 0.1)
    assert m.length.uncertainty == pytest.approx(expected)
    assert m.width.uncertainty < m.length.uncertainty


def test_measure_contour_undoes_perspective() -> None:
    """A rectangle seen through a homography is measured in plane units."""
    world = np.array([[0, 0], [70, 0], [70, 20], [0, 20]], dtype=np.float64)
    h_world_to_img = np.array([[6.0, 0.8, 200.0], [0.3, 5.0, 150.0], [0.0008, 0.0011, 1.0]])
    img_pts = cv2.perspectiveTransform(world.reshape(1, -1, 2), h_world_to_img).reshape(-1, 2)
    m = measure_contour(
        img_pts, np.linalg.inv(h_world_to_img), scale_rel_uncertainty=0.0, edge_sigma_px=0.0
    )
    assert m.length.value == pytest.approx(70.0, abs=1e-6)
    assert m.width.value == pytest.approx(20.0, abs=1e-6)


def test_measure_contour_rejects_degenerate() -> None:
    with pytest.raises(ValueError):
        measure_contour(np.zeros((2, 2)), np.eye(3), scale_rel_uncertainty=0.0)
