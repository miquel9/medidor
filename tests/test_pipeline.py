"""End-to-end tests of the core contract ``measure_image`` on synthetic scenes."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from medidor.catalog import Catalog, load_catalog
from medidor.detection import detect_circles
from medidor.pipeline import circle_affine_homography, draw_result, measure_image
from tests.scenes import (
    card_and_object_scene,
    draw_circle_mm,
    draw_rect_mm,
    table_photo_scene,
    warp_perspective,
)


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return load_catalog()


def _within(value: float, truth: float, uncertainty: float) -> bool:
    return abs(value - truth) <= uncertainty


@pytest.mark.parametrize("angle", [0.0, 30.0])
def test_top_down_card_measures_object(catalog: Catalog, angle: float) -> None:
    img = card_and_object_scene((60.0, 30.0), object_angle_deg=angle)
    result = measure_image(img, catalog.references, reference_id="card_id1")

    assert result.ok
    assert result.reference is not None and result.reference.reference_id == "card_id1"
    obj = result.objects[0]
    assert obj.length.value == pytest.approx(60.0, abs=0.4)
    assert obj.width.value == pytest.approx(30.0, abs=0.4)
    assert _within(obj.length.value, 60.0, obj.length.uncertainty)
    assert _within(obj.width.value, 30.0, obj.width.uncertainty)
    assert result.elapsed_ms > 0.0
    assert result.image_size == (1400, 1000)


def test_perspective_is_corrected_by_homography(catalog: Catalog) -> None:
    img = warp_perspective(card_and_object_scene((60.0, 30.0)))
    result = measure_image(img, catalog.references, reference_id="card_id1")
    assert result.ok
    obj = result.objects[0]
    assert obj.length.value == pytest.approx(60.0, abs=0.6)
    assert obj.width.value == pytest.approx(30.0, abs=0.6)


def test_grayscale_frame_gives_same_result(catalog: Catalog) -> None:
    """Live frames may arrive as the Y plane only; results must not change."""
    img = card_and_object_scene((60.0, 30.0))
    gray = np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    r_bgr = measure_image(img, catalog.references, reference_id="card_id1")
    r_gray = measure_image(gray, catalog.references, reference_id="card_id1")
    assert r_gray.objects[0].length.value == pytest.approx(r_bgr.objects[0].length.value, abs=0.05)


def test_pipeline_is_deterministic(catalog: Catalog) -> None:
    img = card_and_object_scene((45.0, 45.0))
    a = measure_image(img, catalog.references, reference_id="card_id1")
    b = measure_image(img, catalog.references, reference_id="card_id1")
    assert a.model_dump(exclude={"elapsed_ms"}) == b.model_dump(exclude={"elapsed_ms"})


def test_coin_reference(catalog: Catalog) -> None:
    img = np.full((1000, 1400, 3), 228, dtype=np.uint8)
    draw_circle_mm(img, (300.4, 300.7), 25.75, 6.0, (60, 140, 190))
    draw_rect_mm(img, (700.0, 500.0), (50.0, 20.0), 6.0, (40, 40, 40))
    result = measure_image(img, catalog.references, reference_id="coin_eur_2")
    assert result.ok
    assert result.objects[0].length.value == pytest.approx(50.0, abs=0.5)
    assert result.objects[0].width.value == pytest.approx(20.0, abs=0.5)


def test_auto_reference_prefers_best_aspect_match(catalog: Catalog) -> None:
    """A 2:1 object must not steal the reference role from a true ID-1 card."""
    img = card_and_object_scene((60.0, 30.0))
    result = measure_image(img, catalog.references)
    assert result.reference is not None and result.reference.reference_id == "card_id1"
    assert any("automáticamente" in w for w in result.warnings)


def test_missing_reference_reports_warning(catalog: Catalog) -> None:
    img = np.full((600, 800, 3), 228, dtype=np.uint8)
    result = measure_image(img, catalog.references, reference_id="card_id1")
    assert not result.ok
    assert result.reference is None and result.objects == ()
    assert result.warnings


def test_unknown_reference_raises(catalog: Catalog) -> None:
    with pytest.raises(KeyError):
        measure_image(np.zeros((10, 10, 3), np.uint8), catalog.references, reference_id="nope")


def test_roi_uses_grabcut(catalog: Catalog) -> None:
    img = card_and_object_scene((60.0, 30.0))
    result = measure_image(
        img, catalog.references, reference_id="card_id1", roi_px=(670, 490, 370, 210)
    )
    assert len(result.objects) == 1
    assert result.objects[0].length.value == pytest.approx(60.0, abs=1.5)


def test_circle_affine_homography_maps_ellipse_to_circle() -> None:
    center, axes, angle, diameter = (400.0, 300.0), (200.0, 120.0), 30.0, 25.0
    h = circle_affine_homography(center, axes, angle, diameter)
    t = np.deg2rad(angle)
    major_dir = np.array([np.cos(t), np.sin(t)])
    minor_dir = np.array([-np.sin(t), np.cos(t)])
    pts = np.array(
        [center + 100.0 * major_dir, center - 100.0 * major_dir, center + 60.0 * minor_dir],
        dtype=np.float64,
    )
    world = cv2.perspectiveTransform(pts.reshape(1, -1, 2), h).reshape(-1, 2)
    assert np.linalg.norm(world[0] - world[1]) == pytest.approx(diameter)
    assert np.linalg.norm(world[2]) == pytest.approx(diameter / 2.0)


def test_detected_ellipse_angle_refers_to_major_axis() -> None:
    img = np.full((600, 800, 3), 230, dtype=np.uint8)
    cv2.ellipse(img, (400, 300), (150, 80), 30, 0, 360, (40, 40, 40), -1, cv2.LINE_AA)
    det = detect_circles(img, min_circularity=0.5)[0]
    assert det.axes is not None
    assert det.axes[0] == pytest.approx(300.0, abs=3.0)
    assert det.angle_deg == pytest.approx(30.0, abs=2.0)


def test_draw_result_returns_annotated_copy(catalog: Catalog) -> None:
    img = card_and_object_scene((60.0, 30.0))
    result = measure_image(img, catalog.references, reference_id="card_id1")
    out = draw_result(img, result)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)
    gray_out = draw_result(np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), np.uint8), result)
    assert gray_out.ndim == 3


@pytest.mark.parametrize("shadow", [None, (9.0, 7.0), (-6.0, 10.0)])
def test_real_like_photo_rounded_card_and_cast_shadow(
    catalog: Catalog, shadow: tuple[float, float] | None
) -> None:
    """Rounded card corners and cast shadows must not bias the measurement.

    Reproduces the first real photo: a bank card (rounded corners, thin edge
    shadow) gave a ~4 % scale error, and the object's shadow was measured as
    part of the object (+7 mm).
    """
    img = table_photo_scene((60.0, 30.0), object_shadow=shadow)
    result = measure_image(img, catalog.references, reference_id="card_id1")
    assert result.ok
    obj = result.objects[0]
    assert obj.length.value == pytest.approx(60.0, abs=0.4)
    assert obj.width.value == pytest.approx(30.0, abs=0.4)


def test_dark_object_is_not_mistaken_for_a_shadow(catalog: Catalog) -> None:
    img = table_photo_scene((50.0, 25.0), object_color=(30, 32, 35), object_shadow=None)
    result = measure_image(img, catalog.references, reference_id="card_id1")
    obj = result.objects[0]
    assert obj.length.value == pytest.approx(50.0, abs=0.5)
    assert obj.width.value == pytest.approx(25.0, abs=0.5)
