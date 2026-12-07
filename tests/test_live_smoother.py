"""Tests for the live-mode temporal smoother (pure logic, no camera)."""

from __future__ import annotations

import numpy as np

from medidor.catalog import Shape
from medidor.detection import Detection
from medidor.live import MeasurementSmoother
from medidor.measure import ObjectMeasurement, Quantity
from medidor.pipeline import MeasurementResult

_REF = Detection(
    shape=Shape.RECTANGLE,
    confidence=1.0,
    area_px=1000.0,
    aspect_ratio=1.586,
    reference_id="card_id1",
    corners=((0, 0), (10, 0), (10, 6), (0, 6)),
)


def _obj(
    length: float, width: float, center: tuple[float, float] = (500.0, 400.0)
) -> ObjectMeasurement:
    return ObjectMeasurement(
        length=Quantity(value=length, uncertainty=0.5),
        width=Quantity(value=width, uncertainty=0.4),
        angle_deg=0.0,
        box_px=((0, 0), (1, 0), (1, 1), (0, 1)),
        center_px=center,
        area_px=100.0,
    )


def _result(*objects: ObjectMeasurement, reference: Detection | None = _REF) -> MeasurementResult:
    return MeasurementResult(
        reference=reference, objects=objects, image_size=(1000, 800), elapsed_ms=1.0
    )


def test_becomes_stable_with_consistent_frames() -> None:
    sm = MeasurementSmoother(min_frames=5)
    states = [sm.update(_result(_obj(60.0, 30.0))) for _ in range(6)]
    assert not states[2].stable
    final = states[-1]
    assert final.stable
    assert final.length is not None and final.length.value == 60.0
    assert final.frames_used == 6
    assert final.reference_id == "card_id1"


def test_median_rejects_outlier_frames() -> None:
    sm = MeasurementSmoother()
    for value in [60.0, 60.1, 59.9, 75.0, 60.0, 60.05, 59.95]:
        state = sm.update(_result(_obj(value, 30.0)))
    assert state.length is not None
    assert abs(state.length.value - 60.0) < 0.1


def test_noisy_measurements_are_not_stable() -> None:
    rng = np.random.default_rng(0)
    sm = MeasurementSmoother(stable_rel_spread=0.01)
    for _ in range(15):
        state = sm.update(_result(_obj(60.0 + rng.normal(0, 3.0), 30.0)))
    assert not state.stable


def test_tracks_nearest_object_not_largest() -> None:
    sm = MeasurementSmoother()
    sm.update(_result(_obj(40.0, 20.0, center=(100.0, 100.0))))
    state = sm.update(
        _result(_obj(90.0, 50.0, center=(700.0, 600.0)), _obj(40.2, 20.0, center=(104.0, 99.0)))
    )
    assert state.length is not None and state.length.value < 41.0
    assert state.frames_used == 2


def test_resets_after_losing_reference() -> None:
    sm = MeasurementSmoother(max_missing=2)
    sm.update(_result(_obj(60.0, 30.0)))
    lost = [sm.update(_result(reference=None)) for _ in range(3)]
    assert lost[0].length is not None  # brief dropouts keep the last value
    assert lost[0].message.startswith("Buscando referencia")
    assert lost[-1].length is None and lost[-1].frames_used == 0


def test_jump_to_other_object_resets_history() -> None:
    sm = MeasurementSmoother(max_jump_px=50.0)
    for _ in range(5):
        sm.update(_result(_obj(60.0, 30.0, center=(100.0, 100.0))))
    state = sm.update(_result(_obj(20.0, 10.0, center=(800.0, 700.0))))
    assert state.frames_used == 1
    assert state.length is not None and state.length.value == 20.0
