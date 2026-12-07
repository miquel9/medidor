"""Temporal smoothing of per-frame results for the live camera mode.

The per-frame pipeline is stateless; this module holds the only state of the
live mode: which object is being tracked, a short history of its measurements
and whether the value has become stable enough to trust and freeze.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from pydantic import BaseModel, ConfigDict

from medidor.measure.models import ObjectMeasurement, Quantity
from medidor.pipeline import MeasurementResult


class LiveState(BaseModel):
    """Smoothed measurement of the tracked object after the latest frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    length: Quantity | None = None
    width: Quantity | None = None
    reference_id: str | None = None
    frames_used: int = 0
    stable: bool = False
    relative_spread: float | None = None
    message: str = ""


def _robust_rel_spread(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    if med <= 0.0:
        return math.inf
    mad = float(np.median(np.abs(arr - med)))
    return 1.4826 * mad / med


class MeasurementSmoother:
    """Track the main object across frames and report a median-smoothed measurement.

    Args:
        window: Number of recent frames kept.
        min_frames: Frames required before a value can be declared stable.
        stable_rel_spread: Maximum robust relative spread (MAD-based) of the
            recent lengths/widths to call the measurement stable.
        max_missing: Consecutive frames without a measurement before resetting.
        max_jump_px: If the tracked object's centre jumps more than this, the
            history is considered to belong to another object and is reset.
    """

    def __init__(
        self,
        *,
        window: int = 15,
        min_frames: int = 5,
        stable_rel_spread: float = 0.01,
        max_missing: int = 10,
        max_jump_px: float = 80.0,
    ) -> None:
        self.window = window
        self.min_frames = min_frames
        self.stable_rel_spread = stable_rel_spread
        self.max_missing = max_missing
        self.max_jump_px = max_jump_px
        self._history: deque[ObjectMeasurement] = deque(maxlen=window)
        self._missing = 0
        self._reference_id: str | None = None

    def reset(self) -> None:
        """Forget the tracked object (e.g. when the user points elsewhere)."""
        self._history.clear()
        self._missing = 0
        self._reference_id = None

    def _pick(self, objects: tuple[ObjectMeasurement, ...]) -> ObjectMeasurement:
        if not self._history:
            return objects[0]  # largest object
        last = self._history[-1].center_px
        return min(
            objects,
            key=lambda o: math.hypot(o.center_px[0] - last[0], o.center_px[1] - last[1]),
        )

    def update(self, result: MeasurementResult) -> LiveState:
        """Feed the result of a new frame and get the smoothed state."""
        if not result.objects or result.reference is None:
            self._missing += 1
            if self._missing > self.max_missing:
                self.reset()
            return self._state(
                "Buscando referencia..." if result.reference is None else "Buscando objeto..."
            )

        self._missing = 0
        if result.reference.reference_id != self._reference_id:
            self._history.clear()
            self._reference_id = result.reference.reference_id

        obj = self._pick(result.objects)
        if self._history:
            last = self._history[-1].center_px
            if math.hypot(obj.center_px[0] - last[0], obj.center_px[1] - last[1]) > (
                self.max_jump_px
            ):
                self._history.clear()
        self._history.append(obj)
        return self._state("")

    def _state(self, message: str) -> LiveState:
        if not self._history:
            return LiveState(message=message, reference_id=self._reference_id)

        lengths = [o.length.value for o in self._history]
        widths = [o.width.value for o in self._history]
        spread = max(_robust_rel_spread(lengths), _robust_rel_spread(widths))
        stable = len(self._history) >= self.min_frames and spread <= self.stable_rel_spread

        # Averaging frames reduces random (edge) noise but not the systematic part
        # (reference tolerance, plane assumption), so keep the per-frame uncertainty
        # median as a conservative estimate. Phase 8 refines this.
        def _q(values: list[float], uncs: list[float]) -> Quantity:
            return Quantity(value=float(np.median(values)), uncertainty=float(np.median(uncs)))

        if not message:
            message = "Medida estable" if stable else "Estabilizando... no muevas el móvil"
        return LiveState(
            length=_q(lengths, [o.length.uncertainty for o in self._history]),
            width=_q(widths, [o.width.uncertainty for o in self._history]),
            reference_id=self._reference_id,
            frames_used=len(self._history),
            stable=stable,
            relative_spread=spread,
            message=message,
        )
