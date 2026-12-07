"""Typed measurement results: every value travels with its uncertainty."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

COVERAGE_FACTOR = 2.0
"""Coverage factor ``k`` of every reported uncertainty (k = 2, ~95 % if errors are normal)."""


class Quantity(BaseModel):
    """A physical value with its expanded uncertainty (``k = 2``, ~95 %).

    The uncertainty model is still basic (Phase 5); Phase 8 checks statistically
    whether the announced intervals really cover ~95 % of true values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    uncertainty: float = Field(ge=0.0)
    unit: str = "mm"

    def to_text(self, *, ascii_only: bool = False) -> str:
        """Human-readable ``value ± uncertainty unit`` (``+/-`` when ``ascii_only``)."""
        decimals = 1 if self.uncertainty >= 0.1 else 2
        pm = "+/-" if ascii_only else "±"
        return f"{self.value:.{decimals}f} {pm} {self.uncertainty:.{decimals}f} {self.unit}"

    def __str__(self) -> str:
        return self.to_text()


class ObjectMeasurement(BaseModel):
    """Length and width of one segmented object lying on the reference plane."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    length: Quantity
    width: Quantity
    angle_deg: float = Field(description="Orientation of the long side on the reference plane.")
    box_px: tuple[tuple[float, float], ...] = Field(
        description="Minimum oriented box (on the plane) projected back to image pixels.",
    )
    center_px: tuple[float, float]
    area_px: float = Field(ge=0.0)
    touches_border: bool = False
