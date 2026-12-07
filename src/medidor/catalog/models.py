"""Pydantic models for normalized reference objects in the catalog."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Shape(StrEnum):
    """Supported geometric shapes for reference objects."""

    RECTANGLE = "rectangle"
    CIRCLE = "circle"
    POLYGON = "polygon"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    BOX = "box"


class Category(StrEnum):
    """Catalog categories for reference objects."""

    CARD = "card"
    COIN = "coin"
    BANKNOTE = "banknote"
    PAPER = "paper"
    MISC = "misc"


class Dimensions(BaseModel):
    """Physical dimensions in millimeters (all values must be strictly positive)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: float | None = Field(default=None, gt=0)
    height: float | None = Field(default=None, gt=0)
    length: float | None = Field(default=None, gt=0)
    diameter: float | None = Field(default=None, gt=0)
    hole_diameter: float | None = Field(default=None, gt=0)


class Source(BaseModel):
    """Official standard or verified source backing a reference's dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    url: str | None = None
    verified_with_caliper: bool = False

    @field_validator("name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source name must not be empty")
        return cleaned


class Reference(BaseModel):
    """A single normalized reference object entry in the catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=1)
    category: Category
    currency: str | None = Field(
        default=None, pattern=r"^[A-Z]{3}$", description="ISO 4217 code (coins, banknotes)."
    )
    shape: Shape
    dimensions_mm: Dimensions
    tolerance_mm: float = Field(
        gt=0,
        description="Mandatory manufacturing/measurement tolerance in millimeters.",
    )
    source: Source = Field(
        description="Mandatory official standard or documented source.",
    )
    aspect_ratio: float | None = Field(default=None, gt=0)
    auto_detect: bool = Field(
        default=True,
        description="Try it in automatic reference mode. Off for loosely normalised "
        "objects whose shape collides with better references (business cards...).",
    )
    sides: int | None = Field(default=None, ge=3)
    notes: str | None = None

    @field_validator("source", mode="before")
    @classmethod
    def _coerce_source(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        return value

    @model_validator(mode="after")
    def _validate_shape_dimensions(self) -> Reference:
        dims = self.dimensions_mm

        if self.shape == Shape.RECTANGLE:
            if dims.width is None or dims.height is None:
                raise ValueError("rectangle requires both 'width' and 'height' in dimensions_mm")
            expected_ratio = max(dims.width, dims.height) / min(dims.width, dims.height)
            if self.aspect_ratio is None:
                object.__setattr__(self, "aspect_ratio", round(expected_ratio, 4))
            elif abs(self.aspect_ratio - expected_ratio) > 0.02:
                raise ValueError(
                    f"aspect_ratio {self.aspect_ratio} does not match "
                    f"dimensions ({expected_ratio:.3f})"
                )
        elif self.shape in (Shape.CIRCLE, Shape.SPHERE):
            if dims.diameter is None:
                raise ValueError(f"{self.shape.value} requires 'diameter' in dimensions_mm")
        elif self.shape == Shape.POLYGON:
            if dims.diameter is None or self.sides is None:
                raise ValueError("polygon requires 'diameter' in dimensions_mm and 'sides'")
        elif self.shape == Shape.CYLINDER:
            if dims.diameter is None or dims.height is None:
                raise ValueError("cylinder requires 'diameter' and 'height' in dimensions_mm")
        elif self.shape == Shape.BOX and (
            dims.length is None or dims.width is None or dims.height is None
        ):
            raise ValueError("box requires 'length', 'width', and 'height' in dimensions_mm")

        return self
