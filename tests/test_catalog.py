"""Tests for the reference catalog Pydantic models and YAML loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from medidor.catalog import (
    Catalog,
    CatalogError,
    Category,
    Shape,
    load_catalog,
    load_catalog_file,
)


def test_load_default_catalog_succeeds() -> None:
    """The repository catalog/ directory loads cleanly with unique IDs."""
    catalog = load_catalog()
    assert len(catalog) >= 35

    card = catalog.by_id("card_id1")
    assert card.shape == Shape.RECTANGLE
    assert card.dimensions_mm.width == pytest.approx(85.60)
    assert card.dimensions_mm.height == pytest.approx(53.98)
    assert card.source.name == "ISO/IEC 7810"

    coin = catalog.by_id("coin_eur_2")
    assert coin.shape == Shape.CIRCLE
    assert coin.dimensions_mm.diameter == pytest.approx(25.75)

    cards = catalog.by_category(Category.CARD)
    assert any(ref.id == "card_id1" for ref in cards)

    rectangles = catalog.by_shape(Shape.RECTANGLE)
    assert any(ref.id == "paper_a4" for ref in rectangles)
    assert all(ref.shape == Shape.RECTANGLE for ref in rectangles)


def test_rectangle_auto_computes_aspect_ratio(tmp_path: Path) -> None:
    """Rectangles without an explicit aspect_ratio get it computed automatically."""
    yaml_file = tmp_path / "auto_ratio.yaml"
    yaml_file.write_text(
        """
- id: rect_auto
  name: Auto Ratio Rect
  category: card
  shape: rectangle
  dimensions_mm: { width: 100.0, height: 50.0 }
  tolerance_mm: 0.1
  source: "Test Standard"
""".strip(),
        encoding="utf-8",
    )

    refs = load_catalog_file(yaml_file)
    assert refs[0].aspect_ratio == pytest.approx(2.0)


def test_missing_source_raises_catalog_error(tmp_path: Path) -> None:
    """Catalog policy requires every entry to have a non-empty source."""
    yaml_file = tmp_path / "no_source.yaml"
    yaml_file.write_text(
        """
- id: test_card
  name: Test Card
  category: card
  shape: rectangle
  dimensions_mm: { width: 80.0, height: 50.0 }
  tolerance_mm: 0.2
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="source"):
        load_catalog_file(yaml_file)


def test_missing_or_invalid_tolerance_raises_catalog_error(tmp_path: Path) -> None:
    """Catalog policy requires a strictly positive tolerance_mm."""
    yaml_file = tmp_path / "bad_tol.yaml"
    yaml_file.write_text(
        """
- id: test_coin
  name: Test Coin
  category: coin
  shape: circle
  dimensions_mm: { diameter: 20.0 }
  tolerance_mm: 0.0
  source: "Test Standard"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="tolerance_mm"):
        load_catalog_file(yaml_file)


def test_negative_dimension_raises_catalog_error(tmp_path: Path) -> None:
    """Dimensions must be strictly positive."""
    yaml_file = tmp_path / "neg_dim.yaml"
    yaml_file.write_text(
        """
- id: test_coin
  name: Test Coin
  category: coin
  shape: circle
  dimensions_mm: { diameter: -5.0 }
  tolerance_mm: 0.1
  source: "Test Standard"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="diameter"):
        load_catalog_file(yaml_file)


def test_shape_dimension_mismatch_raises_catalog_error(tmp_path: Path) -> None:
    """Shapes must match their provided dimensions."""
    yaml_file = tmp_path / "mismatch.yaml"
    yaml_file.write_text(
        """
- id: bad_rect
  name: Bad Rect
  category: card
  shape: rectangle
  dimensions_mm: { diameter: 25.0 }
  tolerance_mm: 0.1
  source: "Test Standard"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="rectangle requires"):
        load_catalog_file(yaml_file)


def test_aspect_ratio_mismatch_raises_catalog_error(tmp_path: Path) -> None:
    """Provided aspect_ratio must be consistent with width and height."""
    yaml_file = tmp_path / "bad_ratio.yaml"
    yaml_file.write_text(
        """
- id: bad_ratio
  name: Bad Ratio
  category: card
  shape: rectangle
  dimensions_mm: { width: 100.0, height: 50.0 }
  aspect_ratio: 1.2
  tolerance_mm: 0.1
  source: "Test Standard"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="aspect_ratio"):
        load_catalog_file(yaml_file)


def test_duplicate_ids_raise_catalog_error(tmp_path: Path) -> None:
    """Duplicate IDs across files must fail catalog loading."""
    entry = """
- id: dup_item
  name: Item
  category: coin
  shape: circle
  dimensions_mm: { diameter: 20.0 }
  tolerance_mm: 0.1
  source: "Test Standard"
""".strip()
    (tmp_path / "a.yaml").write_text(entry, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(entry, encoding="utf-8")

    with pytest.raises(CatalogError, match="Duplicate reference id 'dup_item'"):
        load_catalog(tmp_path)


def test_catalog_empty_list_raises_when_no_files(tmp_path: Path) -> None:
    """An empty catalog directory raises CatalogError."""
    with pytest.raises(CatalogError, match="No YAML catalog files"):
        load_catalog(tmp_path)


def test_catalog_by_id_missing_raises_key_error() -> None:
    """Looking up a non-existent ID raises KeyError."""
    catalog = Catalog([])
    with pytest.raises(KeyError):
        catalog.by_id("unknown")
