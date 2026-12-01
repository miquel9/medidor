"""YAML catalog loader and validator."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from medidor.catalog.models import Category, Reference, Shape

_YamlLoader: type[yaml.SafeLoader] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class CatalogError(ValueError):
    """Raised when a catalog YAML file is malformed or violates catalog policy."""


class Catalog:
    """Validated collection of reference objects indexed by ID, category, and shape."""

    def __init__(self, references: list[Reference]) -> None:
        self._references: tuple[Reference, ...] = tuple(references)
        self._by_id: dict[str, Reference] = {}
        by_category: dict[Category, list[Reference]] = defaultdict(list)
        by_shape: dict[Shape, list[Reference]] = defaultdict(list)

        for ref in self._references:
            if ref.id in self._by_id:
                raise CatalogError(f"Duplicate reference id '{ref.id}' in catalog")
            self._by_id[ref.id] = ref
            by_category[ref.category].append(ref)
            by_shape[ref.shape].append(ref)

        self._by_category: dict[Category, tuple[Reference, ...]] = {
            k: tuple(v) for k, v in by_category.items()
        }
        self._by_shape: dict[Shape, tuple[Reference, ...]] = {
            k: tuple(v) for k, v in by_shape.items()
        }

    @property
    def references(self) -> tuple[Reference, ...]:
        """Return all references in load order."""
        return self._references

    def by_id(self, ref_id: str) -> Reference:
        """Return a reference by its unique ID or raise KeyError."""
        return self._by_id[ref_id]

    def by_category(self, category: Category | str) -> tuple[Reference, ...]:
        """Return all references matching the given category in O(1)."""
        return self._by_category.get(Category(category), ())

    def by_shape(self, shape: Shape | str) -> tuple[Reference, ...]:
        """Return all references matching the given shape in O(1)."""
        return self._by_shape.get(Shape(shape), ())

    def __len__(self) -> int:
        return len(self._references)

    def __iter__(self) -> Iterator[Reference]:
        return iter(self._references)


def load_catalog_file(path: str | Path) -> list[Reference]:
    """Load and validate reference entries from a single YAML file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Catalog file not found: {file_path}")

    try:
        raw: Any = yaml.load(file_path.read_text(encoding="utf-8"), Loader=_YamlLoader)
    except yaml.YAMLError as exc:
        raise CatalogError(f"Invalid YAML in {file_path.name}: {exc}") from exc

    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CatalogError(f"Catalog file {file_path.name} must contain a YAML list of entries")

    references: list[Reference] = []
    for idx, item in enumerate(raw):
        entry_label = item.get("id", f"index {idx}") if isinstance(item, dict) else f"index {idx}"
        try:
            references.append(Reference.model_validate(item))
        except ValidationError as exc:
            raise CatalogError(
                f"Validation failed in {file_path.name} ({entry_label}): {exc}"
            ) from exc

    return references


def _resolve_default_catalog_dir() -> Path:
    env_dir = os.environ.get("MEDIDOR_CATALOG_DIR")
    if env_dir:
        return Path(env_dir)
    repo_dir = Path(__file__).resolve().parents[3] / "catalog"
    if repo_dir.is_dir():
        return repo_dir
    return Path.cwd() / "catalog"


def load_catalog(catalog_dir: str | Path | None = None) -> Catalog:
    """Load and validate all ``*.yaml`` files in a catalog directory."""
    root = _resolve_default_catalog_dir() if catalog_dir is None else Path(catalog_dir)

    if not root.is_dir():
        raise FileNotFoundError(f"Catalog directory not found: {root}")

    yaml_files = sorted(root.glob("*.yaml"))
    if not yaml_files:
        raise CatalogError(f"No YAML catalog files found in {root}")

    all_refs: list[Reference] = []
    for yaml_file in yaml_files:
        all_refs.extend(load_catalog_file(yaml_file))

    return Catalog(all_refs)
