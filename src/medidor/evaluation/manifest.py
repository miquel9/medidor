"""Ground-truth manifest of an evaluation dataset (photos and short clips).

A manifest is a YAML file next to the media it describes::

    name: real_v1
    objects:                      # test objects measured with a digital caliper
      pila_aa:
        description: Pila AA Duracell
        length_mm: [50.31, 50.28, 50.30]   # several readings -> mean is the truth
        width_mm: [14.21, 14.20, 14.22]
    samples:
      - id: pila_tarjeta_d30_a0
        file: fotos/IMG_0001.jpg            # relative to the manifest
        kind: photo                         # photo | clip
        reference_id: card_id1
        objects: [pila_aa]                  # or {id: pila_aa, center_px: [x, y]}
        conditions: {distance_cm: 30, angle_deg: 0, lighting: natural,
                     background: liso_claro, resolution: completa, device: Pixel 7}

The split (``dev`` / ``test``) can be fixed per sample; otherwise it is derived
from a hash of the sample id, so it never changes when samples are added.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

MEDIA_SUFFIXES_PHOTO = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
MEDIA_SUFFIXES_CLIP = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp"})
CALIPER_SPREAD_WARN_MM = 0.1
"""Caliper readings of one dimension spreading more than this deserve a re-measure."""


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class SampleKind(StrEnum):
    PHOTO = "photo"
    CLIP = "clip"


def _as_readings(value: Any) -> Any:
    if isinstance(value, int | float):
        return [float(value)]
    return value


class GroundTruthObject(BaseModel):
    """A physical object whose true size was measured with a caliper."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    exact: bool = Field(
        default=False,
        description="Truth known exactly (synthetic data): no caliper checks.",
    )
    length_mm: list[float] = Field(min_length=1)
    width_mm: list[float] = Field(min_length=1)

    _normalize = field_validator("length_mm", "width_mm", mode="before")(_as_readings)

    @field_validator("length_mm", "width_mm")
    @classmethod
    def _positive(cls, values: list[float]) -> list[float]:
        if any(v <= 0 for v in values):
            raise ValueError("las medidas deben ser positivas")
        return values

    @property
    def true_length(self) -> float:
        """Mean of the readings of the longer side."""
        return max(_mean(self.length_mm), _mean(self.width_mm))

    @property
    def true_width(self) -> float:
        """Mean of the readings of the shorter side."""
        return min(_mean(self.length_mm), _mean(self.width_mm))

    @property
    def max_spread_mm(self) -> float:
        return max(max(v) - min(v) for v in (self.length_mm, self.width_mm))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


class Conditions(BaseModel):
    """Capture conditions; every field is optional and becomes a grouping axis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    distance_cm: float | None = None
    angle_deg: float | None = None
    lighting: str | None = None
    background: str | None = None
    resolution: str | None = None
    device: str | None = None

    def levels(self) -> dict[str, str]:
        """Non-empty conditions as printable levels (``30`` rather than ``30.0``)."""
        out: dict[str, str] = {}
        for key, value in self.model_dump(exclude_none=True).items():
            out[key] = f"{value:g}" if isinstance(value, float) else str(value)
        return out


class ObjectRef(BaseModel):
    """Which test object appears in a sample, with an optional position hint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    center_px: tuple[float, float] | None = Field(
        default=None,
        description="Approximate centre in the image (px). Recommended when several "
        "objects of similar size share the photo.",
    )


class Sample(BaseModel):
    """One photo or clip of the evaluation set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    file: str
    kind: SampleKind = SampleKind.PHOTO
    split: Split | None = None
    reference_id: str = "card_id1"
    roi: tuple[int, int, int, int] | None = None
    objects: list[ObjectRef] = Field(min_length=1)
    conditions: Conditions = Conditions()
    notes: str = ""

    @field_validator("objects", mode="before")
    @classmethod
    def _accept_plain_ids(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"id": v} if isinstance(v, str) else v for v in value]
        return value

    def resolved_split(self, test_fraction: float) -> Split:
        """Explicit split, or a stable hash-based one (same id -> same split, always)."""
        if self.split is not None:
            return self.split
        digest = hashlib.sha256(self.id.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / 2**32
        return Split.TEST if bucket < test_fraction else Split.DEV


class Manifest(BaseModel):
    """A whole evaluation dataset: test objects plus the samples that show them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    version: int = 1
    test_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    objects: dict[str, GroundTruthObject]
    samples: list[Sample]

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @model_validator(mode="after")
    def _consistent(self) -> Manifest:
        seen: set[str] = set()
        for sample in self.samples:
            if sample.id in seen:
                raise ValueError(f"id de muestra repetido: '{sample.id}'")
            seen.add(sample.id)
            for ref in sample.objects:
                if ref.id not in self.objects:
                    raise ValueError(
                        f"la muestra '{sample.id}' usa un objeto desconocido '{ref.id}'"
                    )
            if sample.kind == SampleKind.CLIP and len(sample.objects) != 1:
                raise ValueError(f"el clip '{sample.id}' debe mostrar exactamente un objeto")
        return self

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def with_base_dir(self, base_dir: Path) -> Manifest:
        self._base_dir = base_dir
        return self

    def media_path(self, sample: Sample) -> Path:
        return self._base_dir / sample.file

    def select(self, splits: set[Split]) -> list[Sample]:
        return [s for s in self.samples if s.resolved_split(self.test_fraction) in splits]


def load_manifest(path: str | Path) -> Manifest:
    """Load and validate a manifest; media paths resolve relative to its folder."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el manifiesto: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: el manifiesto debe ser un mapa YAML")
    return Manifest.model_validate(data).with_base_dir(path.parent.resolve())


def dump_manifest(manifest: Manifest, path: str | Path) -> None:
    """Write a manifest as YAML (used by the synthetic generator)."""
    data = manifest.model_dump(mode="json", exclude_none=True, exclude_defaults=False)
    for sample in data["samples"]:
        if not sample.get("notes"):
            sample.pop("notes", None)
    Path(path).write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8"
    )


def check_manifest(manifest: Manifest, known_reference_ids: set[str]) -> list[str]:
    """Problems that do not prevent loading but would spoil an evaluation."""
    problems: list[str] = []
    for obj_id, obj in manifest.objects.items():
        if obj.exact:
            continue
        if obj.max_spread_mm > CALIPER_SPREAD_WARN_MM:
            problems.append(
                f"objeto '{obj_id}': las lecturas del calibre varían "
                f"{obj.max_spread_mm:.2f} mm (> {CALIPER_SPREAD_WARN_MM} mm); vuelve a medirlo"
            )
        if len(obj.length_mm) < 3 or len(obj.width_mm) < 3:
            problems.append(f"objeto '{obj_id}': se recomiendan al menos 3 lecturas por medida")
    used = {ref.id for s in manifest.samples for ref in s.objects}
    for obj_id in sorted(set(manifest.objects) - used):
        problems.append(f"objeto '{obj_id}': no aparece en ninguna muestra")
    for sample in manifest.samples:
        media = manifest.media_path(sample)
        if not media.is_file():
            problems.append(f"muestra '{sample.id}': no existe el fichero {media}")
        suffixes = MEDIA_SUFFIXES_CLIP if sample.kind == SampleKind.CLIP else MEDIA_SUFFIXES_PHOTO
        if media.suffix.lower() not in suffixes:
            problems.append(
                f"muestra '{sample.id}': la extensión '{media.suffix}' no parece de tipo "
                f"{sample.kind.value}"
            )
        if sample.reference_id not in known_reference_ids:
            problems.append(
                f"muestra '{sample.id}': referencia desconocida '{sample.reference_id}'"
            )
    n_test = len(manifest.select({Split.TEST}))
    if manifest.samples and n_test == 0:
        problems.append("no hay ninguna muestra en el conjunto de test")
    return problems
