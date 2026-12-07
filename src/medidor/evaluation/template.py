"""Build a manifest skeleton from a folder of photos/clips (``medidor eval plantilla``).

If files follow the naming convention of the capture protocol, conditions are
filled in automatically, e.g. ``pila_card_id1_d30_a15_natural_liso_claro.jpg``:

- ``d<num>``  distance in cm, ``a<num>`` angle in degrees;
- lighting: ``natural``, ``calida``, ``poca_luz``;
- background: ``liso_claro``, ``liso_oscuro``, ``textura``;
- a catalog reference id (``card_id1``, ``coin_eur_2``...) anywhere in the name.

Everything not recognised is left as ``TODO`` for the user to complete.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import yaml

from medidor.evaluation.manifest import MEDIA_SUFFIXES_CLIP, MEDIA_SUFFIXES_PHOTO

LIGHTINGS = ("poca_luz", "natural", "calida")
BACKGROUNDS = ("liso_claro", "liso_oscuro", "textura")


def parse_conditions(stem: str, reference_ids: Iterable[str] = ()) -> dict[str, object]:
    """Conditions encoded in a file name (see module docstring)."""
    out: dict[str, object] = {}
    lower = stem.lower()
    if m := re.search(r"(?:^|_)d(\d+(?:\.\d+)?)(?=_|$)", lower):
        out["distance_cm"] = float(m.group(1))
    if m := re.search(r"(?:^|_)a(\d+(?:\.\d+)?)(?=_|$)", lower):
        out["angle_deg"] = float(m.group(1))
    for key, words in (("lighting", LIGHTINGS), ("background", BACKGROUNDS)):
        for word in words:
            if re.search(rf"(?:^|_){word}(?=_|$)", lower):
                out[key] = word
                break
    for ref in sorted(reference_ids, key=len, reverse=True):
        if re.search(rf"(?:^|_){re.escape(ref.lower())}(?=_|$)", lower):
            out["reference_id"] = ref
            break
    return out


def manifest_template(folder: str | Path, reference_ids: Iterable[str] = ()) -> str:
    """YAML text of a manifest listing every photo/clip found under ``folder``."""
    root = Path(folder)
    refs = list(reference_ids)
    samples: list[dict[str, object]] = []
    media = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES_PHOTO | MEDIA_SUFFIXES_CLIP
    )
    for path in media:
        parsed = parse_conditions(path.stem, refs)
        conditions = {k: v for k, v in parsed.items() if k != "reference_id"}
        for key in ("distance_cm", "angle_deg", "lighting", "background"):
            conditions.setdefault(key, "TODO")
        conditions.setdefault("resolution", "completa")
        conditions.setdefault("device", "TODO")
        samples.append(
            {
                "id": path.stem,
                "file": path.relative_to(root).as_posix(),
                "kind": "clip" if path.suffix.lower() in MEDIA_SUFFIXES_CLIP else "photo",
                "reference_id": parsed.get("reference_id", "card_id1"),
                "objects": ["TODO_objeto"],
                "conditions": conditions,
            }
        )
    data = {
        "name": root.name or "dataset",
        "objects": {
            "TODO_objeto": {
                "description": "Describe el objeto y cómo lo mediste",
                "length_mm": [0.0, 0.0, 0.0],
                "width_mm": [0.0, 0.0, 0.0],
            }
        },
        "samples": samples,
    }
    header = (
        "# Manifiesto generado por 'medidor eval plantilla'. Completa los TODO,\n"
        "# rellena las lecturas del calibre y valida con 'medidor eval validar'.\n"
    )
    return header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100)
