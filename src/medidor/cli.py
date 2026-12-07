"""Command line interface.

Examples::

    medidor medir foto.jpg --ref card_id1 -o foto_medida.jpg
    medidor medir foto.jpg --ref coin_eur_2 --roi 820,400,300,200 --json
    medidor vivo --camara 0
    medidor vivo --camara http://192.168.1.40:8080/video --ref card_id1
    medidor referencias --categoria coin
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2

from medidor import __version__
from medidor.calibration.image_io import load_image_bgr
from medidor.catalog.loader import Catalog, CatalogError, load_catalog
from medidor.measure.models import COVERAGE_FACTOR
from medidor.pipeline import MeasurementResult, draw_result, measure_image

DEFAULT_REFERENCE = "card_id1"
EXIT_OK, EXIT_NOT_MEASURED, EXIT_ERROR = 0, 1, 2


def _parse_roi(text: str) -> tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(v) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("La ROI debe ser x,y,ancho,alto en píxeles") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("El ancho y el alto de la ROI deben ser positivos")
    return x, y, w, h


def _resolve_ref(value: str) -> str | None:
    return None if value == "auto" else value


def _print_result(result: MeasurementResult, catalog: Catalog) -> None:
    if result.reference is not None and result.reference.reference_id is not None:
        ref = catalog.by_id(result.reference.reference_id)
        print(f"Referencia: {ref.name} ({ref.id}), confianza {result.reference.confidence:.2f}")
        if result.scale is not None:
            print(
                f"Escala: {result.scale.mm_per_px:.4f} mm/px "
                f"(± {result.scale.uncertainty_mm_per_px * COVERAGE_FACTOR:.4f})"
            )
    for idx, obj in enumerate(result.objects, start=1):
        print(f"Objeto #{idx}:  largo {obj.length}   ancho {obj.width}")
    for warning in result.warnings:
        print(f"Aviso: {warning}")
    print(
        f"(Incertidumbre expandida k={COVERAGE_FACTOR:g}, ~95 %. "
        f"Procesado en {result.elapsed_ms:.0f} ms)"
    )


def _cmd_medir(args: argparse.Namespace, catalog: Catalog) -> int:
    image = load_image_bgr(args.foto)
    result = measure_image(
        image,
        catalog.references,
        reference_id=_resolve_ref(args.ref),
        roi_px=args.roi,
        max_objects=args.max_objetos,
    )
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        _print_result(result, catalog)

    if args.salida is not None:
        annotated = draw_result(image, result)
        if not cv2.imwrite(str(args.salida), annotated):
            print(f"Error: no se pudo escribir {args.salida}", file=sys.stderr)
            return EXIT_ERROR
        if not args.json:
            print(f"Imagen anotada: {args.salida}")
    return EXIT_OK if result.ok else EXIT_NOT_MEASURED


def _cmd_vivo(args: argparse.Namespace, catalog: Catalog) -> int:
    from medidor.live.viewer import run_live

    source: int | str = int(args.camara) if args.camara.isdigit() else args.camara
    run_live(
        source,
        catalog.references,
        reference_id=_resolve_ref(args.ref),
        max_dimension=args.max_dim,
        save_dir=args.capturas,
    )
    return EXIT_OK


def _cmd_referencias(args: argparse.Namespace, catalog: Catalog) -> int:
    refs = catalog.by_category(args.categoria) if args.categoria else catalog.references
    for ref in refs:
        dims = ref.dimensions_mm.model_dump(exclude_none=True)
        dims_txt = " × ".join(f"{v:g}" for v in dims.values())
        print(f"{ref.id:<24} {ref.name:<40} {dims_txt} mm  (±{ref.tolerance_mm:g})")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medidor",
        description="Mide objetos usando como referencia objetos de tamaño normalizado.",
    )
    parser.add_argument("--version", action="version", version=f"medidor {__version__}")
    parser.add_argument(
        "--catalogo", type=Path, default=None, help="Carpeta del catálogo YAML a usar."
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    ref_help = (
        f"ID de la referencia del catálogo (por defecto {DEFAULT_REFERENCE}); "
        "'auto' prueba todas las rectangulares."
    )

    medir = sub.add_parser("medir", help="Mide los objetos de una foto.")
    medir.add_argument("foto", type=Path, help="Ruta de la foto.")
    medir.add_argument("--ref", default=DEFAULT_REFERENCE, help=ref_help)
    medir.add_argument(
        "--roi",
        type=_parse_roi,
        default=None,
        help="Zona del objeto a medir x,y,ancho,alto (px); usa GrabCut.",
    )
    medir.add_argument("--max-objetos", type=int, default=5, help="Máximo de objetos a medir.")
    medir.add_argument("-o", "--salida", type=Path, default=None, help="Guarda la foto anotada.")
    medir.add_argument("--json", action="store_true", help="Salida en JSON.")

    vivo = sub.add_parser("vivo", help="Mide en directo con una webcam o la cámara del móvil.")
    vivo.add_argument(
        "--camara",
        default="0",
        help="Índice de webcam (0, 1...) o URL de vídeo (p. ej. http://IP:8080/video).",
    )
    vivo.add_argument("--ref", default=DEFAULT_REFERENCE, help=ref_help)
    vivo.add_argument(
        "--max-dim", type=int, default=960, help="Resolución de trabajo (lado mayor, px)."
    )
    vivo.add_argument(
        "--capturas", type=Path, default=Path("capturas"), help="Carpeta donde guardar con 's'."
    )

    refs = sub.add_parser("referencias", help="Lista las referencias del catálogo.")
    refs.add_argument("--categoria", default=None, help="card, coin, banknote, paper, misc.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        catalog = load_catalog(args.catalogo)
        if getattr(args, "ref", None) not in (None, "auto"):
            catalog.by_id(args.ref)
        if args.comando == "medir":
            return _cmd_medir(args, catalog)
        if args.comando == "vivo":
            return _cmd_vivo(args, catalog)
        return _cmd_referencias(args, catalog)
    except KeyError as exc:
        print(f"Error: referencia desconocida {exc}. Mira 'medidor referencias'.", file=sys.stderr)
    except (FileNotFoundError, ValueError, CatalogError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
