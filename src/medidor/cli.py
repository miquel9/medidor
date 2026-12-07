"""Command line interface.

Examples::

    medidor medir foto.jpg --ref card_id1 -o foto_medida.jpg
    medidor medir foto.jpg --ref coin_eur_2 --roi 820,400,300,200 --json
    medidor vivo --camara 0
    medidor vivo --camara http://192.168.1.40:8080/video --ref card_id1
    medidor referencias --categoria coin
    medidor eval sintetico
    medidor eval ejecutar data/eval/sintetico/manifest.yaml
    medidor eval plantilla data/eval/real > data/eval/real/manifest.yaml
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
from medidor.catalog.models import Reference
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


def _dims_text(ref: Reference) -> str:
    d = ref.dimensions_mm
    if d.diameter is not None and d.width is None:
        text = f"Ø {d.diameter:g} mm"
        if d.height is not None:
            text += f", alto {d.height:g} mm"
        if d.hole_diameter is not None:
            text += f" (agujero Ø {d.hole_diameter:g})"
        return text
    dims = [v for v in (d.length, d.width, d.height) if v is not None]
    return " × ".join(f"{v:g}" for v in dims) + " mm"


def _cmd_referencias(args: argparse.Namespace, catalog: Catalog) -> int:
    refs = catalog.by_category(args.categoria) if args.categoria else catalog.references
    if args.divisa:
        refs = tuple(r for r in refs if r.currency == args.divisa.upper())
    if args.buscar:
        needle = args.buscar.lower()
        refs = tuple(r for r in refs if needle in r.id or needle in r.name.lower())
    for ref in refs:
        print(f"{ref.id:<24} {ref.name:<44} {_dims_text(ref)}  (±{ref.tolerance_mm:g})")
    return EXIT_OK


def _default_report_dir(name: str, split: str) -> Path:
    return Path("data/eval/resultados") / f"{name}_{split}_v{__version__}"


def _cmd_eval(args: argparse.Namespace, catalog: Catalog) -> int:
    from medidor import evaluation as ev
    from medidor.evaluation import report

    known = {r.id for r in catalog.references}
    if args.accion == "sintetico":
        from medidor.evaluation.synthetic import generate_synthetic_dataset

        print(f"Generando dataset sintético en {args.salida} ...")
        path = generate_synthetic_dataset(
            args.salida, full=not args.rapido, clips=not args.sin_clips, seed=args.semilla
        )
        manifest = ev.load_manifest(path)
        print(f"{len(manifest.samples)} muestras. Manifiesto: {path}")
        return EXIT_OK

    if args.accion == "plantilla":
        from medidor.evaluation.template import manifest_template

        if not args.carpeta.is_dir():
            raise FileNotFoundError(f"No existe la carpeta {args.carpeta}")
        sys.stdout.write(manifest_template(args.carpeta, known))
        return EXIT_OK

    if args.accion == "comparar":
        print(
            report.compare_summaries(
                report.load_summary(args.antes), report.load_summary(args.despues)
            )
        )
        return EXIT_OK

    manifest = ev.load_manifest(args.manifiesto)
    problems = ev.check_manifest(manifest, known)
    if args.accion == "validar":
        n_test = len(manifest.select({ev.Split.TEST}))
        print(
            f"{manifest.name}: {len(manifest.objects)} objetos, {len(manifest.samples)} muestras "
            f"({len(manifest.samples) - n_test} desarrollo / {n_test} test)"
        )
        for problem in problems:
            print(f"Aviso: {problem}")
        print("Manifiesto correcto." if not problems else f"{len(problems)} avisos.")
        return EXIT_OK if not problems else EXIT_NOT_MEASURED

    # ejecutar
    splits = {"dev": {ev.Split.DEV}, "test": {ev.Split.TEST}, "todos": set(ev.Split)}[args.split]
    if ev.Split.TEST in splits and not args.final:
        print(
            "Error: el conjunto de test se reserva para la evaluación final. "
            "Añade --final si de verdad es la evaluación final.",
            file=sys.stderr,
        )
        return EXIT_ERROR
    missing = [p for p in problems if "no existe el fichero" in p]
    if missing:
        for problem in missing:
            print(f"Error: {problem}", file=sys.stderr)
        return EXIT_ERROR
    samples = manifest.select(splits)
    if not samples:
        print("Error: no hay muestras en ese conjunto.", file=sys.stderr)
        return EXIT_ERROR

    def _progress(i: int, n: int, sample: ev.Sample) -> None:
        if not args.silencioso:
            print(f"[{i}/{n}] {sample.id}", file=sys.stderr)

    outcomes = ev.evaluate_manifest(
        manifest,
        samples,
        catalog.references,
        max_clip_frames=args.max_fotogramas,
        progress=_progress,
    )
    split_names = sorted(s.value for s in splits)
    summary = ev.summarize(manifest.name, split_names, outcomes)
    out_dir = args.informe or _default_report_dir(manifest.name, args.split)
    path = report.write_report(summary, out_dir)
    p = summary.photos
    if p.mae_mm is not None:
        print(
            f"Fotos: {p.samples} muestras, {p.failures} fallos; MAE {p.mae_mm:.2f} mm, "
            f"P95 {p.p95_abs_mm:.2f} mm, peor {p.max_abs_mm:.2f} mm, cobertura ±U "
            f"{p.coverage_pct:.0f} %"
        )
    if summary.clips is not None:
        c = summary.clips
        print(
            f"Clips: {c.clips}; MAE fotograma suelto {c.single_frame.mae_mm or 0:.2f} mm vs "
            f"mediana {c.smoothed.mae_mm or 0:.2f} mm; estables {c.stable_clips}/{c.clips}"
        )
    print(f"Informe: {path}")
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
    refs.add_argument("--divisa", default=None, help="Código ISO 4217: EUR, USD, GBP, CHF...")
    refs.add_argument("--buscar", default=None, help="Texto a buscar en el id o el nombre.")

    _add_eval_parser(sub)
    return parser


def _add_eval_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ev = sub.add_parser("eval", help="Evaluación sistemática con un dataset de medidas reales.")
    acc = ev.add_subparsers(dest="accion", required=True)

    sint = acc.add_parser("sintetico", help="Genera el dataset sintético de evaluación.")
    sint.add_argument("--salida", type=Path, default=Path("data/eval/sintetico"))
    sint.add_argument(
        "--rapido", action="store_true", help="Varía un factor cada vez (pocas fotos)."
    )
    sint.add_argument("--sin-clips", action="store_true", help="No genera clips de vídeo.")
    sint.add_argument("--semilla", type=int, default=0)

    val = acc.add_parser("validar", help="Comprueba un manifiesto y sus ficheros.")
    val.add_argument("manifiesto", type=Path)

    run = acc.add_parser("ejecutar", help="Evalúa el algoritmo y genera el informe.")
    run.add_argument("manifiesto", type=Path)
    run.add_argument("--split", choices=["dev", "test", "todos"], default="dev")
    run.add_argument(
        "--final", action="store_true", help="Permite usar el conjunto de test (solo al final)."
    )
    run.add_argument(
        "--informe",
        type=Path,
        default=None,
        help="Carpeta del informe (por defecto data/eval/resultados/<dataset>_<split>_v<versión>).",
    )
    run.add_argument(
        "--max-fotogramas", type=int, default=None, help="Limita los fotogramas por clip."
    )
    run.add_argument("--silencioso", action="store_true", help="Sin progreso por muestra.")

    tpl = acc.add_parser("plantilla", help="Crea un manifiesto a partir de una carpeta de fotos.")
    tpl.add_argument("carpeta", type=Path)

    cmp_ = acc.add_parser("comparar", help="Compara dos evaluaciones (resumen.json o carpeta).")
    cmp_.add_argument("antes", type=Path)
    cmp_.add_argument("despues", type=Path)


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
        if args.comando == "eval":
            return _cmd_eval(args, catalog)
        return _cmd_referencias(args, catalog)
    except KeyError as exc:
        print(f"Error: referencia desconocida {exc}. Mira 'medidor referencias'.", file=sys.stderr)
    except (FileNotFoundError, ValueError, CatalogError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
