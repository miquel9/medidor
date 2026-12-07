"""Write an evaluation run to disk: JSON (versionable), CSV, SVG charts and Markdown.

The charts are plain SVG written by hand (no plotting dependency) so the
report renders directly on GitHub next to the Markdown.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from html import escape
from pathlib import Path

from medidor.evaluation.metrics import (
    CONDITION_LABELS,
    ClipSummary,
    ErrorStats,
    EvalSummary,
)

_BAR = "#3b6fd4"
_WHISKER = "#1d2b44"
_INK = "#1f2328"
_MUTED = "#656d76"
_GRID = "#e4e7eb"


def _fmt(value: float | None, digits: int = 2, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def bar_chart_svg(
    title: str,
    levels: Sequence[str],
    stats: Sequence[ErrorStats],
    *,
    width: int = 640,
    height: int = 320,
) -> str:
    """MAE per level (bars) with the P95 absolute error as a whisker."""
    left, right, top, bottom = 56, 16, 58, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = max([s.p95_abs_mm or 0.0 for s in stats] + [s.mae_mm or 0.0 for s in stats] + [0.1])
    step = _nice_step(peak)
    y_max = step * (int(peak / step) + 1)

    def y(v: float) -> float:
        return top + plot_h * (1.0 - v / y_max)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-size="15" font-weight="600" fill="{_INK}">'
        f"{escape(title)}</text>",
        f'<text x="{left}" y="38" fill="{_MUTED}">Barra: error absoluto medio (mm) · '
        "línea: percentil 95 · abajo: fallos / muestras</text>",
    ]
    tick = 0.0
    while tick <= y_max + 1e-9:
        yy = y(tick)
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{_MUTED}">'
            f"{tick:g}</text>"
        )
        tick = round(tick + step, 10)

    n = max(len(levels), 1)
    slot = plot_w / n
    bar_w = min(56.0, slot * 0.55)
    for i, (level, s) in enumerate(zip(levels, stats, strict=True)):
        cx = left + slot * (i + 0.5)
        if s.mae_mm is not None:
            y0, y1 = y(0.0), y(s.mae_mm)
            h = max(y0 - y1, 0.0)
            r = min(4.0, h / 2.0)
            x0 = cx - bar_w / 2.0
            # Rounded top corners only; the base sits on the baseline.
            parts.append(
                f'<path d="M{x0:.1f},{y0:.1f} V{y1 + r:.1f} Q{x0:.1f},{y1:.1f} {x0 + r:.1f},'
                f"{y1:.1f} H{x0 + bar_w - r:.1f} Q{x0 + bar_w:.1f},{y1:.1f} {x0 + bar_w:.1f},"
                f'{y1 + r:.1f} V{y0:.1f} Z" fill="{_BAR}"><title>{escape(level)}: MAE '
                f"{s.mae_mm:.2f} mm, P95 {_fmt(s.p95_abs_mm)} mm, máx {_fmt(s.max_abs_mm)} mm"
                "</title></path>"
            )
            parts.append(
                f'<text x="{cx:.1f}" y="{y1 - 6:.1f}" text-anchor="middle" fill="{_INK}">'
                f"{s.mae_mm:.2f}</text>"
            )
            if s.p95_abs_mm is not None and s.p95_abs_mm > s.mae_mm:
                yp = y(s.p95_abs_mm)
                parts.append(
                    f'<line x1="{cx + bar_w / 2 + 6:.1f}" x2="{cx + bar_w / 2 + 6:.1f}" '
                    f'y1="{y0:.1f}" y2="{yp:.1f}" stroke="{_WHISKER}" stroke-width="2"/>'
                    f'<line x1="{cx + bar_w / 2 + 2:.1f}" x2="{cx + bar_w / 2 + 10:.1f}" '
                    f'y1="{yp:.1f}" y2="{yp:.1f}" stroke="{_WHISKER}" stroke-width="2"/>'
                )
        else:
            parts.append(
                f'<text x="{cx:.1f}" y="{y(0) - 6:.1f}" text-anchor="middle" '
                f'fill="{_MUTED}">sin datos</text>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" '
            f'fill="{_INK}">{escape(level)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 34:.1f}" text-anchor="middle" '
            f'fill="{_MUTED}">{s.failures}/{s.samples}</text>'
        )
    parts.append(
        f'<line x1="{left}" x2="{width - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" '
        f'stroke="{_MUTED}" stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _nice_step(peak: float) -> float:
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 50.0):
        if peak / step <= 6:
            return step
    return 100.0


def _stats_row(label: str, s: ErrorStats) -> str:
    return (
        f"| {label} | {s.samples} | {s.failures} | {_fmt(s.mae_mm)} | "
        f"{_fmt(s.rel_mae_pct, suffix=' %')} | {_fmt(s.bias_mm)} | {_fmt(s.std_mm)} | "
        f"{_fmt(s.p95_abs_mm)} | {_fmt(s.max_abs_mm)} | {_fmt(s.coverage_pct, 0, ' %')} | "
        f"{_fmt(s.mean_time_ms, 0)} |"
    )


_TABLE_HEAD = (
    "| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | "
    "P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def _clip_section(c: ClipSummary) -> list[str]:
    lines = [
        "## Modo en vivo (clips)",
        "",
        "Cada fotograma tratado como una foto suelta frente al valor suavizado "
        "(mediana temporal) que vería el usuario al congelar.",
        "",
        _TABLE_HEAD,
        _stats_row("Fotograma suelto", c.single_frame),
        _stats_row("Mediana del clip", c.smoothed),
        "",
        f"- Clips: {c.clips}; llegan a medida estable: {c.stable_clips}.",
        f"- Tiempo hasta medida estable: medio {_fmt(c.mean_time_to_stable_s, 2, ' s')}, "
        f"peor {_fmt(c.max_time_to_stable_s, 2, ' s')}.",
        f"- Vibración de la medida entre fotogramas (desv. típica del largo): "
        f"{_fmt(c.mean_frame_std_mm, 2, ' mm')}.",
        f"- Velocidad de proceso: {_fmt(c.mean_processing_fps, 0, ' fps')} (resolución de "
        "trabajo del modo en vivo).",
        "",
    ]
    return lines


def render_markdown(summary: EvalSummary, charts: dict[str, str]) -> str:
    s = summary
    lines = [
        f"# Evaluación: {s.dataset} ({', '.join(s.splits)})",
        "",
        f"Algoritmo v{s.algorithm_version}"
        + (f" (commit `{s.git_commit}`)" if s.git_commit else "")
        + f" · {s.created_utc}",
        "",
        "Errores en mm sobre largo y ancho de cada objeto. *Cobertura ±U*: porcentaje de "
        "medidas cuyo valor real cae dentro del intervalo anunciado (k = 2, objetivo ~95 %). "
        "*Fallos*: muestras sin referencia detectada o sin el objeto esperado.",
        "",
        "## Fotos: resultado global",
        "",
        _TABLE_HEAD,
        _stats_row("Todas", s.photos),
        "",
    ]
    if s.failures:
        lines += [
            "**Fallos por causa:** " + ", ".join(f"{k}: {v}" for k, v in s.failures.items()),
            "",
        ]
    for key, groups in s.by_condition.items():
        label = CONDITION_LABELS.get(key, key)
        lines += [f"## Por {label.lower()}", ""]
        if key in charts:
            lines += [f"![Error por {label.lower()}]({charts[key]})", ""]
        lines += [_TABLE_HEAD]
        lines += [_stats_row(level, st) for level, st in groups.items()]
        lines.append("")
    if s.clips is not None:
        lines += _clip_section(s.clips)

    worst = sorted(
        (o for o in s.outcomes if o.errors),
        key=lambda o: max(e.abs_error_mm for e in o.errors),
        reverse=True,
    )[:10]
    if worst:
        lines += [
            "## Peores casos",
            "",
            "| Muestra | Objeto | Dimensión | Real (mm) | Medido (mm) | Error (mm) | ±U (mm) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for o in worst:
            e = max(o.errors, key=lambda err: err.abs_error_mm)
            lines.append(
                f"| {o.sample_id} | {e.object_id} | {e.dimension} | {e.true_mm:.2f} | "
                f"{e.measured_mm:.2f} | {e.error_mm:+.2f} | {e.uncertainty_mm:.2f} |"
            )
        lines.append("")
    failed = [o for o in s.outcomes if o.failure is not None]
    if failed:
        lines += ["## Muestras fallidas", ""]
        lines += [f"- `{o.sample_id}`: {o.failure}" for o in failed[:40]]
        if len(failed) > 40:
            lines.append(f"- … y {len(failed) - 40} más (ver `medidas.csv` / `resumen.json`).")
        lines.append("")
    return "\n".join(lines)


def write_csv(summary: EvalSummary, path: Path) -> None:
    keys = sorted({k for o in summary.outcomes for k in o.conditions})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sample_id",
                "kind",
                "split",
                "reference_id",
                *keys,
                "failure",
                "object_id",
                "dimension",
                "true_mm",
                "measured_mm",
                "error_mm",
                "uncertainty_mm",
                "covered",
                "elapsed_ms",
            ]
        )
        for o in summary.outcomes:
            base = [
                o.sample_id,
                o.kind.value,
                o.split,
                o.reference_id,
                *(o.conditions.get(k, "") for k in keys),
                o.failure or "",
            ]
            if not o.errors:
                writer.writerow([*base, "", "", "", "", "", "", "", f"{o.elapsed_ms:.1f}"])
            for e in o.errors:
                writer.writerow(
                    [
                        *base,
                        e.object_id,
                        e.dimension,
                        f"{e.true_mm:.3f}",
                        f"{e.measured_mm:.3f}",
                        f"{e.error_mm:.3f}",
                        f"{e.uncertainty_mm:.3f}",
                        int(e.covered),
                        f"{o.elapsed_ms:.1f}",
                    ]
                )


def write_report(summary: EvalSummary, out_dir: str | Path) -> Path:
    """Write ``resumen.json``, ``medidas.csv``, one SVG per condition and ``informe.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resumen.json").write_text(summary.model_dump_json(indent=1), encoding="utf-8")
    write_csv(summary, out / "medidas.csv")
    charts: dict[str, str] = {}
    for key, groups in summary.by_condition.items():
        name = f"error_por_{key}.svg"
        label = CONDITION_LABELS.get(key, key)
        (out / name).write_text(
            bar_chart_svg(f"Error por {label.lower()}", list(groups), list(groups.values())),
            encoding="utf-8",
        )
        charts[key] = name
    report = out / "informe.md"
    report.write_text(render_markdown(summary, charts), encoding="utf-8")
    return report


def load_summary(path: str | Path) -> EvalSummary:
    path = Path(path)
    if path.is_dir():
        path = path / "resumen.json"
    return EvalSummary.model_validate(json.loads(path.read_text(encoding="utf-8")))


def compare_summaries(old: EvalSummary, new: EvalSummary) -> str:
    """Markdown table comparing two runs (e.g. before/after an algorithm change)."""

    def row(label: str, a: ErrorStats | None, b: ErrorStats | None) -> str:
        def cell(attr: str, digits: int = 2) -> str:
            va = getattr(a, attr) if a is not None else None
            vb = getattr(b, attr) if b is not None else None
            if va is None or vb is None:
                return f"{_fmt(va, digits)} → {_fmt(vb, digits)}"
            return f"{va:.{digits}f} → {vb:.{digits}f} ({vb - va:+.{digits}f})"

        fa = f"{a.failure_rate_pct:.1f}" if a else "—"
        fb = f"{b.failure_rate_pct:.1f}" if b else "—"
        return (
            f"| {label} | {cell('mae_mm')} | {cell('p95_abs_mm')} | "
            f"{cell('coverage_pct', 0)} | {fa} → {fb} % |"
        )

    lines = [
        f"Comparación v{old.algorithm_version} ({old.git_commit or '?'}) → "
        f"v{new.algorithm_version} ({new.git_commit or '?'}), dataset {new.dataset}",
        "",
        "| Grupo | MAE (mm) | P95 (mm) | Cobertura (%) | Fallos |",
        "|---|---|---|---|---|",
        row("Fotos (todas)", old.photos, new.photos),
    ]
    for key, groups in new.by_condition.items():
        old_groups = old.by_condition.get(key, {})
        for level, stats in groups.items():
            lines.append(
                row(f"{CONDITION_LABELS.get(key, key)} = {level}", old_groups.get(level), stats)
            )
    if old.clips is not None and new.clips is not None:
        lines.append(row("Clips (mediana)", old.clips.smoothed, new.clips.smoothed))
    return "\n".join(lines)
