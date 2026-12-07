"""Aggregate evaluation outcomes into the metrics of the evaluation protocol.

Per group (all samples, or one level of one capture condition): MAE, relative
error, bias, standard deviation, P95 and worst case (always reported, not only
the mean), coverage of the announced ``± U`` interval, failure rate and time.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from medidor import __version__
from medidor.evaluation.manifest import SampleKind
from medidor.evaluation.runner import DimensionError, SampleOutcome

CONDITION_ORDER = ("distance_cm", "angle_deg", "lighting", "background", "resolution", "device")
CONDITION_LABELS = {
    "distance_cm": "Distancia (cm)",
    "angle_deg": "Ángulo (°)",
    "lighting": "Iluminación",
    "background": "Fondo",
    "resolution": "Resolución",
    "device": "Dispositivo",
    "reference_id": "Referencia",
}
NUMERIC_CONDITIONS = frozenset({"distance_cm", "angle_deg"})


class ErrorStats(BaseModel):
    """Error statistics over a group of measured dimensions and their samples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    samples: int
    failures: int
    dimensions: int
    mae_mm: float | None = None
    rel_mae_pct: float | None = None
    bias_mm: float | None = None
    std_mm: float | None = None
    p95_abs_mm: float | None = None
    max_abs_mm: float | None = None
    worst_sample: str | None = None
    coverage_pct: float | None = Field(
        default=None, description="% of true values inside the announced ± U (target ~95 %)."
    )
    mean_uncertainty_mm: float | None = None
    mean_time_ms: float | None = None

    @property
    def failure_rate_pct(self) -> float:
        return 100.0 * self.failures / self.samples if self.samples else 0.0


def error_stats(
    errors: Sequence[tuple[str, DimensionError]],
    *,
    samples: int,
    failures: int,
    times_ms: Sequence[float] = (),
) -> ErrorStats:
    """Statistics of ``(sample_id, error)`` pairs."""
    times = float(np.mean(times_ms)) if len(times_ms) else None
    if not errors:
        return ErrorStats(samples=samples, failures=failures, dimensions=0, mean_time_ms=times)
    signed = np.array([e.error_mm for _, e in errors])
    absolute = np.abs(signed)
    worst = int(np.argmax(absolute))
    return ErrorStats(
        samples=samples,
        failures=failures,
        dimensions=len(errors),
        mae_mm=float(absolute.mean()),
        rel_mae_pct=float(np.mean([e.rel_error_pct for _, e in errors])),
        bias_mm=float(signed.mean()),
        std_mm=float(signed.std(ddof=1)) if len(errors) > 1 else 0.0,
        p95_abs_mm=float(np.percentile(absolute, 95)),
        max_abs_mm=float(absolute[worst]),
        worst_sample=errors[worst][0],
        coverage_pct=100.0 * float(np.mean([e.covered for _, e in errors])),
        mean_uncertainty_mm=float(np.mean([e.uncertainty_mm for _, e in errors])),
        mean_time_ms=times,
    )


def outcome_stats(outcomes: Sequence[SampleOutcome]) -> ErrorStats:
    return error_stats(
        [(o.sample_id, e) for o in outcomes for e in o.errors],
        samples=len(outcomes),
        failures=sum(o.failure is not None for o in outcomes),
        times_ms=[o.elapsed_ms for o in outcomes],
    )


def _level_key(condition: str, level: str) -> tuple[int, float, str]:
    if condition in NUMERIC_CONDITIONS:
        try:
            return (0, float(level), level)
        except ValueError:
            pass
    return (1, 0.0, level)


def stats_by_condition(outcomes: Sequence[SampleOutcome]) -> dict[str, dict[str, ErrorStats]]:
    """Stats per level of each capture condition (only conditions with ≥ 2 levels)."""
    keys = {k for o in outcomes for k in o.conditions} | {"reference_id"}
    ordered = [k for k in CONDITION_ORDER if k in keys] + sorted(keys - set(CONDITION_ORDER))
    out: dict[str, dict[str, ErrorStats]] = {}
    for key in ordered:
        groups: dict[str, list[SampleOutcome]] = {}
        for o in outcomes:
            level = o.reference_id if key == "reference_id" else o.conditions.get(key)
            if level is not None:
                groups.setdefault(level, []).append(o)
        if len(groups) < 2:
            continue
        out[key] = {
            level: outcome_stats(groups[level])
            for level in sorted(groups, key=lambda lv: _level_key(key, lv))
        }
    return out


class ClipSummary(BaseModel):
    """Live-mode summary: single frames versus the smoothed value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clips: int
    single_frame: ErrorStats = Field(description="Every frame treated as an isolated photo.")
    smoothed: ErrorStats = Field(description="Final median-smoothed value of each clip.")
    stable_clips: int
    mean_time_to_stable_s: float | None = None
    max_time_to_stable_s: float | None = None
    mean_frame_std_mm: float | None = None
    mean_processing_fps: float | None = None


def clip_summary(outcomes: Sequence[SampleOutcome]) -> ClipSummary | None:
    clips = [o for o in outcomes if o.kind == SampleKind.CLIP and o.clip is not None]
    if not clips:
        return None
    frame_pairs = [(o.sample_id, e) for o in clips if o.clip for e in o.clip.frame_errors]
    total_frames = sum(o.clip.frames for o in clips if o.clip)
    measured_frames = sum(o.clip.frames_measured for o in clips if o.clip)
    tts = [o.clip.time_to_stable_s for o in clips if o.clip and o.clip.time_to_stable_s]
    stds = [o.clip.frame_std_mm for o in clips if o.clip and o.clip.frame_std_mm is not None]
    fps = [o.clip.processing_fps for o in clips if o.clip and o.clip.processing_fps > 0]
    return ClipSummary(
        clips=len(clips),
        single_frame=error_stats(
            frame_pairs, samples=total_frames, failures=total_frames - measured_frames
        ),
        smoothed=outcome_stats(clips),
        stable_clips=len(tts),
        mean_time_to_stable_s=float(np.mean(tts)) if tts else None,
        max_time_to_stable_s=float(np.max(tts)) if tts else None,
        mean_frame_std_mm=float(np.mean(stds)) if stds else None,
        mean_processing_fps=float(np.mean(fps)) if fps else None,
    )


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _git_commit() -> str | None:
    """Short commit of the code being evaluated, ``-dirty`` if it has local changes."""
    commit = _git("rev-parse", "--short", "HEAD")
    if not commit:
        return None
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "src")
    return f"{commit}-dirty" if dirty else commit


class EvalSummary(BaseModel):
    """A complete, versionable evaluation run (saved as ``resumen.json``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str
    splits: list[str]
    algorithm_version: str = __version__
    git_commit: str | None = None
    created_utc: str
    photos: ErrorStats
    by_condition: dict[str, dict[str, ErrorStats]]
    clips: ClipSummary | None = None
    failures: dict[str, int] = Field(description="Failure reason -> number of samples.")
    outcomes: list[SampleOutcome]


def summarize(
    dataset: str, splits: Sequence[str], outcomes: Sequence[SampleOutcome]
) -> EvalSummary:
    photos = [o for o in outcomes if o.kind == SampleKind.PHOTO]
    failures: dict[str, int] = {}
    for o in outcomes:
        if o.failure is not None:
            failures[o.failure] = failures.get(o.failure, 0) + 1
    return EvalSummary(
        dataset=dataset,
        splits=list(splits),
        git_commit=_git_commit(),
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        photos=outcome_stats(photos),
        by_condition=stats_by_condition(photos),
        clips=clip_summary(outcomes),
        failures=dict(sorted(failures.items(), key=lambda kv: -kv[1])),
        outcomes=list(outcomes),
    )
