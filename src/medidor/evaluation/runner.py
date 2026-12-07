"""Run the measuring pipeline over an evaluation manifest and record every error.

Photos go through ``measure_image`` once. Clips are processed frame by frame
exactly like the live mode (same working resolution and the same
:class:`~medidor.live.MeasurementSmoother`), recording both the error of every
single frame ("a photo taken at a random instant") and of the smoothed value
the user would freeze, plus stability and time to a stable reading.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from medidor.calibration.image_io import load_image_bgr
from medidor.catalog.models import Reference
from medidor.detection.preprocess import PreprocessConfig
from medidor.evaluation.manifest import Manifest, ObjectRef, Sample, SampleKind
from medidor.live.smoother import MeasurementSmoother
from medidor.measure.models import ObjectMeasurement
from medidor.pipeline import MeasurementResult, measure_image

MAX_MATCH_REL_ERROR = 0.25
"""Without a position hint, a measured object is assigned to a ground-truth object
only if both dimensions are within 25 %; otherwise it counts as a failure
(wrong / missing segmentation) instead of polluting the error statistics."""

LIVE_MAX_DIMENSION = 960
"""Working resolution of the live mode (``medidor vivo`` default)."""


class DimensionError(BaseModel):
    """Error of one dimension (length or width) of one object in one sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    object_id: str
    dimension: str = Field(description="'largo' or 'ancho'.")
    true_mm: float
    measured_mm: float
    uncertainty_mm: float

    @property
    def error_mm(self) -> float:
        return self.measured_mm - self.true_mm

    @property
    def abs_error_mm(self) -> float:
        return abs(self.error_mm)

    @property
    def rel_error_pct(self) -> float:
        return 100.0 * self.abs_error_mm / self.true_mm

    @property
    def covered(self) -> bool:
        """True value inside the announced ``value ± U`` interval."""
        return self.abs_error_mm <= self.uncertainty_mm


class ClipStats(BaseModel):
    """Live-mode behaviour on one clip."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frames: int
    frames_measured: int
    video_fps: float
    processing_fps: float
    time_to_stable_s: float | None = Field(
        description="Video time until the smoother first reports a stable value."
    )
    stable_fraction: float = Field(description="Fraction of frames shown as stable.")
    frame_std_mm: float | None = Field(
        description="Std of the per-frame length of the target object (jitter)."
    )
    frame_errors: list[DimensionError] = Field(
        default_factory=list, description="Per-frame errors (single-photo behaviour)."
    )


class SampleOutcome(BaseModel):
    """Everything recorded for one sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    kind: SampleKind
    split: str
    reference_id: str
    conditions: dict[str, str]
    reference_found: bool
    objects_expected: int
    objects_matched: int
    errors: list[DimensionError] = Field(
        default_factory=list,
        description="Photos: the single measurement. Clips: the smoothed (final) value.",
    )
    elapsed_ms: float
    warnings: list[str] = Field(default_factory=list)
    failure: str | None = None
    clip: ClipStats | None = None


def match_objects(
    measured: Sequence[ObjectMeasurement],
    expected: Sequence[tuple[ObjectRef, float, float]],
    *,
    max_rel_error: float = MAX_MATCH_REL_ERROR,
) -> dict[str, ObjectMeasurement]:
    """Assign measured objects to ground-truth objects (each used at most once).

    Objects with a ``center_px`` hint take the nearest measurement. The rest
    are assigned greedily by smallest size discrepancy, and only if it is below
    ``max_rel_error``. Size-based matching is slightly optimistic (it picks the
    best fitting segment); add hints when several objects share a photo.
    """
    free = list(measured)
    out: dict[str, ObjectMeasurement] = {}
    for ref, _, _ in expected:
        if ref.center_px is None or not free:
            continue
        hx, hy = ref.center_px
        best = min(free, key=lambda o: math.hypot(o.center_px[0] - hx, o.center_px[1] - hy))
        out[ref.id] = best
        free.remove(best)

    def _discrepancy(obj: ObjectMeasurement, length: float, width: float) -> float:
        return max(abs(obj.length.value - length) / length, abs(obj.width.value - width) / width)

    pending = [(r, ln, wd) for r, ln, wd in expected if r.center_px is None]
    candidates = sorted(
        (_discrepancy(o, ln, wd), i, j)
        for i, (_, ln, wd) in enumerate(pending)
        for j, o in enumerate(free)
    )
    used_gt: set[int] = set()
    used_obj: set[int] = set()
    for disc, i, j in candidates:
        if disc > max_rel_error or i in used_gt or j in used_obj:
            continue
        out[pending[i][0].id] = free[j]
        used_gt.add(i)
        used_obj.add(j)
    return out


def _errors_for(
    matched: dict[str, ObjectMeasurement], expected: Iterable[tuple[ObjectRef, float, float]]
) -> list[DimensionError]:
    errors: list[DimensionError] = []
    for ref, length, width in expected:
        obj = matched.get(ref.id)
        if obj is None:
            continue
        for dim, true, q in (("largo", length, obj.length), ("ancho", width, obj.width)):
            errors.append(
                DimensionError(
                    object_id=ref.id,
                    dimension=dim,
                    true_mm=true,
                    measured_mm=q.value,
                    uncertainty_mm=q.uncertainty,
                )
            )
    return errors


def _expected(manifest: Manifest, sample: Sample) -> list[tuple[ObjectRef, float, float]]:
    return [
        (ref, manifest.objects[ref.id].true_length, manifest.objects[ref.id].true_width)
        for ref in sample.objects
    ]


def _failure(result: MeasurementResult, matched: int, expected: int) -> str | None:
    if result.reference is None:
        return "referencia no detectada"
    if matched == 0:
        return "objeto no encontrado"
    if matched < expected:
        return "faltan objetos"
    return None


def evaluate_photo(
    manifest: Manifest, sample: Sample, references: Sequence[Reference]
) -> SampleOutcome:
    image = load_image_bgr(manifest.media_path(sample))
    expected = _expected(manifest, sample)
    result = measure_image(
        image,
        references,
        reference_id=sample.reference_id,
        roi_px=sample.roi,
        max_objects=max(5, 2 * len(expected)),
    )
    matched = match_objects(result.objects, expected)
    return SampleOutcome(
        sample_id=sample.id,
        kind=sample.kind,
        split=sample.resolved_split(manifest.test_fraction).value,
        reference_id=sample.reference_id,
        conditions=sample.conditions.levels(),
        reference_found=result.reference is not None,
        objects_expected=len(expected),
        objects_matched=len(matched),
        errors=_errors_for(matched, expected),
        elapsed_ms=result.elapsed_ms,
        warnings=list(result.warnings),
        failure=_failure(result, len(matched), len(expected)),
    )


def evaluate_clip(
    manifest: Manifest,
    sample: Sample,
    references: Sequence[Reference],
    *,
    max_dimension: int = LIVE_MAX_DIMENSION,
    max_frames: int | None = None,
) -> SampleOutcome:
    path = manifest.media_path(sample)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el clip: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    config = PreprocessConfig(max_dimension=max_dimension)
    smoother = MeasurementSmoother()
    expected = _expected(manifest, sample)
    ref_found = 0
    frames = 0
    stable_frames = 0
    first_stable: int | None = None
    frame_errors: list[DimensionError] = []
    frame_lengths: list[float] = []
    elapsed: list[float] = []
    warnings: set[str] = set()
    state = None
    try:
        while max_frames is None or frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            result = measure_image(
                np.asarray(frame, dtype=np.uint8),
                references,
                reference_id=sample.reference_id,
                roi_px=sample.roi,
                preprocess=config,
            )
            elapsed.append(result.elapsed_ms)
            warnings.update(result.warnings)
            ref_found += result.reference is not None
            matched = match_objects(result.objects, expected)
            errs = _errors_for(matched, expected)
            frame_errors.extend(errs)
            frame_lengths.extend(e.measured_mm for e in errs if e.dimension == "largo")
            state = smoother.update(result)
            if state.stable:
                stable_frames += 1
                if first_stable is None:
                    first_stable = frames
            frames += 1
    finally:
        cap.release()

    final_errors: list[DimensionError] = []
    failure: str | None = None
    if state is not None and state.length is not None and state.width is not None:
        ref, length, width = expected[0]
        disc = max(
            abs(state.length.value - length) / length, abs(state.width.value - width) / width
        )
        if disc <= MAX_MATCH_REL_ERROR:
            for dim, true, q in (("largo", length, state.length), ("ancho", width, state.width)):
                final_errors.append(
                    DimensionError(
                        object_id=ref.id,
                        dimension=dim,
                        true_mm=true,
                        measured_mm=q.value,
                        uncertainty_mm=q.uncertainty,
                    )
                )
        else:
            failure = "el modo en vivo siguió otro objeto"
    if frames == 0:
        failure = "clip vacío o ilegible"
    elif ref_found == 0:
        failure = "referencia no detectada"
    elif not final_errors and failure is None:
        failure = "objeto no encontrado"

    mean_ms = float(np.mean(elapsed)) if elapsed else 0.0
    return SampleOutcome(
        sample_id=sample.id,
        kind=sample.kind,
        split=sample.resolved_split(manifest.test_fraction).value,
        reference_id=sample.reference_id,
        conditions=sample.conditions.levels(),
        reference_found=ref_found > 0,
        objects_expected=1,
        objects_matched=1 if final_errors else 0,
        errors=final_errors,
        elapsed_ms=mean_ms,
        warnings=sorted(warnings),
        failure=failure,
        clip=ClipStats(
            frames=frames,
            frames_measured=len(frame_lengths),
            video_fps=fps,
            processing_fps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
            time_to_stable_s=None if first_stable is None else (first_stable + 1) / fps,
            stable_fraction=stable_frames / frames if frames else 0.0,
            frame_std_mm=float(np.std(frame_lengths)) if len(frame_lengths) > 1 else None,
            frame_errors=frame_errors,
        ),
    )


def evaluate_manifest(
    manifest: Manifest,
    samples: Sequence[Sample],
    references: Sequence[Reference],
    *,
    max_clip_frames: int | None = None,
    progress: Callable[[int, int, Sample], None] | None = None,
) -> list[SampleOutcome]:
    """Evaluate the given samples of a manifest, in order."""
    outcomes: list[SampleOutcome] = []
    for idx, sample in enumerate(samples, start=1):
        if progress is not None:
            progress(idx, len(samples), sample)
        if sample.kind == SampleKind.CLIP:
            outcomes.append(evaluate_clip(manifest, sample, references, max_frames=max_clip_frames))
        else:
            outcomes.append(evaluate_photo(manifest, sample, references))
    return outcomes
