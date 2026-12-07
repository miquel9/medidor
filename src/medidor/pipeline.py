"""End-to-end measurement pipeline: the *core contract* of the project.

``measure_image`` is a pure, stateless function: same frame in, same result
out. That makes it valid both for a single photo (CLI) and for every frame of a
live camera stream, and it is the function the mobile core must reproduce
(parity tests). Anything stateful across frames (smoothing, stability) lives in
:mod:`medidor.live`, never here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from medidor import __version__
from medidor.catalog.models import Reference, Shape
from medidor.detection.classical import detect_from_catalog_preprocessed
from medidor.detection.models import Detection
from medidor.detection.preprocess import PreprocessConfig, preprocess_for_edges
from medidor.detection.subpixel import material_image, refine_quad_edges
from medidor.geometry.homography import compute_rectangle_homography
from medidor.measure.models import ObjectMeasurement
from medidor.measure.planar import measure_contour
from medidor.scale.estimator import ScaleEstimate, estimate_scale_from_detection
from medidor.segmentation.classical import Segment, segment_grabcut, segment_objects

Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

MAX_CIRCLE_TILT_DEG = 15.0
"""Above this apparent tilt the affine correction of a circular reference is unreliable."""


class MeasurementResult(BaseModel):
    """Everything the pipeline knows about one image or frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: Detection | None = None
    scale: ScaleEstimate | None = None
    h_img_to_world: Matrix3 | None = None
    objects: tuple[ObjectMeasurement, ...] = ()
    warnings: tuple[str, ...] = ()
    image_size: tuple[int, int] = Field(description="(width, height) in pixels.")
    elapsed_ms: float = Field(ge=0.0)
    algorithm_version: str = __version__

    @property
    def ok(self) -> bool:
        """True when a reference was found and at least one object was measured."""
        return self.reference is not None and len(self.objects) > 0


def _matrix_tuple(mat: NDArray[np.float64]) -> Matrix3:
    return (
        (float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])),
        (float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])),
        (float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])),
    )


def circle_affine_homography(
    center_px: tuple[float, float],
    axes_px: tuple[float, float],
    angle_deg: float,
    diameter_mm: float,
) -> NDArray[np.float64]:
    """Affine image→plane transform that maps a projected circle back to a true circle.

    Stretches the ellipse along its minor axis so both axes measure
    ``diameter_mm``. It is a first-order (affine) approximation of perspective:
    accurate when the reference is small compared with the camera distance.
    ``angle_deg`` is the orientation of the major axis.
    """
    major, minor = max(axes_px), min(axes_px)
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    stretch = np.diag([diameter_mm / major, diameter_mm / minor])
    a = rot @ stretch @ rot.T
    center = np.asarray(center_px, dtype=np.float64)
    h = np.eye(3, dtype=np.float64)
    h[:2, :2] = a
    h[:2, 2] = -a @ center
    return h


def _match_score(det: Detection, ref: Reference, aspect_tolerance: float = 0.20) -> float:
    if ref.shape != Shape.RECTANGLE or ref.aspect_ratio is None:
        return det.confidence
    rel_err = abs(det.aspect_ratio - ref.aspect_ratio) / ref.aspect_ratio
    return det.confidence * max(0.0, 1.0 - rel_err / aspect_tolerance)


def _refine_reference_on_material(
    det: Detection, gray: NDArray[np.uint8], color_work: NDArray[np.uint8], work_scale: float
) -> Detection:
    """Re-fit the card sides choosing edges with the help of colour.

    On the grey image the thin dark shadow under a card's edge can be mistaken
    for the card border (1-2 px, i.e. ~1 % of scale). On the chromaticity
    image (``material_image``) the shadow looks like the table, but JPEG stores
    colour at half resolution, so colour only *chooses* the edge and the grey
    image locates it. Kept only if it agrees with the first fit within 4 px.
    """
    assert det.corners is not None
    quad = np.asarray(det.corners, dtype=np.float64) / work_scale
    material = material_image(color_work, quad)
    if material is None:
        return det
    refined = refine_quad_edges(gray, quad, guide=material)
    if refined is None or float(np.max(np.linalg.norm(refined - quad, axis=1))) > 4.0:
        return det
    corners = tuple((float(x) * work_scale, float(y) * work_scale) for x, y in refined)
    return det.model_copy(update={"corners": corners})


def _reference_polygon(det: Detection) -> NDArray[np.int32]:
    if det.corners is not None:
        return np.asarray(det.corners, dtype=np.float64).round().astype(np.int32)
    assert det.center is not None and det.axes is not None
    return np.asarray(
        cv2.ellipse2Poly(
            (int(round(det.center[0])), int(round(det.center[1]))),
            (int(round(det.axes[0] / 2.0)), int(round(det.axes[1] / 2.0))),
            int(round(det.angle_deg)),
            0,
            360,
            5,
        ),
        dtype=np.int32,
    )


def _scale_and_homography(
    det: Detection,
    ref: Reference,
    corner_sigma_px: float,
    warnings: list[str],
) -> tuple[ScaleEstimate, NDArray[np.float64], float]:
    """Return ``(scale, h_img_to_world, scale_rel_uncertainty_1sigma)``."""
    scale = estimate_scale_from_detection(det, ref, corner_sigma_px=corner_sigma_px)
    rel = scale.uncertainty_mm_per_px / scale.mm_per_px
    dims = ref.dimensions_mm

    if ref.shape == Shape.RECTANGLE:
        assert det.corners is not None and dims.width is not None and dims.height is not None
        hom = compute_rectangle_homography(det.corners, dims.width, dims.height)
        return scale, hom.img_to_world_ndarray(), rel

    assert det.center is not None and det.axes is not None and dims.diameter is not None
    if scale.tilt_deg > MAX_CIRCLE_TILT_DEG:
        warnings.append(
            f"La referencia circular parece inclinada ~{scale.tilt_deg:.0f}°: la corrección "
            "es aproximada. Haz la foto más perpendicular a la superficie."
        )
    # The minor axis is shorter, so its pixel error weighs more: keep the worst case.
    rel_minor = math.hypot(
        ref.tolerance_mm / dims.diameter,
        math.sqrt(2.0) * corner_sigma_px / max(min(det.axes), 1.0),
    )
    h = circle_affine_homography(det.center, det.axes, det.angle_deg, dims.diameter)
    return scale, h, max(rel, rel_minor)


def measure_image(
    image: NDArray[np.uint8],
    references: Iterable[Reference],
    *,
    reference_id: str | None = None,
    roi_px: tuple[int, int, int, int] | None = None,
    max_objects: int = 5,
    min_object_mm2: float = 100.0,
    preprocess: PreprocessConfig | None = None,
    corner_sigma_px: float = 0.5,
    edge_sigma_px: float = 1.0,
) -> MeasurementResult:
    """Detect a reference, estimate the plane scale and measure the objects on it.

    Args:
        image: BGR image, or a single-channel grayscale frame (e.g. the Y plane
            of a camera's YUV420 stream).
        references: Catalog references that may appear in the scene.
        reference_id: Force a specific reference. If omitted, only rectangular
            references are tried (circles of different coins are ambiguous
            without ML, see Phase 7).
        roi_px: Optional ``(x, y, w, h)`` box around the object to measure;
            uses GrabCut instead of automatic edge-based segmentation.
        max_objects: Maximum number of objects measured (largest first).
        min_object_mm2: Smallest object area considered, in mm² on the plane
            (default 1 cm²). Physical, so far-away objects are not dropped just
            for being small in pixels; clamped to 0.02-0.2 % of the image.
        preprocess: Preprocessing configuration (e.g. smaller
            ``max_dimension`` for faster live frames).
        corner_sigma_px: 1σ localisation error of reference corners/axes.
        edge_sigma_px: 1σ localisation error of object edges, in pixels of the
            (possibly downscaled) image where edges are detected.
    """
    t0 = time.perf_counter()
    img_h, img_w = image.shape[:2]
    warnings: list[str] = []

    def _done(**kwargs: object) -> MeasurementResult:
        return MeasurementResult(
            warnings=tuple(warnings),
            image_size=(img_w, img_h),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            **kwargs,  # type: ignore[arg-type]
        )

    refs = list(references)
    by_id = {r.id: r for r in refs}
    if reference_id is not None:
        if reference_id not in by_id:
            raise KeyError(f"Referencia desconocida: '{reference_id}'")
        candidates = [by_id[reference_id]]
    else:
        candidates = [r for r in refs if r.shape == Shape.RECTANGLE and r.auto_detect]

    gray, edges, work_scale = preprocess_for_edges(image, preprocess)
    detections = detect_from_catalog_preprocessed(gray, edges, work_scale, candidates)
    if reference_id is not None:
        detections = [d.model_copy(update={"reference_id": reference_id}) for d in detections]
    detections = [d for d in detections if d.reference_id in by_id]
    # Rank by detection quality *and* by how well the shape matches its catalog entry,
    # so that a rectangular object with a vaguely similar aspect ratio loses.
    detections.sort(key=lambda d: _match_score(d, by_id[d.reference_id or ""]), reverse=True)

    if not detections:
        warnings.append("No se ha detectado ninguna referencia del catálogo.")
        return _done()

    color_work: NDArray[np.uint8] | None = None
    if image.ndim == 3:
        color_work = np.asarray(
            cv2.resize(image, (edges.shape[1], edges.shape[0]), interpolation=cv2.INTER_AREA)
            if edges.shape[:2] != image.shape[:2]
            else image,
            dtype=np.uint8,
        )

    ref_det = detections[0]
    if color_work is not None and ref_det.corners is not None:
        ref_det = _refine_reference_on_material(ref_det, gray, color_work, work_scale)
    assert ref_det.reference_id is not None
    ref = by_id[ref_det.reference_id]
    if reference_id is None:
        warnings.append(f"Referencia elegida automáticamente: {ref.name}. Usa --ref para fijarla.")

    try:
        scale, h, rel = _scale_and_homography(ref_det, ref, corner_sigma_px, warnings)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        warnings.append(f"No se pudo calcular la escala: {exc}")
        return _done(reference=ref_det)

    segments: list[Segment]
    if roi_px is not None:
        seg = segment_grabcut(image, roi_px)
        segments = [seg] if seg is not None else []
    else:
        min_area_px = min_object_mm2 / max(scale.mm_per_px, 1e-9) ** 2
        min_ratio = min(max(min_area_px / float(img_w * img_h), 0.0002), 0.002)
        segments = segment_objects(
            edges,
            work_scale,
            gray=gray,
            color=color_work,
            min_area_ratio=min_ratio,
            exclude_polygons_px=[_reference_polygon(ref_det)],
            max_objects=max_objects,
        )

    objects = tuple(
        measure_contour(
            s.contour_ndarray(),
            h,
            scale_rel_uncertainty=rel,
            # Edges are located at work resolution: 1 work pixel = work_scale pixels.
            edge_sigma_px=edge_sigma_px * (1.0 if roi_px is not None else work_scale),
            touches_border=s.touches_border,
        )
        for s in segments
    )
    if not objects:
        warnings.append("No se ha encontrado ningún objeto que medir junto a la referencia.")

    return _done(
        reference=ref_det,
        scale=scale,
        h_img_to_world=_matrix_tuple(h),
        objects=objects,
    )


def draw_result(image: NDArray[np.uint8], result: MeasurementResult) -> NDArray[np.uint8]:
    """Render the reference outline and every measured object with its values."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = np.asarray(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    thick = max(2, int(round(max(canvas.shape[:2]) / 500)))
    font_scale = max(0.5, max(canvas.shape[:2]) / 1600)

    def _label(text: str, org: tuple[int, int], color: tuple[int, int, int]) -> None:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        x, y = org
        y = max(th + base, y)
        cv2.rectangle(canvas, (x, y - th - base), (x + tw, y + base), (0, 0, 0), cv2.FILLED)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick)

    if result.reference is not None:
        poly = _reference_polygon(result.reference).reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], isClosed=True, color=(0, 200, 255), thickness=thick)
        top = poly.reshape(-1, 2)[np.argmin(poly.reshape(-1, 2)[:, 1])]
        _label(
            f"ref: {result.reference.reference_id}",
            (int(top[0]), int(top[1]) - 8),
            (0, 200, 255),
        )

    for idx, obj in enumerate(result.objects, start=1):
        box = np.asarray(obj.box_px, dtype=np.float64).round().astype(np.int32)
        cv2.polylines(
            canvas, [box.reshape(-1, 1, 2)], isClosed=True, color=(60, 220, 60), thickness=thick
        )
        cx, cy = int(round(obj.center_px[0])), int(round(obj.center_px[1]))
        _label(f"#{idx} L {obj.length.to_text(ascii_only=True)}", (cx, cy), (60, 220, 60))
        _label(
            f"   A {obj.width.to_text(ascii_only=True)}",
            (cx, cy + int(32 * font_scale) + 2 * thick),
            (60, 220, 60),
        )

    return canvas
