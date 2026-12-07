"""Synthetic evaluation set rendered through a pinhole camera model.

Unlike the hand-made test scenes, the images here are produced by a real
camera geometry (``H = K [r1 r2 t]``), so ``distance_cm`` and ``angle_deg`` mean
exactly what they mean in the capture protocol of real photos. The set has the
same manifest format as a real dataset, so the whole evaluation chain (runner,
metrics, report) is exercised and versioned before any real photo exists, and
it doubles as a regression benchmark between algorithm versions.

It does **not** replace real photos: lens distortion, motion blur, specular
reflections, rounded card corners or real textures are absent or simplified.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from medidor.evaluation.manifest import (
    Conditions,
    GroundTruthObject,
    Manifest,
    ObjectRef,
    Sample,
    SampleKind,
    dump_manifest,
)

CARD_MM = (85.60, 53.98)

SYNTHETIC_OBJECTS: dict[str, tuple[float, float]] = {
    "bloque_60x30": (60.0, 30.0),
    "pieza_45x45": (45.0, 45.0),
    "liston_100x18": (100.0, 18.0),
}

DISTANCES_CM = (20.0, 30.0, 50.0, 80.0)
ANGLES_DEG = (0.0, 15.0, 30.0, 45.0)
LIGHTINGS = ("natural", "calida", "poca_luz")
BACKGROUNDS = ("liso_claro", "liso_oscuro", "textura")
RESOLUTIONS = {"completa": (1600, 1200), "reducida": (800, 600)}


def camera_matrix(image_size: tuple[int, int], hfov_deg: float) -> NDArray[np.float64]:
    """Ideal intrinsics for a given horizontal field of view (no distortion)."""
    w, h = image_size
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def plane_to_image_homography(
    distance_mm: float,
    tilt_deg: float,
    image_size: tuple[int, int],
    *,
    hfov_deg: float = 66.0,
    yaw_deg: float = 0.0,
    target_mm: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Homography plane (mm, z = 0) -> image (px) of a camera aimed at ``target_mm``.

    The camera sits ``distance_mm`` away from the target along its optical axis,
    which is tilted ``tilt_deg`` from the plane normal (0 = top-down view).
    ``yaw_deg`` rotates the camera about its own axis (in-image rotation).
    """
    t, y = math.radians(tilt_deg), math.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    rot = rz @ rx  # world -> camera
    target = np.array([target_mm[0], target_mm[1], 0.0])
    center = target - distance_mm * rot.T @ np.array([0.0, 0.0, 1.0])
    trans = -rot @ center
    k = camera_matrix(image_size, hfov_deg)
    h = k @ np.column_stack([rot[:, 0], rot[:, 1], trans])
    return np.asarray(h / h[2, 2], dtype=np.float64)


def _project(h: NDArray[np.float64], pts_mm: NDArray[np.float64]) -> NDArray[np.float64]:
    pts = cv2.perspectiveTransform(pts_mm.reshape(1, -1, 2).astype(np.float64), h)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _rect_mm(
    center: tuple[float, float], size: tuple[float, float], angle_deg: float
) -> NDArray[np.float64]:
    return np.asarray(cv2.boxPoints((center, size, angle_deg)), dtype=np.float64)


def fill_polygon_exact(
    img: NDArray[np.uint8],
    poly_px: NDArray[np.float64],
    color: Sequence[float],
    *,
    supersample: int = 8,
) -> None:
    """Fill a polygon in place with area-coverage anti-aliasing (unbiased edges).

    ``cv2.fillPoly(..., LINE_AA)`` paints shapes ~0.7 px too large on every side,
    which silently biases any synthetic size test. Here each pixel gets the
    fraction of its area covered by the polygon (``supersample``² subsamples;
    residual: ``1 / supersample`` px wider in total). Pixel ``(i, j)`` covers
    ``[i - 0.5, i + 0.5]``, as in OpenCV's pixel-centre convention.
    """
    h, w = img.shape[:2]
    poly = np.asarray(poly_px, dtype=np.float64).reshape(-1, 2)
    x0 = max(int(np.floor(float(np.min(poly[:, 0])))) - 1, 0)
    y0 = max(int(np.floor(float(np.min(poly[:, 1])))) - 1, 0)
    x1 = min(int(np.ceil(float(np.max(poly[:, 0])))) + 2, w)
    y1 = min(int(np.ceil(float(np.max(poly[:, 1])))) + 2, h)
    if x1 <= x0 or y1 <= y0:
        return
    ss = supersample
    # Subsample centres of pixel i sit at i - 0.5 + (k + 0.5) / ss; map them to
    # integer grid indices of the supersampled mask, where fillPoly samples centres.
    local = (poly - [x0 - 0.5, y0 - 0.5]) * ss - 0.5
    mask = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), dtype=np.uint8)
    pts = np.round(local * 256).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_8, shift=8)
    cov = mask.reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3)) / 255.0
    region = img[y0:y1, x0:x1].astype(np.float64)
    col = np.asarray(color, dtype=np.float64).reshape(-1)
    if img.ndim == 2:
        out = region * (1.0 - cov) + float(col[0]) * cov
    else:
        out = region * (1.0 - cov[..., None]) + col.reshape(1, 1, -1) * cov[..., None]
    img[y0:y1, x0:x1] = np.clip(np.round(out), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class SceneSpec:
    """Everything needed to render one synthetic photo or clip frame."""

    object_id: str
    distance_cm: float
    angle_deg: float
    lighting: str = "natural"
    background: str = "liso_claro"
    image_size: tuple[int, int] = (1600, 1200)
    output_size: tuple[int, int] | None = None
    yaw_deg: float = 0.0
    object_angle_deg: float = 0.0
    seed: int = 0
    hfov_deg: float = 66.0
    jpeg_quality: int | None = 90
    extra: dict[str, float] = field(default_factory=dict)


def _background(size: tuple[int, int], kind: str, rng: np.random.Generator) -> NDArray[np.float32]:
    w, h = size
    if kind == "liso_oscuro":
        return np.full((h, w, 3), (48, 46, 44), dtype=np.float32)
    base = np.full((h, w, 3), (222, 224, 226), dtype=np.float32)
    if kind == "textura":
        # Low-frequency blotches + directional grain (fabric / wood-like).
        small = rng.normal(0, 1, (h // 40 + 2, w // 40 + 2)).astype(np.float32)
        low = np.asarray(cv2.resize(small, (w, h)), dtype=np.float32)
        noise = rng.normal(0, 1, (h, w)).astype(np.float32)
        grain = np.asarray(cv2.GaussianBlur(noise, (0, 0), sigmaX=6.0, sigmaY=0.8), np.float32)
        tex = 14.0 * low + 30.0 * grain
        base = (base - 25.0 + tex[..., None]).astype(np.float32)
    return base


def _palette(background: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(card colour, object colour) with realistic contrast against the background."""
    if background == "liso_oscuro":
        return (205, 200, 196), (190, 205, 215)
    return (170, 95, 55), (45, 45, 48)


def _apply_lighting(
    img: NDArray[np.float32], lighting: str, rng: np.random.Generator
) -> NDArray[np.float32]:
    h, w = img.shape[:2]
    gain, noise, gradient = 1.0, 2.0, 0.06
    cast = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if lighting == "calida":
        gain, noise, gradient = 0.9, 3.0, 0.12
        cast = np.array([0.72, 0.93, 1.12], dtype=np.float32)
    elif lighting == "poca_luz":
        gain, noise, gradient = 0.32, 5.0, 0.25
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    ramp = 1.0 - gradient * (0.5 + 0.35 * xs[None, :] + 0.15 * ys[:, None])
    out = img * gain * cast[None, None, :] * ramp[..., None]
    return np.asarray(out + rng.normal(0.0, noise, out.shape), dtype=np.float32)


def scene_layout(object_id: str, object_angle_deg: float) -> dict[str, NDArray[np.float64]]:
    """Card on the left, test object on the right, both on the plane (mm, centred)."""
    obj = SYNTHETIC_OBJECTS[object_id]
    return {
        "card": _rect_mm((-55.0, 0.0), CARD_MM, 0.0),
        "object": _rect_mm((50.0, 0.0), obj, object_angle_deg),
    }


def render_scene(
    spec: SceneSpec, *, homography: NDArray[np.float64] | None = None
) -> NDArray[np.uint8] | None:
    """Render a photo; ``None`` if the scene does not fit in the frame."""
    rng = np.random.default_rng(spec.seed)
    size = spec.image_size
    h = homography
    if h is None:
        h = plane_to_image_homography(
            spec.distance_cm * 10.0,
            spec.angle_deg,
            size,
            hfov_deg=spec.hfov_deg,
            yaw_deg=spec.yaw_deg,
        )
    polys = {
        k: _project(h, v) for k, v in scene_layout(spec.object_id, spec.object_angle_deg).items()
    }
    margin = 0.02 * min(size)
    for poly in polys.values():
        if (
            float(np.min(poly[:, 0])) < margin
            or float(np.min(poly[:, 1])) < margin
            or float(np.max(poly[:, 0])) > size[0] - margin
            or float(np.max(poly[:, 1])) > size[1] - margin
        ):
            return None

    canvas = _background(size, spec.background, rng)
    layer = np.clip(canvas, 0, 255).astype(np.uint8)
    card_color, obj_color = _palette(spec.background)
    fill_polygon_exact(layer, polys["card"], card_color)
    fill_polygon_exact(layer, polys["object"], obj_color)
    img = np.asarray(cv2.GaussianBlur(layer.astype(np.float32), (0, 0), 0.7), np.float32)  # lens
    img = _apply_lighting(img, spec.lighting, rng)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if spec.output_size is not None and spec.output_size != size:
        out = np.asarray(cv2.resize(out, spec.output_size, interpolation=cv2.INTER_AREA), np.uint8)
    if spec.jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, spec.jpeg_quality])
        if ok:
            out = np.asarray(cv2.imdecode(buf, cv2.IMREAD_COLOR), dtype=np.uint8)
    return out


def render_clip(spec: SceneSpec, path: Path, *, frames: int = 45, fps: float = 30.0) -> bool:
    """Write a short handheld-like clip (small random camera shake) to ``path``."""
    rng = np.random.default_rng(spec.seed + 10_000)
    size = spec.image_size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        return False
    tilt, yaw, dist = spec.angle_deg, spec.yaw_deg, spec.distance_cm * 10.0
    try:
        for i in range(frames):
            # Random walk shake (degrees / mm), pulled back towards the nominal pose.
            tilt += rng.normal(0.0, 0.25) - 0.2 * (tilt - spec.angle_deg)
            yaw += rng.normal(0.0, 0.25) - 0.2 * (yaw - spec.yaw_deg)
            dist += rng.normal(0.0, 1.5) - 0.2 * (dist - spec.distance_cm * 10.0)
            hom = plane_to_image_homography(dist, tilt, size, hfov_deg=spec.hfov_deg, yaw_deg=yaw)
            frame = render_scene(
                SceneSpec(
                    object_id=spec.object_id,
                    distance_cm=spec.distance_cm,
                    angle_deg=spec.angle_deg,
                    lighting=spec.lighting,
                    background=spec.background,
                    image_size=size,
                    object_angle_deg=spec.object_angle_deg,
                    seed=spec.seed * 1000 + i,
                    jpeg_quality=None,
                ),
                homography=hom,
            )
            if frame is None:
                return False
            writer.write(frame)
    finally:
        writer.release()
    return True


def _ground_truth() -> dict[str, GroundTruthObject]:
    return {
        oid: GroundTruthObject(
            description=f"Rectángulo sintético {size[0]:g} × {size[1]:g} mm",
            exact=True,
            length_mm=[size[0]],
            width_mm=[size[1]],
        )
        for oid, size in SYNTHETIC_OBJECTS.items()
    }


def _photo_specs(full: bool, seed: int) -> Iterable[tuple[SceneSpec, str]]:
    rng = np.random.default_rng(seed)
    objects = list(SYNTHETIC_OBJECTS)
    if full:
        grid: Iterable[tuple[float, float, str, str, str]] = itertools.product(
            DISTANCES_CM, ANGLES_DEG, LIGHTINGS, BACKGROUNDS, RESOLUTIONS
        )
    else:
        # One factor at a time around a nominal capture (30 cm, 0°, natural, light, full).
        nominal = (30.0, 0.0, "natural", "liso_claro", "completa")
        variants = {nominal}
        for idx, levels in enumerate(
            (DISTANCES_CM, ANGLES_DEG, LIGHTINGS, BACKGROUNDS, tuple(RESOLUTIONS))
        ):
            for level in levels:
                v = list(nominal)
                v[idx] = level
                variants.add(tuple(v))  # type: ignore[arg-type]
        grid = sorted(variants)
    for n, (dist, ang, light, bg, res) in enumerate(grid):
        spec = SceneSpec(
            object_id=objects[n % len(objects)],
            distance_cm=dist,
            angle_deg=ang,
            lighting=light,
            background=bg,
            image_size=RESOLUTIONS["completa"],
            output_size=RESOLUTIONS[res],
            yaw_deg=float(rng.uniform(-12.0, 12.0)),
            object_angle_deg=float(rng.uniform(-30.0, 30.0)),
            seed=seed * 100_000 + n,
        )
        yield spec, res


def generate_synthetic_dataset(
    out_dir: str | Path,
    *,
    full: bool = True,
    clips: bool = True,
    clip_frames: int = 45,
    seed: int = 0,
    name: str = "sintetico",
) -> Path:
    """Render the synthetic set and its manifest; return the manifest path.

    ``full=True`` renders the full factorial grid of the capture protocol
    (4 distances × 4 angles × 3 lightings × 3 backgrounds × 2 resolutions);
    ``full=False`` only varies one factor at a time (quick, for tests).
    """
    out = Path(out_dir)
    (out / "fotos").mkdir(parents=True, exist_ok=True)
    samples: list[Sample] = []

    for spec, res in _photo_specs(full, seed):
        img = render_scene(spec)
        if img is None:
            continue
        sid = (
            f"{spec.object_id}_d{spec.distance_cm:g}_a{spec.angle_deg:g}_"
            f"{spec.lighting}_{spec.background}_{res}"
        )
        rel = f"fotos/{sid}.jpg"
        cv2.imwrite(str(out / rel), img)
        samples.append(
            Sample(
                id=sid,
                file=rel,
                objects=[ObjectRef(id=spec.object_id)],
                conditions=Conditions(
                    distance_cm=spec.distance_cm,
                    angle_deg=spec.angle_deg,
                    lighting=spec.lighting,
                    background=spec.background,
                    resolution=res,
                    device="sintetico",
                ),
            )
        )

    if clips:
        (out / "clips").mkdir(exist_ok=True)
        clip_grid: Sequence[tuple[float, float]] = [(30.0, 0.0), (30.0, 30.0), (50.0, 15.0)]
        objects = list(SYNTHETIC_OBJECTS)
        for n, (dist, ang) in enumerate(clip_grid):
            spec = SceneSpec(
                object_id=objects[n % len(objects)],
                distance_cm=dist,
                angle_deg=ang,
                image_size=(1280, 720),
                yaw_deg=5.0 * n,
                object_angle_deg=10.0 * n,
                seed=seed * 100_000 + 90_000 + n,
            )
            sid = f"clip_{spec.object_id}_d{dist:g}_a{ang:g}"
            rel = f"clips/{sid}.mp4"
            if not render_clip(spec, out / rel, frames=clip_frames):
                continue
            samples.append(
                Sample(
                    id=sid,
                    file=rel,
                    kind=SampleKind.CLIP,
                    objects=[ObjectRef(id=spec.object_id)],
                    conditions=Conditions(
                        distance_cm=dist,
                        angle_deg=ang,
                        lighting="natural",
                        background="liso_claro",
                        resolution="720p",
                        device="sintetico",
                    ),
                )
            )

    manifest = Manifest(name=name, objects=_ground_truth(), samples=samples)
    path = out / "manifest.yaml"
    dump_manifest(manifest, path)
    return path
