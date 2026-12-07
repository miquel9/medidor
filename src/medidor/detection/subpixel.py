"""Subpixel edge location shared by reference detection and object segmentation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


def edge_shift_along_normals(
    gray: NDArray[np.uint8],
    points: NDArray[np.floating[Any]],
    normals: NDArray[np.floating[Any]],
    *,
    search_px: float = 3.0,
    step_px: float = 0.25,
    min_gradient: float = 4.0,
    innermost_ratio: float | None = None,
    smooth_sigma: float = 0.0,
    edge_halfwidth_px: float = 1.5,
    prefer_offsets: NDArray[np.float64] | None = None,
    prefer_ratio: float = 0.05,
    prefer_max_dist: float = 1.0,
) -> NDArray[np.float64]:
    """Signed distance from each point to the strongest edge along its normal.

    Samples a bilinear intensity profile of ``±search_px`` along each (unit)
    normal, picks the gradient maximum and locates that edge with subpixel
    precision by the area of the normalised profile around it. Points without a
    clear edge (gradient below ``min_gradient`` grey levels per pixel) get ``nan``.

    With ``innermost_ratio`` (normals pointing *into* the object), the chosen
    edge is instead the innermost local maximum reaching that fraction of the
    strongest one. A card lying on a table has a thin dark shadow along its
    lower edges; the strongest edge is then shadow→table, 1-2 px outside the
    card, while the card's own border is the first strong edge from inside.

    With ``prefer_offsets`` (one per point, ``nan`` = no preference), the chosen
    edge is the local maximum reaching ``prefer_ratio`` of the strongest one
    that lies closest to the preferred offset, e.g. a coarse edge found on a
    shadow-invariant colour image: colour picks *which* edge, brightness
    locates it precisely. If no grey edge lies within ``prefer_max_dist`` of
    it, the preferred offset itself is returned.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    # Sample beyond the search range so the measuring window around an edge found
    # near the limit is never truncated.
    reach = search_px + edge_halfwidth_px + step_px
    offsets = np.arange(-reach, reach + 1e-9, step_px)
    xs = (pts[:, 0:1] + offsets[None, :] * nrm[:, 0:1]).astype(np.float32)
    ys = (pts[:, 1:2] + offsets[None, :] * nrm[:, 1:2]).astype(np.float32)
    source = gray.astype(np.float32)
    if smooth_sigma > 0:
        source = np.asarray(cv2.GaussianBlur(source, (0, 0), smooth_sigma), np.float32)
    profile = np.asarray(
        cv2.remap(source, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
        dtype=np.float64,
    )
    rows = np.arange(n)
    grad = np.abs(np.gradient(profile, step_px, axis=1))
    in_search = np.abs(offsets) <= search_px + 1e-9
    searched = np.where(in_search[None, :], grad, -1.0)
    idx = np.argmax(searched, axis=1)
    if innermost_ratio is not None:
        # Innermost local maximum reaching innermost_ratio of the strongest edge
        # (normals point inside: largest offset = innermost). The max always qualifies.
        left = np.roll(searched, 1, axis=1)
        right = np.roll(searched, -1, axis=1)
        strong = (
            (searched >= left)
            & (searched >= right)
            & (searched >= innermost_ratio * searched[rows, idx][:, None])
            & in_search[None, :]
        )
        idx = searched.shape[1] - 1 - np.argmax(strong[:, ::-1], axis=1)
    if prefer_offsets is not None:
        pref = np.asarray(prefer_offsets, dtype=np.float64).reshape(-1)
        left = np.roll(searched, 1, axis=1)
        right = np.roll(searched, -1, axis=1)
        candidates = (
            (searched >= left)
            & (searched >= right)
            & (searched >= prefer_ratio * searched[rows, idx][:, None])
            & in_search[None, :]
        )
        dist = np.where(candidates, np.abs(offsets[None, :] - np.nan_to_num(pref)[:, None]), np.inf)
        chosen = np.argmin(dist, axis=1)
        idx = np.where(np.isnan(pref) | ~candidates.any(axis=1), idx, chosen)
    peak = grad[rows, idx]

    # Area method: with the levels at both ends of a ±edge_halfwidth_px window, the
    # edge sits where the area of the normalised profile says. Unlike the gradient
    # argmax (flat plateaus on sharp edges after bilinear sampling) or a parabola
    # through it, this does not lock to the pixel grid. The window is centred on the
    # gradient centroid (±1 px, a few mean-shift steps), steadier than the argmax.
    centre = offsets[idx]
    for _ in range(3):  # mean shift: converge to the middle of a gradient plateau
        near = np.abs(offsets[None, :] - centre[:, None]) <= 1.0
        gw = np.where(near, grad, 0.0)
        centre = (gw * offsets[None, :]).sum(axis=1) / np.maximum(gw.sum(axis=1), 1e-12)
    rel = offsets[None, :] - centre[:, None]
    window = np.abs(rel) <= edge_halfwidth_px
    inner_zone = window & (rel <= -edge_halfwidth_px + 0.5)
    outer_zone = window & (rel >= edge_halfwidth_px - 0.5)
    lo_level = (profile * inner_zone).sum(axis=1) / np.maximum(inner_zone.sum(axis=1), 1)
    hi_level = (profile * outer_zone).sum(axis=1) / np.maximum(outer_zone.sum(axis=1), 1)
    contrast = lo_level - hi_level
    safe = np.where(np.abs(contrast) > 1e-6, contrast, 1.0)
    frac = np.clip((profile - hi_level[:, None]) / safe[:, None], 0.0, 1.0)
    start = offsets[np.argmax(window, axis=1)]  # first sample inside the window
    shift = start + step_px * ((frac * window).sum(axis=1) - 0.5)
    if prefer_offsets is not None:
        # No grey edge near the preferred one (e.g. a dark card over its own dark
        # shadow): trust the preferred position itself.
        far = ~np.isnan(pref) & (np.abs(shift - np.nan_to_num(pref)) > prefer_max_dist)
        shift = np.where(far, pref, shift)
        peak = np.where(far, np.maximum(peak, min_gradient), peak)
    peak = np.where(np.abs(contrast) >= 2.0 * min_gradient * step_px, peak, 0.0)
    return np.asarray(np.where(peak >= min_gradient, shift, np.nan), dtype=np.float64)


def _intersect(
    p1: NDArray[np.float64],
    d1: NDArray[np.float64],
    p2: NDArray[np.float64],
    d2: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    mat = np.column_stack([d1, -d2])
    if abs(float(np.linalg.det(mat))) < 1e-9:
        return None
    t = np.linalg.solve(mat, p2 - p1)
    return np.asarray(p1 + t[0] * d1, dtype=np.float64)


def refine_quad_edges(
    gray: NDArray[np.uint8],
    ordered: NDArray[np.floating[Any]],
    *,
    corner_margin: float = 0.15,
    search_px: float = 5.0,
    iterations: int = 2,
    guide: NDArray[np.uint8] | None = None,
) -> NDArray[np.float32] | None:
    """Corners of a quadrilateral as intersections of subpixel-fitted side lines.

    Corner-based refinement (``cornerSubPix``) fails on **rounded corners**
    (bank cards: r = 3.18 mm): the corner lands on the arc, inside the true
    rectangle, and the scale comes out several % off. Here each side is
    sampled away from the corners (``corner_margin`` of its length at each
    end), every sample is moved to the subpixel edge along the side normal, a
    robust line is fitted per side and adjacent lines are intersected: the
    result is the "virtual" sharp corner the catalog dimensions refer to.
    Corners must be ordered clockwise in image coordinates (TL, TR, BR, BL), so
    that every side normal points inside the quadrilateral.

    With ``guide`` (a shadow-invariant image, see :func:`material_image`), the
    edge of each sample is the grey-image edge closest to the guide's edge.

    Returns ``None`` when a side has too few edge samples (caller falls back).
    """
    quad = np.asarray(ordered, dtype=np.float64).reshape(4, 2)
    for _ in range(iterations):
        lines: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            length = float(np.linalg.norm(b - a))
            if length < 8.0:
                return None
            direction = (b - a) / length
            normal = np.array([-direction[1], direction[0]])
            n_samples = max(8, int(length * (1.0 - 2.0 * corner_margin)))
            ts = np.linspace(corner_margin, 1.0 - corner_margin, n_samples)
            samples = a[None, :] + ts[:, None] * (b - a)[None, :]
            normals = np.repeat(normal[None, :], n_samples, axis=0)
            prefer = None
            if guide is not None:
                prefer = edge_shift_along_normals(guide, samples, normals, search_px=search_px)
            shift = edge_shift_along_normals(
                gray,
                samples,
                normals,
                search_px=search_px,
                innermost_ratio=0.5 if prefer is None else None,
                prefer_offsets=prefer,
            )
            ok = ~np.isnan(shift)
            if ok.sum() < max(5, n_samples // 3):
                return None
            # Keep the dominant edge: discard samples that jumped to another edge
            # (text, a chip, the shadow under the card) far from the median.
            med = float(np.median(shift[ok]))
            ok &= np.abs(np.nan_to_num(shift, nan=1e9) - med) <= 1.5
            pts = samples[ok] + shift[ok, None] * normal[None, :]
            fit = np.asarray(
                cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01), np.float64
            ).reshape(-1)
            vx, vy, x0, y0 = (float(v) for v in fit[:4])
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        new_quad = []
        for i in range(4):
            prev_p, prev_d = lines[(i - 1) % 4]
            p, d = lines[i]
            corner = _intersect(prev_p, prev_d, p, d)
            if corner is None:
                return None
            new_quad.append(corner)
        candidate = np.asarray(new_quad, dtype=np.float64)
        if float(np.max(np.linalg.norm(candidate - quad, axis=1))) > 0.15 * float(
            np.min([np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)])
        ):
            return None  # moved implausibly far: not the same quadrilateral
        quad = candidate
    return quad.astype(np.float32)


def material_image(
    color: NDArray[np.uint8],
    quad: NDArray[np.floating[Any]],
    *,
    ring_px: int = 12,
    min_separation: float = 0.04,
) -> NDArray[np.uint8] | None:
    """Shadow-invariant image in which only the *material* of the quad stands out.

    Shadows change brightness but keep the surface's chromaticity
    ``(B, G, R) / (B + G + R)``. Projecting every pixel's chromaticity on the
    line from the surrounding surface (0) to the inside of the quad (255) gives
    an image where the dark shadow along a card's edge looks like the table,
    so edges found on it are the true card border. ``None`` when inside and
    outside have similar colours (e.g. a white card on a white table): use the
    grey image then.
    """
    h, w = color.shape[:2]
    poly = np.round(np.asarray(quad, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inside = cv2.erode(mask, k_in) > 0
    near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    far = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    )
    ring = (far > 0) & ~near
    if inside.sum() < 50 or ring.sum() < 50:
        return None
    blurred = cv2.GaussianBlur(color, (3, 3), 0).astype(np.float32)
    chroma = blurred / (blurred.sum(axis=2, keepdims=True) + 1e-6)
    c_in = np.median(chroma[inside], axis=0)
    c_out = np.median(chroma[ring], axis=0)
    d = c_in - c_out
    if float(np.abs(d).max()) < min_separation:
        return None
    proj = ((chroma - c_out) @ d) / float(d @ d)
    return np.asarray(np.clip(30.0 + 200.0 * proj, 0, 255), dtype=np.uint8)
