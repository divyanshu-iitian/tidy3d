#!/usr/bin/env -S poetry run python

"""Generate a random 2D mask, convert it to polygons, and plot the result.

This is a small stand-in for turning CustomMedium pixels into PolySlabs. Run with:

    poetry run python scripts/demo_custom_to_polyslab.py --output /tmp/polys.png
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
import shapely.geometry as sgeom

try:
    import scipy.interpolate as sint
except Exception:  # pragma: no cover
    sint = None


def generate_mask(
    size: int = 192,
    threshold: float | None = None,
    smoothing: float = 2.3,
    quantile: float = 0.6,
    seed: int | None = 0,
) -> np.ndarray:
    """Draw random blobs on a grid and binarize them."""
    rng = np.random.default_rng(seed)
    noise = rng.random((size, size)) - 0.5

    # Heavy imports are kept local to avoid module-level bans in linting.
    import scipy.ndimage as ndimage

    smoothed = ndimage.gaussian_filter(noise, sigma=smoothing)
    level = threshold if threshold is not None else np.quantile(smoothed, quantile)
    mask = smoothed > level
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_dilation(mask, iterations=1)
    return mask


def mask_to_polygons(
    mask: np.ndarray,
    pixel_size: float,
    origin: tuple[float, float] = (0.0, 0.0),
) -> list[sgeom.Polygon]:
    """Convert a boolean mask into polygons using marching squares (fallback to box union).

    Coordinates are mapped so the mask is centered at ``origin`` with y-up
    (row 0 at top becomes max y), matching Tidy3D coordinates.
    """

    height, width = mask.shape
    if not mask.any():
        return []

    ox, oy = origin

    # First try marching squares (subpixel edges) if scikit-image is available.
    try:
        from skimage import measure
    except Exception:  # pragma: no cover - optional dependency
        measure = None

    if measure is not None:
        contours = measure.find_contours(mask.astype(float), level=0.5)
        polys: list[sgeom.Polygon] = []
        for contour in contours:
            if len(contour) < 3:
                continue
            rows = contour[:, 0]
            cols = contour[:, 1]
            xs = ox + cols * pixel_size
            ys = oy + (height - rows) * pixel_size  # flip to y-up
            coords = np.column_stack([xs, ys])
            poly = sgeom.Polygon(coords)
            if poly.is_valid and poly.area > 0:
                polys.append(poly)

        if polys:
            merged = shapely.union_all(polys, grid_size=pixel_size / 2)
            return list(_flatten_polygons(merged))

    # Fallback: union pixel boxes (pixel-aligned edges).
    def pixel_bounds(row: int, col: int) -> tuple[float, float, float, float]:
        geom_row = height - 1 - row
        minx = ox + col * pixel_size
        maxx = minx + pixel_size
        miny = oy + geom_row * pixel_size
        maxy = miny + pixel_size
        return minx, miny, maxx, maxy

    squares: list[sgeom.Polygon] = []
    ys, xs = np.nonzero(mask)
    for r, c in zip(ys, xs, strict=True):
        minx, miny, maxx, maxy = pixel_bounds(r, c)
        squares.append(sgeom.box(minx, miny, maxx, maxy))

    merged = shapely.union_all(squares, grid_size=pixel_size)
    return list(_flatten_polygons(merged))


def cleanup_polygons(
    polygons: Iterable[sgeom.Polygon],
    min_area: float = 0.0,
    min_hole_area: float | None = None,
    snap: float | None = None,
    simplify: float | None = None,
) -> list[sgeom.Polygon]:
    """Grid snap, simplify, validate, and orient polygons."""

    cleaned: list[sgeom.Polygon] = []
    for poly in polygons:
        geom = poly
        if snap:
            geom = shapely.set_precision(geom, snap)
        if simplify:
            geom = geom.simplify(simplify, preserve_topology=True)

        if geom.is_empty or geom.area == 0:
            continue

        # Repair self-intersections that may appear after snapping/simplifying.
        if hasattr(shapely, "make_valid"):
            geom = shapely.make_valid(geom)
        else:  # Shapely <2 fallback
            geom = geom.buffer(0)

        for subgeom in _flatten_polygons(geom):
            if subgeom.is_empty or subgeom.area < min_area:
                continue

            # Drop tiny holes.
            hole_limit = min_hole_area if min_hole_area is not None else min_area
            interiors = []
            for ring in subgeom.interiors:
                ring_poly = sgeom.Polygon(ring)
                if ring_poly.area >= hole_limit:
                    interiors.append(ring)

            oriented = sgeom.polygon.orient(sgeom.Polygon(subgeom.exterior, interiors), sign=1.0)
            cleaned.append(sgeom.Polygon(oriented.exterior, oriented.interiors))
    return cleaned


def resample_polygons(
    polygons: Iterable[sgeom.Polygon],
    target_spacing: float,
    min_spacing: float | None = None,
    max_spacing: float | None = None,
) -> list[sgeom.Polygon]:
    """Reparameterize polygons to a roughly uniform segment spacing."""

    def resample_ring(coords: np.ndarray) -> np.ndarray:
        # Drop duplicate closing vertex if present.
        if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
            coords = coords[:-1]
        if len(coords) < 2:
            return coords

        closed = np.vstack([coords, coords[0]])
        seg_vecs = np.diff(closed, axis=0)
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        total_len = float(seg_lens.sum())
        if total_len == 0:
            return coords

        min_n = 4
        if max_spacing and max_spacing > 0:
            min_n = max(min_n, int(np.ceil(total_len / max_spacing)))
        target_n = max(min_n, int(np.round(total_len / target_spacing)))
        max_n = None
        if min_spacing and min_spacing > 0:
            max_n = max(min_n, int(np.floor(total_len / min_spacing)))
        n_samples = target_n if max_n is None else min(target_n, max_n)
        n_samples = max(min_n, n_samples)

        # Positions along perimeter where we want samples, excluding the final duplicate.
        positions = np.linspace(0.0, total_len, n_samples, endpoint=False)
        cumulative = np.concatenate([[0.0], np.cumsum(seg_lens)])

        new_pts = []
        seg_start_idx = 0
        for pos in positions:
            while seg_start_idx < len(seg_lens) - 1 and cumulative[seg_start_idx + 1] < pos:
                seg_start_idx += 1
            seg_start = cumulative[seg_start_idx]
            seg_end = cumulative[seg_start_idx + 1]
            t = 0.0 if seg_end == seg_start else (pos - seg_start) / (seg_end - seg_start)
            pt = closed[seg_start_idx] + t * seg_vecs[seg_start_idx]
            new_pts.append(pt)

        return np.asarray(new_pts)

    resampled: list[sgeom.Polygon] = []
    for poly in polygons:
        exterior = resample_ring(np.asarray(poly.exterior.coords))
        holes = [resample_ring(np.asarray(ring.coords)) for ring in poly.interiors]
        oriented = sgeom.polygon.orient(sgeom.Polygon(exterior, holes), sign=1.0)
        resampled.append(oriented)
    return resampled


def _max_curvature(poly: sgeom.Polygon) -> float:
    coords = np.asarray(poly.exterior.coords)
    kappa, _ = _curvature_metrics(coords)
    return float(np.max(kappa)) if len(kappa) else 0.0


def _violates_constraints(
    polygons: Iterable[sgeom.Polygon],
    min_feature: float,
    max_curvature: float | None,
) -> bool:
    for p in polygons:
        if max_curvature is not None and _max_curvature(p) > max_curvature:
            return True
        if min_feature and min_feature > 0:
            shrunk = p.buffer(-0.5 * min_feature, join_style=2, mitre_limit=2.0)
            if shrunk.is_empty:
                return True
    return False


def _flatten_polygons(geom: sgeom.base.BaseGeometry) -> Iterable[sgeom.Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, sgeom.Polygon):
        return [geom]
    if isinstance(geom, sgeom.MultiPolygon):
        return list(geom.geoms)
    if hasattr(geom, "geoms"):
        polys: list[sgeom.Polygon] = []
        for sub in geom.geoms:  # type: ignore[attr-defined]
            polys.extend(_flatten_polygons(sub))
        return polys
    return []


def _ensure_valid_polygon(poly: sgeom.Polygon) -> sgeom.Polygon:
    """Repair invalid polygons that come out of spline fits.

    We keep the largest resulting polygon (closest to the intended shape) and
    re-orient it for consistent ring winding. If the input is already valid,
    it is returned unchanged.
    """

    if poly.is_valid:
        return poly

    repaired = shapely.make_valid(poly) if hasattr(shapely, "make_valid") else poly.buffer(0)
    candidates = list(_flatten_polygons(repaired))
    if not candidates:
        return poly

    best = max(candidates, key=lambda p: p.area)
    return sgeom.polygon.orient(best, sign=1.0)


def _ensure_valid_polygons(polygons: Iterable[sgeom.Polygon]) -> list[sgeom.Polygon]:
    """Repair polygons, keeping *all* resulting components."""
    repaired: list[sgeom.Polygon] = []
    for poly in polygons:
        if poly.is_valid:
            repaired.append(poly)
            continue
        fixed = shapely.make_valid(poly) if hasattr(shapely, "make_valid") else poly.buffer(0)
        for sub in _flatten_polygons(fixed):
            repaired.append(sgeom.polygon.orient(sub, sign=1.0))
    return repaired


@dataclass
class SplineParams:
    """Periodic cubic spline control points for a ring."""

    ctrl_points: np.ndarray  # shape (n_ctrl, 2)
    degree: int = 3


@dataclass
class PolygonSpline:
    """Spline parameters for an exterior ring plus holes."""

    exterior: SplineParams
    holes: list[SplineParams]


def _closed_coords(coords: np.ndarray) -> np.ndarray:
    if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
        return coords[:-1]
    return coords


def _curvature_metrics(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return curvature magnitude per vertex and cumulative arclength."""

    if len(coords) < 3:
        return np.zeros(len(coords)), np.linspace(0.0, 1.0, len(coords), endpoint=False)

    pts = np.asarray(_closed_coords(coords))
    pts = np.vstack([pts, pts[0], pts[1]])  # pad for central differences

    # First derivatives (forward/backward)
    d1 = 0.5 * (pts[2:] - pts[:-2])
    d2 = pts[2:] - 2 * pts[1:-1] + pts[:-2]

    # Curvature magnitude kappa = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    speed2 = np.sum(d1 * d1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.abs(cross) / np.power(speed2, 1.5)
    kappa[~np.isfinite(kappa)] = 0.0

    # Arclength parameter from original (un-padded) ring
    ring = _closed_coords(coords)
    segs = np.diff(np.vstack([ring, ring[0]]), axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return kappa[: len(ring)], cumlen


def ring_to_spline_params(
    coords: np.ndarray,
    n_ctrl: int = 64,
    curvature_bias: float = 0.6,
) -> SplineParams:
    """Fit a periodic cubic spline with curvature-aware control spacing."""

    if sint is None:
        raise RuntimeError("scipy is required for spline parametrization.")

    coords = _closed_coords(coords)
    if len(coords) < 3:
        return SplineParams(ctrl_points=np.asarray(coords))

    # Uniformize by arclength for stability.
    diffs = np.diff(np.vstack([coords, coords[0]]), axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cumlen[-1]
    if total_len == 0:
        raise ValueError("Degenerate ring with zero length.")

    # Curvature-aware sampling weights
    kappa, _ = _curvature_metrics(coords)
    kappa = kappa + 1e-9  # avoid zeros
    kappa_norm = kappa / np.quantile(kappa, 0.9)  # scale by 90th percentile
    kappa_norm = np.clip(kappa_norm, 0.0, 5.0)

    base_wt = 1.0 - curvature_bias
    curv_wt = curvature_bias * kappa_norm
    weights = base_wt + curv_wt

    # Build cumulative weight along arclength midpoint of each segment
    seg_wt = 0.5 * (weights + np.roll(weights, -1))
    wt_cum = np.concatenate([[0.0], np.cumsum(seg_wt * seg_lens)])
    if wt_cum[-1] == 0:
        wt_cum = np.linspace(0.0, total_len, len(wt_cum))

    target_w = np.linspace(0.0, wt_cum[-1], n_ctrl, endpoint=False)
    t_ctrl = np.interp(target_w, wt_cum, cumlen)
    xs = np.interp(t_ctrl, cumlen, np.r_[coords[:, 0], coords[0, 0]])
    ys = np.interp(t_ctrl, cumlen, np.r_[coords[:, 1], coords[0, 1]])
    ctrl = np.stack([xs, ys], axis=1)
    return SplineParams(ctrl_points=ctrl)


def spline_params_to_ring(params: SplineParams, n_samples: int = 300) -> np.ndarray:
    """Evaluate periodic spline params back to a ring."""

    if sint is None:
        raise RuntimeError("scipy is required for spline parametrization.")

    ctrl = params.ctrl_points
    n_ctrl = len(ctrl)
    t_ctrl = np.linspace(0.0, 1.0, n_ctrl, endpoint=False)
    t_eval = np.linspace(0.0, 1.0, n_samples, endpoint=False)

    # Ensure periodic endpoints match exactly for CubicSpline periodic BC.
    ctrl_periodic = np.vstack([ctrl, ctrl[0]])
    t_ctrl_periodic = np.linspace(0.0, 1.0, len(ctrl_periodic), endpoint=True)

    csx = sint.CubicSpline(t_ctrl_periodic, ctrl_periodic[:, 0], bc_type="periodic")
    csy = sint.CubicSpline(t_ctrl_periodic, ctrl_periodic[:, 1], bc_type="periodic")
    x = csx(t_eval)
    y = csy(t_eval)
    coords = np.stack([x, y], axis=1)
    return np.vstack([coords, coords[0]])


def polygon_to_spline(
    poly: sgeom.Polygon, n_ctrl: int = 64, curvature_bias: float = 0.6
) -> PolygonSpline:
    """Convert a polygon to periodic spline control points."""

    exterior = ring_to_spline_params(
        np.asarray(poly.exterior.coords), n_ctrl=n_ctrl, curvature_bias=curvature_bias
    )
    holes = []
    for ring in poly.interiors:
        holes.append(
            ring_to_spline_params(
                np.asarray(ring.coords), n_ctrl=max(12, n_ctrl // 3), curvature_bias=curvature_bias
            )
        )
    return PolygonSpline(exterior=exterior, holes=holes)


def spline_to_polygon(params: PolygonSpline, n_samples: int = 300) -> sgeom.Polygon:
    """Reconstruct polygon from spline parameters."""

    ext = spline_params_to_ring(params.exterior, n_samples=n_samples)
    holes = [spline_params_to_ring(hp, n_samples=max(30, n_samples // 4)) for hp in params.holes]
    return sgeom.Polygon(ext, holes)


def polygons_to_spline(
    polygons: Sequence[sgeom.Polygon], n_ctrl: int, curvature_bias: float
) -> list[PolygonSpline]:
    """Vectorized helper: polygons -> list of spline params."""
    return [
        polygon_to_spline(poly, n_ctrl=n_ctrl, curvature_bias=curvature_bias) for poly in polygons
    ]


def spline_to_polygons(params_list: Sequence[PolygonSpline], n_samples: int) -> list[sgeom.Polygon]:
    """Vectorized helper: list of spline params -> polygons."""
    polys: list[sgeom.Polygon] = []
    for params in params_list:
        poly = spline_to_polygon(params, n_samples=n_samples)
        poly = _ensure_valid_polygon(poly)
        polys.append(poly)
    return polys


def plot_polygons(mask: np.ndarray, polygons: Sequence[sgeom.Polygon], output: str) -> None:
    """Plot the mask and polygon outlines side by side and save to disk."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(mask, origin="upper", cmap="gray_r")
    axes[0].set_title("Binary mask (synthetic CustomMedium slice)")
    axes[0].set_axis_off()

    if polygons:
        patches: list[MplPolygon] = []
        for poly in polygons:
            patches.append(MplPolygon(np.asarray(poly.exterior.coords), closed=True))
            coords = np.asarray(poly.exterior.coords)
            axes[1].plot(*coords.T, color="black", lw=0.7)
            axes[1].scatter(coords[:, 0], coords[:, 1], s=5, color="orange", zorder=3)
            for interior in poly.interiors:
                icoords = np.asarray(interior.coords)
                axes[1].plot(*icoords.T, color="tomato", lw=0.6)
                axes[1].scatter(icoords[:, 0], icoords[:, 1], s=4, color="red", zorder=3)

        collection = PatchCollection(
            patches,
            facecolor="#4C78A8",
            edgecolor="black",
            linewidth=0.6,
            alpha=0.6,
        )
        axes[1].add_collection(collection)

        bounds = np.asarray([poly.bounds for poly in polygons])
        minx, miny = bounds[:, :2].min(axis=0)
        maxx, maxy = bounds[:, 2:].max(axis=0)
        span = max(maxx - minx, maxy - miny)
        pad = 0.05 * span if span > 0 else 0.5
        axes[1].set_xlim(minx - pad, maxx + pad)
        axes[1].set_ylim(miny - pad, maxy + pad)
    else:
        axes[1].text(0.5, 0.5, "No polygons", ha="center", va="center")

    axes[1].set_aspect("equal")
    axes[1].set_title("Polygonized and cleaned")
    axes[1].set_axis_off()

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_spline_reconstruction(
    polys: Sequence[sgeom.Polygon],
    ctrl_counts: Sequence[int],
    output: str,
    n_samples: int = 300,
    curvature_bias: float = 0.6,
) -> None:
    """Plot original polygons vs several spline reconstructions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Scale ctrl points per polygon so larger perimeters get proportionally more samples.
    perims = [p.length for p in polys]
    perim_max = max(perims) if perims else 1.0
    min_ctrl = 32

    params_per_ctrl = []
    for ctrl_max in ctrl_counts:
        scaled_params = []
        for poly, perim in zip(polys, perims):
            n_ctrl = max(min_ctrl, int(np.ceil(ctrl_max * (perim / perim_max))))
            scaled_params.append(
                polygon_to_spline(poly, n_ctrl=n_ctrl, curvature_bias=curvature_bias)
            )
        params_per_ctrl.append((ctrl_max, scaled_params))

    fig, axes = plt.subplots(1, len(ctrl_counts) + 1, figsize=(4 * (len(ctrl_counts) + 1), 4))

    def draw(ax, polygons, title):
        for polygon in polygons:
            coords = np.asarray(polygon.exterior.coords)
            ax.fill(
                coords[:, 0],
                coords[:, 1],
                color="#4C78A8",
                alpha=0.5,
                edgecolor="black",
                linewidth=0.8,
            )
            ax.plot(coords[:, 0], coords[:, 1], color="black", linewidth=0.8)
            for ring in polygon.interiors:
                rc = np.asarray(ring.coords)
                ax.plot(rc[:, 0], rc[:, 1], color="tomato", linewidth=0.6)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_axis_off()

    draw(axes[0], polys, "Original")

    for ax, (ctrl_max, params) in zip(axes[1:], params_per_ctrl):
        recon_polys = spline_to_polygons(params, n_samples=n_samples)
        draw(ax, recon_polys, f"≤{ctrl_max} ctrl (scaled)")

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_spline_perturb_compare(
    polys: Sequence[sgeom.Polygon],
    polys_mask: np.ndarray,
    n_ctrl: int,
    perturb_scale: float,
    perturb_sigma_frac: float,
    output: str,
    n_samples: int,
    target_spacing: float,
    min_spacing: float,
    max_spacing: float,
    curvature_bias: float,
    min_feature: float,
    max_curvature: float | None,
) -> None:
    """Plot base spline recon, perturbed version, and a visual diff overlay."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Perimeter-scaled control counts (consistent with comparison plot)
    perims = [p.length for p in polys]
    perim_max = max(perims) if perims else 1.0
    min_ctrl = 16

    base_params = []
    for poly, perim in zip(polys, perims):
        n_ctrl_poly = max(min_ctrl, int(np.ceil(n_ctrl * (perim / perim_max))))
        base_params.append(
            polygon_to_spline(poly, n_ctrl=n_ctrl_poly, curvature_bias=curvature_bias)
        )
    base_recon = spline_to_polygons(base_params, n_samples=n_samples)
    base_recon = resample_polygons(
        base_recon,
        target_spacing=target_spacing,
        min_spacing=min_spacing,
        max_spacing=max_spacing,
    )

    def smooth_delta(delta: np.ndarray, sigma_pts: float) -> np.ndarray:
        """Circularly smooth delta along control-point index with Gaussian in freq domain."""
        n = delta.shape[0]
        if sigma_pts is None or sigma_pts <= 0:
            return delta
        freqs = np.arange(n // 2 + 1)
        # sigma in index space; transfer to freq domain gaussian
        damping = np.exp(-0.5 * ((2 * np.pi * freqs / n) * sigma_pts) ** 2)
        delta_fft = np.fft.rfft(delta, axis=0)
        delta_fft *= damping[:, None]
        return np.fft.irfft(delta_fft, n=n, axis=0)

    def bandpassed_normal_noise(
        n: int, sigma_fine: float, sigma_coarse: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Generate zero-mean, unit-std noise (no smoothing requested)."""
        noise = rng.standard_normal((n, 1))
        noise -= noise.mean(axis=0, keepdims=True)
        noise /= np.std(noise) + 1e-9
        return noise

    def normals_from_ctrl(ctrl: np.ndarray) -> np.ndarray:
        """Compute unit outward-ish normals from control polygon."""
        closed = np.vstack([ctrl, ctrl[0]])
        tangents = np.diff(closed, axis=0)
        centered_tan = 0.5 * (tangents + np.roll(tangents, 1, axis=0))
        normals = np.stack([-centered_tan[:, 1], centered_tan[:, 0]], axis=1)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        return normals / (norms + 1e-12)

    rng = np.random.default_rng(0)
    perturbed_polys: list[sgeom.Polygon] = []
    for params, poly, perim in zip(base_params, polys, perims):
        n = params.exterior.ctrl_points.shape[0]
        spacing = poly.length / float(n) if n else 1.0
        ext_noise = bandpassed_normal_noise(
            n,
            sigma_fine=max(3.0, 0.04 * n),
            sigma_coarse=max(12.0, 0.30 * n),
            rng=rng,
        )
        if perturb_sigma_frac and perturb_sigma_frac > 0:
            ext_noise = smooth_delta(ext_noise, sigma_pts=perturb_sigma_frac * n)
        ext_unit_delta = ext_noise * normals_from_ctrl(params.exterior.ctrl_points) * spacing

        hole_unit_deltas: list[np.ndarray] = []
        for hole_params, ring in zip(params.holes, poly.interiors):
            n_h = hole_params.ctrl_points.shape[0]
            spacing_h = sgeom.LineString(ring.coords).length / float(n_h)
            noise_h = bandpassed_normal_noise(
                n_h,
                sigma_fine=max(3.0, 0.04 * n_h),
                sigma_coarse=max(12.0, 0.30 * n_h),
                rng=rng,
            )
            if perturb_sigma_frac and perturb_sigma_frac > 0:
                noise_h = smooth_delta(noise_h, sigma_pts=perturb_sigma_frac * n_h)
            hole_unit_deltas.append(
                noise_h * normals_from_ctrl(hole_params.ctrl_points) * spacing_h
            )

        scales = [1.0, 0.7, 0.5, 0.35]
        best_candidate: list[sgeom.Polygon] | None = None
        best_ratio = np.inf
        for scale in scales:
            ext_ctrl = params.exterior.ctrl_points + perturb_scale * scale * ext_unit_delta
            holes_ctrl = [
                SplineParams(
                    ctrl_points=h.ctrl_points + perturb_scale * scale * delta, degree=h.degree
                )
                for h, delta in zip(params.holes, hole_unit_deltas)
            ]
            candidate_params = PolygonSpline(
                exterior=SplineParams(ctrl_points=ext_ctrl, degree=params.exterior.degree),
                holes=holes_ctrl,
            )
            candidate = spline_to_polygons([candidate_params], n_samples=n_samples)
            candidate = resample_polygons(
                candidate,
                target_spacing=target_spacing,
                min_spacing=min_spacing,
                max_spacing=max_spacing,
            )
            candidate = _ensure_valid_polygons(candidate)
            if not candidate:
                # Skip collapsed geometry; keep looking for a viable perturbation.
                continue
            if _violates_constraints(
                candidate, min_feature=min_feature, max_curvature=max_curvature
            ):
                continue
            area = sum(p.area for p in candidate)
            if area <= 0:
                continue
            ratio = abs(area - poly.area) / max(poly.area, 1e-9)
            if ratio < best_ratio:
                best_ratio = ratio
                best_candidate = candidate
            if 0.7 <= area / max(poly.area, 1e-9) <= 1.3:
                best_candidate = candidate
                break
        if best_candidate is None:
            best_candidate = resample_polygons(
                [poly],
                target_spacing=target_spacing,
                min_spacing=min_spacing,
                max_spacing=max_spacing,
            )

        # Ensure the perturbed geometry still covers the original component's interior; if not, fall back.
        rep_pt = poly.representative_point()
        if not any(candidate.contains(rep_pt) for candidate in best_candidate):
            best_candidate = resample_polygons(
                [poly],
                target_spacing=target_spacing,
                min_spacing=min_spacing,
                max_spacing=max_spacing,
            )
        perturbed_polys.extend(best_candidate)

    # Ensure every original component is still represented after perturbation.
    perturbed_recon = list(perturbed_polys)
    for poly in polys:
        rep_pt = poly.representative_point()
        if not any(candidate.contains(rep_pt) for candidate in perturbed_recon):
            perturbed_recon.extend(
                resample_polygons(
                    [poly],
                    target_spacing=target_spacing,
                    min_spacing=min_spacing,
                    max_spacing=max_spacing,
                )
            )

    # Also ensure coverage of the base spline reconstruction components.
    for base_poly in base_recon:
        rep_pt = base_poly.representative_point()
        if not any(candidate.contains(rep_pt) for candidate in perturbed_recon):
            perturbed_recon.extend(
                resample_polygons(
                    [base_poly],
                    target_spacing=target_spacing,
                    min_spacing=min_spacing,
                    max_spacing=max_spacing,
                )
            )

    # Preserve holes from the base reconstruction: carve them back if they were filled.
    hole_polys = [sgeom.Polygon(ring) for poly in base_recon for ring in poly.interiors]
    if hole_polys:
        pert_union = shapely.union_all(perturbed_recon, grid_size=target_spacing)
        holes_union = shapely.union_all(hole_polys, grid_size=target_spacing)
        carved = pert_union.difference(holes_union)
        perturbed_recon = resample_polygons(
            _ensure_valid_polygons(_flatten_polygons(carved)),
            target_spacing=target_spacing,
            min_spacing=min_spacing,
            max_spacing=max_spacing,
        )

    # Guarantee no component loss by merging the perturbed set with the base reconstruction.
    merged = shapely.union_all(list(perturbed_recon) + list(base_recon), grid_size=target_spacing)
    perturbed_recon = _ensure_valid_polygons(_flatten_polygons(merged))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    def add_polygon_patch(ax, poly, facecolor="#4C78A8", edgecolor="black", lw=0.8):
        """Plot polygon with holes correctly punched out."""
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path

        def ring_to_path(ring):
            coords = np.asarray(ring.coords)
            if len(coords) == 0:
                return [], []
            codes = [Path.MOVETO] + [Path.LINETO] * (len(coords) - 2) + [Path.CLOSEPOLY]
            return coords, codes

        vertices = []
        codes = []
        ext_v, ext_c = ring_to_path(poly.exterior)
        vertices.extend(ext_v)
        codes.extend(ext_c)
        for hole in poly.interiors:
            hv, hc = ring_to_path(hole)
            vertices.extend(hv)
            codes.extend(hc)
        path = Path(vertices, codes)
        ax.add_patch(PathPatch(path, facecolor=facecolor, edgecolor=edgecolor, lw=lw, alpha=0.55))

    def draw(ax, polygons, title, facecolor="#4C78A8", edgecolor="black"):
        for poly in polygons:
            add_polygon_patch(ax, poly, facecolor=facecolor, edgecolor=edgecolor, lw=0.8)
            for ring in poly.interiors:
                rc = np.asarray(ring.coords)
                ax.plot(rc[:, 0], rc[:, 1], color="tomato", linewidth=0.6)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title)

    # Top-left: original mask
    axes[0, 0].imshow(polys_mask, origin="upper", cmap="gray_r")
    axes[0, 0].set_title("CustomMedium mask")
    axes[0, 0].set_axis_off()

    # Top-right: base spline reconstruction
    draw(axes[0, 1], base_recon, f"Spline (ctrl {n_ctrl})")

    # Bottom-left: perturbed reconstruction
    draw(axes[1, 0], perturbed_recon, "Perturbed")

    # Bottom-right: overlay
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_axis_off()
    for poly in base_recon:
        c = np.asarray(poly.exterior.coords)
        axes[1, 1].plot(c[:, 0], c[:, 1], color="black", linewidth=0.8)
    for poly in perturbed_recon:
        c = np.asarray(poly.exterior.coords)
        axes[1, 1].plot(c[:, 0], c[:, 1], color="crimson", linewidth=0.9)
    axes[1, 1].set_title("Overlay (red = perturbed)")

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=192, help="Grid resolution on each side.")
    parser.add_argument(
        "--extent",
        type=float,
        default=10.0,
        help="Physical span of the grid in the x/y directions. Used to infer pixel size.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Absolute threshold for binarizing; defaults to a quantile cut.",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.6,
        help="If no threshold is set, the quantile used to binarize the filtered noise.",
    )
    parser.add_argument("--smoothing", type=float, default=2.3, help="Gaussian smoothing sigma.")
    parser.add_argument(
        "--pixel-size",
        type=float,
        default=None,
        help="Physical size of a pixel; defaults to extent/size.",
    )
    parser.add_argument("--snap", type=float, default=None, help="Grid snap size; 0 disables.")
    parser.add_argument(
        "--simplify", type=float, default=None, help="Simplify tolerance; 0/None disables."
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=None,
        help="Minimum polygon area to keep; defaults to 2 pixel^2.",
    )
    parser.add_argument(
        "--min-hole-area",
        type=float,
        default=None,
        help="Minimum hole area to keep; defaults to min-area.",
    )
    parser.add_argument(
        "--target-spacing",
        type=float,
        default=None,
        help="Target segment length when resampling polygon vertices.",
    )
    parser.add_argument(
        "--min-spacing",
        type=float,
        default=None,
        help="Minimum allowed segment length after resampling; 0 disables.",
    )
    parser.add_argument(
        "--max-spacing",
        type=float,
        default=None,
        help="Maximum allowed segment length after resampling; 0 disables.",
    )
    parser.add_argument("--output", type=str, default="demo_polys.png", help="Output image path.")
    parser.add_argument(
        "--spline-output",
        type=str,
        default="demo_spline.png",
        help="Spline reconstruction comparison figure.",
    )
    parser.add_argument(
        "--spline-ctrls",
        type=int,
        nargs="+",
        default=[256, 512, 1024],
        help="Spline control-point counts to visualize.",
    )
    parser.add_argument(
        "--spline-perturb-output",
        type=str,
        default="demo_spline_perturb.png",
        help="Base vs perturbed vs overlay for the max spline ctrl setting.",
    )
    parser.add_argument(
        "--spline-perturb-scale",
        type=float,
        default=0.20,
        help="Stddev of Gaussian noise added to spline control points for perturb plot.",
    )
    parser.add_argument(
        "--spline-perturb-sigma-frac",
        type=float,
        default=0.08,
        help="Gaussian smoothing (as fraction of ctrl count) applied to perturbation along the ring.",
    )
    parser.add_argument(
        "--curvature-bias",
        type=float,
        default=0.2,
        help="Fraction of control-point density driven by curvature (0=uniform, 1=all curvature).",
    )
    parser.add_argument(
        "--min-feature",
        type=float,
        default=0.0,
        help="Minimum printable feature size (gap/linewidth). Perturbations violating this are rejected.",
    )
    parser.add_argument(
        "--max-curvature",
        type=float,
        default=None,
        help="Optional curvature cap (1/length units). Candidates exceeding this are rejected.",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility.")
    args = parser.parse_args()

    pixel_size = (
        args.pixel_size if args.pixel_size is not None else (args.extent / float(args.size))
    )
    span = pixel_size * args.size
    origin = (-0.5 * span, -0.5 * span)

    mask = generate_mask(
        size=args.size,
        threshold=args.threshold,
        smoothing=args.smoothing,
        quantile=args.quantile,
        seed=args.seed,
    )
    polygons = mask_to_polygons(mask, pixel_size=pixel_size, origin=origin)

    simplify = args.simplify
    if simplify is None:
        simplify = 0.0
    if simplify <= 0:
        simplify = None

    snap = args.snap if args.snap and args.snap > 0 else None
    min_area = args.min_area if args.min_area is not None else (0.0)
    min_hole_area = args.min_hole_area if args.min_hole_area is not None else (0.0)

    polygons = cleanup_polygons(
        polygons,
        min_area=min_area,
        min_hole_area=min_hole_area,
        snap=snap,
        simplify=simplify,
    )

    target_spacing = args.target_spacing or (1.2 * pixel_size)
    min_spacing = args.min_spacing if args.min_spacing is not None else (0.6 * pixel_size)
    max_spacing = args.max_spacing if args.max_spacing is not None else (2.0 * pixel_size)
    polygons = resample_polygons(
        polygons,
        target_spacing=target_spacing,
        min_spacing=min_spacing,
        max_spacing=max_spacing,
    )

    print(f"Mask cells on: {mask.sum()} | polygons: {len(polygons)}")
    plot_polygons(mask, polygons, args.output)
    print(f"Wrote demo figure to {args.output}")

    if args.spline_output and polygons:
        max_len = max(len(p.exterior.coords) for p in polygons)
        ctrl_counts = list(args.spline_ctrls)
        if max_len not in ctrl_counts:
            ctrl_counts = ctrl_counts + [max_len]
        plot_spline_reconstruction(
            polygons,
            ctrl_counts=ctrl_counts,
            output=args.spline_output,
            n_samples=max_len,
            curvature_bias=args.curvature_bias,
        )
        print(f"Wrote spline comparison figure to {args.spline_output}")

    if args.spline_perturb_output and polygons:
        max_len = max(len(p.exterior.coords) for p in polygons)
        n_ctrl = max(args.spline_ctrls) if args.spline_ctrls else 1024
        plot_spline_perturb_compare(
            polygons,
            polys_mask=mask,
            n_ctrl=n_ctrl,
            perturb_scale=args.spline_perturb_scale,
            perturb_sigma_frac=args.spline_perturb_sigma_frac,
            output=args.spline_perturb_output,
            n_samples=max_len,
            target_spacing=target_spacing,
            min_spacing=min_spacing,
            max_spacing=max_spacing,
            curvature_bias=args.curvature_bias,
            min_feature=args.min_feature,
            max_curvature=args.max_curvature,
        )
        print(f"Wrote spline perturb comparison figure to {args.spline_perturb_output}")


if __name__ == "__main__":
    main()
