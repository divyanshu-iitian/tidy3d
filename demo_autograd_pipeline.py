"""End-to-end differentiable prototype tying the mask→polygon pipeline to autograd.

- Uses `demo_custom_to_polyslab` to generate a synthetic mask and polygon set (non-diff).
- Extracts one target boundary (largest component) and builds a periodic spline.
- Runs an autograd-based optimization on spline control points to match the target boundary.
- Saves a diagnostic plot `demo_autograd_pipeline.png` showing target, init, and optimized fits.

Run:
    poetry run python demo_autograd_pipeline.py --plot

This keeps the gradient path Shapely-free; all differentiable math stays in autograd.numpy.
"""

from __future__ import annotations

import argparse

import autograd.numpy as np
from autograd import grad

import demo_custom_to_polyslab as geom

# ---------- Spline evaluation (pure autograd) ----------


def periodic_bspline_curve(ctrl: np.ndarray, n_samples: int = 512) -> np.ndarray:
    """Evaluate uniform periodic cubic B-spline through control points.

    ctrl: (M, 2)
    n_samples: number of samples on the closed curve (first == last implicit)
    """

    m = ctrl.shape[0]
    if m < 4:
        raise ValueError("Need at least 4 control points for cubic B-spline")

    u = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    s = u * m
    i0 = np.floor(s).astype(int)
    t = s - i0

    def idx(offset: int) -> np.ndarray:
        return (i0 + offset) % m

    b0 = ((-(t**3)) + 3 * t**2 - 3 * t + 1) / 6.0
    b1 = (3 * t**3 - 6 * t**2 + 4) / 6.0
    b2 = (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6.0
    b3 = t**3 / 6.0

    pts = (
        b0[:, None] * ctrl[idx(-1)]
        + b1[:, None] * ctrl[idx(0)]
        + b2[:, None] * ctrl[idx(1)]
        + b3[:, None] * ctrl[idx(2)]
    )
    return pts


def poly_perimeter(pts: np.ndarray):
    d = np.diff(np.vstack([pts, pts[0]]), axis=0)
    return np.sum(np.sqrt(np.sum(d * d, axis=1)))


def poly_curvature_sq_mean(pts: np.ndarray):
    ring = np.vstack([pts, pts[0], pts[1]])
    d1 = 0.5 * (ring[2:] - ring[:-2])
    d2 = ring[2:] - 2 * ring[1:-1] + ring[:-2]
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    speed2 = np.sum(d1 * d1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = cross / np.power(speed2, 1.5)
    kappa = np.nan_to_num(kappa)
    return np.mean(kappa * kappa)


def l2_pointwise(a: np.ndarray, b: np.ndarray):
    return np.mean(np.sum((a - b) ** 2, axis=1))


def procrustes_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Align a to b via translation+rotation+isotropic scale (differentiable)."""

    a_c = a - np.mean(a, axis=0, keepdims=True)
    b_c = b - np.mean(b, axis=0, keepdims=True)
    x1, y1 = a_c[:, 0], a_c[:, 1]
    x2, y2 = b_c[:, 0], b_c[:, 1]
    sxx_yy = np.sum(x1 * x2 + y1 * y2)
    sxy_yx = np.sum(x1 * y2 - y1 * x2)
    theta = np.arctan2(sxy_yx, sxx_yy)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    a_rot = a_c @ rot.T
    denom = np.sum(a_rot * a_rot) + 1e-9
    scale = np.sum(a_rot * b_c) / denom
    return scale * a_rot


def loss_fn(
    ctrl: np.ndarray,
    target: np.ndarray,
    lam_curv: float,
    lam_perim: float,
    lam_center: float,
    n_samples: int,
) -> float:
    pts = periodic_bspline_curve(ctrl, n_samples=n_samples)
    pts_aligned = procrustes_align(pts, target)
    tgt_c = target - np.mean(target, axis=0, keepdims=True)
    data = l2_pointwise(pts_aligned, tgt_c)
    curv = poly_curvature_sq_mean(pts)
    perim = poly_perimeter(pts)
    target_perim = poly_perimeter(target)
    perim_pen = (perim - target_perim) ** 2
    centroid = np.mean(pts, axis=0)
    center_pen = lam_center * np.sum(centroid * centroid)
    return data + lam_curv * curv + lam_perim * perim_pen + center_pen


# ---------- Target extraction ----------


def largest_polygon(polys):
    return max(polys, key=lambda p: p.area)


def sample_ring(poly, n_samples: int) -> np.ndarray:
    coords = np.asarray(poly.exterior.coords)
    diffs = np.diff(coords, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    s = np.linspace(0.0, total, n_samples, endpoint=False)
    x = np.interp(s, cum, coords[:, 0])
    y = np.interp(s, cum, coords[:, 1])
    return np.stack([x, y], axis=1)


# ---------- Main ----------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lam-curv", type=float, default=0.02)
    ap.add_argument("--lam-perim", type=float, default=0.01)
    ap.add_argument("--lam-center", type=float, default=1.0)
    ap.add_argument("--ctrl", type=int, default=96, help="Number of spline control points")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true", help="Save demo_autograd_pipeline.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # --- Geometry pipeline (non-diff) ---
    pixel_size = 10.0 / 192
    origin = (-5.0, -5.0)
    mask = geom.generate_mask()
    polys = geom.mask_to_polygons(mask, pixel_size=pixel_size, origin=origin)
    polys = geom.cleanup_polygons(polys, min_area=0.0, min_hole_area=0.0, snap=None, simplify=None)
    polys = geom.resample_polygons(
        polys,
        target_spacing=1.2 * pixel_size,
        min_spacing=0.6 * pixel_size,
        max_spacing=2.0 * pixel_size,
    )
    tgt_poly = largest_polygon(polys)

    # Target samples (fixed, not in grad path)
    n_target = 720
    target = sample_ring(tgt_poly, n_samples=n_target)

    # Init control points: perturb sparse samples of target
    ctrl_init = sample_ring(tgt_poly, n_samples=args.ctrl)
    ctrl_init += 0.3 * pixel_size * rng.standard_normal(ctrl_init.shape)

    n_samples = len(target)
    grad_f = grad(
        lambda c: loss_fn(
            c.reshape(ctrl_init.shape),
            target,
            args.lam_curv,
            args.lam_perim,
            args.lam_center,
            n_samples,
        )
    )

    ctrl_flat = ctrl_init.reshape(-1)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m = np.zeros_like(ctrl_flat)
    v = np.zeros_like(ctrl_flat)
    losses = []

    for step in range(args.steps):
        g = grad_f(ctrl_flat)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mhat = m / (1 - beta1 ** (step + 1))
        vhat = v / (1 - beta2 ** (step + 1))
        ctrl_flat = ctrl_flat - args.lr * mhat / (np.sqrt(vhat) + eps)
        loss_val = loss_fn(
            ctrl_flat.reshape(ctrl_init.shape),
            target,
            args.lam_curv,
            args.lam_perim,
            args.lam_center,
            n_samples,
        )
        losses.append(loss_val)
        if step in (0, args.steps - 1):
            print(f"step {step:04d} | loss {loss_val:.6f} | grad norm {np.linalg.norm(g):.4f}")

    ctrl_opt = ctrl_flat.reshape(ctrl_init.shape)
    curve_init = periodic_bspline_curve(ctrl_init, n_samples=n_target)
    curve_opt = periodic_bspline_curve(ctrl_opt, n_samples=n_target)

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].plot(target[:, 0], target[:, 1], "k", lw=1.0, label="target")
        ax[0].plot(curve_init[:, 0], curve_init[:, 1], color="#E39136", lw=1.0, label="init")
        ax[0].set_title("Target vs init")

        ax[1].plot(target[:, 0], target[:, 1], "k", lw=1.0, label="target")
        ax[1].plot(curve_opt[:, 0], curve_opt[:, 1], color="#2E8B57", lw=1.0, label="opt")
        ax[1].set_title("Optimized")

        ax[2].plot(losses, color="#C23B22")
        ax[2].set_title("Loss")
        ax[2].set_xlabel("step")

        for i in (0, 1):
            ax[i].set_aspect("equal")
            ax[i].axis("off")
        fig.tight_layout()
        fig.savefig("demo_autograd_pipeline.png", dpi=200)
        print("Saved demo_autograd_pipeline.png")


if __name__ == "__main__":
    main()
