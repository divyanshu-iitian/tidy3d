#!/usr/bin/env -S poetry run python

"""Differentiable spline-to-polygon demo using HIPS autograd.

Run with:
    poetry run python demo_autograd_spline.py

It optimizes periodic cubic B-spline control points to match a target circle,
showing that gradients flow from a distance loss back to the control points.
No Shapely/GEOS ops are used in the differentiated path; everything is
pure autograd.numpy.
"""

from __future__ import annotations

import argparse
import math
from typing import Tuple

import autograd.numpy as np
from autograd import grad

# ---------- Geometry helpers (all differentiable with autograd) ----------


def periodic_bspline_curve(ctrl: np.ndarray, n_samples: int = 512) -> np.ndarray:
    """Evaluate a periodic, uniform cubic B-spline.

    ctrl: (M, 2) control points, implicitly periodic.
    n_samples: number of points to sample along the closed curve.
    """

    m = ctrl.shape[0]
    if m < 4:
        raise ValueError("Need at least 4 control points for a cubic B-spline")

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
    """Mean squared distance between two equal-length point sets."""

    return np.mean(np.sum((a - b) ** 2, axis=1))


def procrustes_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Align point set a to b with optimal translation, rotation, and scale."""

    a_c = a - np.mean(a, axis=0, keepdims=True)
    b_c = b - np.mean(b, axis=0, keepdims=True)

    # Optimal 2D rotation from cross-covariance (closed form; autograd-friendly).
    x1, y1 = a_c[:, 0], a_c[:, 1]
    x2, y2 = b_c[:, 0], b_c[:, 1]
    sxx_yy = np.sum(x1 * x2 + y1 * y2)
    sxy_yx = np.sum(x1 * y2 - y1 * x2)
    theta = np.arctan2(sxy_yx, sxx_yy)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    a_rot = a_c @ rot.T

    # Optimal isotropic scale
    denom = np.sum(a_rot * a_rot) + 1e-9
    scale = np.sum(a_rot * b_c) / denom

    return scale * a_rot


# ---------- Loss + grad ----------


def loss_fn(
    ctrl: np.ndarray, target: np.ndarray, lam_curv: float, lam_perim: float, lam_center: float
) -> float:
    pts = periodic_bspline_curve(ctrl)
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


# ---------- Demo script ----------


def make_circle(
    n: int, radius: float = 4.0, center: Tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    ang = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    x = center[0] + radius * np.cos(ang)
    y = center[1] + radius * np.sin(ang)
    return np.stack([x, y], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lam-curv", type=float, default=0.02)
    parser.add_argument("--lam-perim", type=float, default=0.01)
    parser.add_argument("--lam-center", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--plot", action="store_true", help="Save comparison plot to demo_autograd.png"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Target: clean circle
    target = make_circle(512, radius=4.0)

    # Initial control points: noisy rounded square
    ctrl = make_circle(64, radius=4.2)
    ctrl += 0.1 * rng.standard_normal(ctrl.shape)

    grad_f = grad(
        lambda c: loss_fn(
            c.reshape(ctrl.shape), target, args.lam_curv, args.lam_perim, args.lam_center
        )
    )

    losses = []
    ctrl_flat = ctrl.reshape(-1)

    # Simple Adam optimizer
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m = np.zeros_like(ctrl_flat)
    v = np.zeros_like(ctrl_flat)
    for step in range(args.steps):
        g = grad_f(ctrl_flat)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mhat = m / (1 - beta1 ** (step + 1))
        vhat = v / (1 - beta2 ** (step + 1))
        ctrl_flat = ctrl_flat - args.lr * mhat / (np.sqrt(vhat) + eps)

        loss_val = loss_fn(
            ctrl_flat.reshape(ctrl.shape), target, args.lam_curv, args.lam_perim, args.lam_center
        )
        losses.append(loss_val)
        if step in (0, args.steps - 1):
            print(f"step {step:03d} | loss {loss_val:.5f} | grad norm {np.linalg.norm(g):.4f}")

    ctrl_opt = ctrl_flat.reshape(ctrl.shape)
    pred_init = periodic_bspline_curve(ctrl)
    pred_opt = periodic_bspline_curve(ctrl_opt)

    print(f"initial loss: {losses[0]:.5f} -> final loss: {losses[-1]:.5f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].plot(target[:, 0], target[:, 1], "k", lw=1.0, label="target")
        ax[0].plot(pred_init[:, 0], pred_init[:, 1], "C1", lw=1.0, label="init")
        ax[0].set_title("Init vs target")
        ax[1].plot(target[:, 0], target[:, 1], "k", lw=1.0)
        ax[1].plot(pred_opt[:, 0], pred_opt[:, 1], "C2", lw=1.0, label="opt")
        ax[1].set_title("Optimized")
        ax[2].plot(losses, color="C3")
        ax[2].set_title("Loss")
        for a in ax[:2]:
            a.set_aspect("equal")
            a.axis("off")
        fig.tight_layout()
        fig.savefig("demo_autograd.png", dpi=200)
        print("Saved demo_autograd.png")


if __name__ == "__main__":
    main()
