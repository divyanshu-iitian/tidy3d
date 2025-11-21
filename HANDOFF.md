# Handoff: Polygon → Spline Refinement & Differentiable Demos

## Overview
This repo now has three relevant entry points:

1. **`demo_custom_to_polyslab.py`** – end-to-end geometry pipeline for synthetic CustomMedium slices: random mask → polygons (marching squares or pixel union) → cleanup (snap/simplify/validity) → resampling → plotting (polygons, spline comparison, spline perturbation). This is *not differentiable*; it leans on Shapely/ndimage/Matplotlib.
2. **`demo_autograd_spline.py`** – minimal, fully differentiable spline demo using HIPS autograd. Fits a periodic cubic B-spline to a target (default: circle) with smooth losses (L2 after Procrustes alignment + curvature + perimeter + centroid). Shows gradients flow to control points; outputs `demo_autograd.png`.
3. **`demo_autograd_pipeline.py`** – bridge script: uses the geometry pipeline to get a target polygon, samples its boundary, and runs the autograd spline optimizer on that boundary. Saves `demo_autograd_pipeline.png` with target vs init vs optimized and the loss curve. Differentiable path is numpy-only; Shapely is kept outside the grad path.

## Key Design Choices & Reasoning
- **Curvature-aware control placement (geometry pipeline):** Control-point density in `demo_custom_to_polyslab.py` biases toward high-curvature regions (default `--curvature-bias 0.2`) to preserve features while limiting total DOFs. Min control points per ring raised to 32 for better small-feature retention.
- **Resampling & cleanup:** Edges are resampled to ~uniform spacing with min/max clamps. Validity repairs, hole filtering, and optional snap/simplify keep polygons well-formed before downstream use.
- **Perturbations:** Noise along normals is smoothed in index space to avoid jagged outlines; constraints can reject candidates that collapse components or violate min-feature/curvature caps. Final unions ensure no islands/holes are lost after perturbation.
- **Differentiable core (autograd demos):**
  - Periodic cubic B-spline evaluation coded in pure `autograd.numpy` (no Shapely).
  - Loss uses Procrustes alignment (translation/rotation/isotropic scale) to remove trivial pose/scale differences; penalties on curvature, perimeter, and centroid keep shapes plausible and centered.
  - Optimizer switched to Adam for stable convergence.
- **Separation of concerns:** Anything Shapely/GEOS/Matplotlib stays out of the autograd tape. Only numpy ops appear in the gradient path.

## How to Run
- Geometry pipeline & plots:
  ```bash
  poetry run python demo_custom_to_polyslab.py \
    --spline-output demo_spline.png \
    --spline-perturb-output demo_spline_perturb.png \
    --spline-ctrls 256 512 1024 \
    --curvature-bias 0.2
  ```
- Differentiable spline toy (circle):
  ```bash
  poetry run python demo_autograd_spline.py --plot
  ```
  Produces `demo_autograd.png`; final loss ~1e-3 and optimized curve overlaps the circle.
- End-to-end differentiable pipeline on synthetic mask:
  ```bash
  poetry run python demo_autograd_pipeline.py --plot
  ```
  Generates a mask, extracts the largest polygon, fits a spline via autograd, and saves `demo_autograd_pipeline.png`.

## Integration Guidance
- For *real* CustomMedium data: swap mask generation with actual slices, reuse `mask_to_polygons` / cleanup / resample, then feed the target ring samples into the autograd optimizer (as in the pipeline script). Keep Shapely steps outside gradients.
- For `td.PolySlab`: use the optimized spline samples (or their control points) as vertices; `PolySlab` vertices are differentiable, so gradients from your simulator can flow back through the spline evaluation.
- To enforce fabrication constraints in a differentiable way: extend the autograd loss with penalties for min feature (pairwise distance or SDF surrogate) and curvature caps; keep geometric validity checks (buffers/unions) as non-differentiable guards only.

## Current Defaults & Important Flags
- `demo_custom_to_polyslab.py`:
  - `--curvature-bias` (default 0.2), `--spline-ctrls` include an auto high-fidelity column (max boundary length).
  - Perturbation smoothing uses `--spline-perturb-sigma-frac`; min-feature / max-curvature guards available.
- `demo_autograd_spline.py`:
  - Steps 800, lr 0.02, weights: `lam_curv=0.02`, `lam_perim=0.01`, `lam_center=1.0`, control points 64 with mild noise.
- `demo_autograd_pipeline.py`:
  - Steps 800, lr 0.02, same loss weights, control points default 96, target samples 720.

## Limitations / Next Steps
- Shapely remains non-differentiable: keep it out of any training loop; use it only for preprocessing/validation.
- Fabrication constraints in the autograd loss are minimal; could add explicit min-gap/linewidth penalties via distance fields or pairwise spacing.
- The pipeline currently optimizes only the largest component; extend to multi-component shapes by batching rings.
- Random mask seed fixed at 0 in scripts; parameterize seeds if you want varied test cases.

## Files Touched
- `demo_custom_to_polyslab.py` – curvature-aware control placement, smoothed perturbations, coverage fixes, added curvature/min-feature flags, auto high-fidelity spline panel.
- `demo_autograd_spline.py` – differentiable Procrustes-aligned spline fit with Adam; produces tight circle overlay.
- `demo_autograd_pipeline.py` – new end-to-end differentiable bridge (mask→polygon→autograd spline).

## Quick Quality Checks
- `poetry run python demo_autograd_spline.py --plot` → loss ~1e-3, overlay visually perfect.
- `poetry run python demo_autograd_pipeline.py --plot` → converges (final loss ~2e-1 on synthetic mask; mainly because it fits only the outer boundary; tune weights/steps for tighter fit).
- `poetry run python demo_custom_to_polyslab.py --spline-output /tmp/demo_spline.png` → rightmost panel nearly matches original boundary (Hausdorff ~0.02 for the synthetic mask).

---
If you need me to wire this directly into `td.PolySlab` with a working grad test, or to add differentiable fabrication penalties, I can extend the pipeline accordingly.
