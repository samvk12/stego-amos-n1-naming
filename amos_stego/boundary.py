"""Label-free evidence of an anatomical boundary between neighbouring patches.

For every sampled slice and every pair of 8-connected neighbouring patches (i, j)
on the 28x28 grid, both inside the body:
  edge_ij = max smoothed gradient magnitude along the segment joining the two patch
            centres, on the windowed 448x448 crop, divided by the slice's 95th
            percentile of gradient magnitude inside the body (clipped to 1)
  diff_ij = |mean intensity of patch i - mean intensity of patch j| / 0.1 (clipped
            to 1); 0.1 windowed units = 40 HU
  b_ij    = edge_ij * diff_ij  in [0, 1]
The product requires both a visible edge and a change of tissue on either side, so a
vessel crossing the segment inside one organ (edge, but similar tissue on both
sides) gives little evidence. No labels, no organ-specific rule.
"""
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from . import data, features

NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
SIGMA = 1.5        # gradient smoothing, pixels of the 448 crop
DIFF_SCALE = 0.1   # windowed units (40 HU) for full intensity-difference evidence
_T = np.linspace(0, 1, 11)


def slice_evidence(window_u16, box, body_grid):
    """-> (784, 8) boundary evidence and (784, 8) validity for one slice."""
    crop = data.crop_image(np.asarray(window_u16, np.float32) / 65535., box)
    img = TF.resize(torch.from_numpy(crop)[None], [448, 448], interpolation=InterpolationMode.BILINEAR, antialias=True)[0].numpy()
    grad = ndi.gaussian_gradient_magnitude(img, SIGMA)
    body = np.asarray(body_grid, bool).reshape(28, 28)
    body_px = np.kron(body, np.ones((16, 16), bool))
    ref = np.percentile(grad[body_px], 95) if body_px.any() else grad.max()
    ref = max(float(ref), 1e-6)
    means = img.reshape(28, 16, 28, 16).mean(axis=(1, 3))
    rr, cc = np.mgrid[:28, :28]
    ev = np.zeros((28, 28, 8), np.float32); ok = np.zeros((28, 28, 8), bool)
    for k, (dr, dc) in enumerate(NEIGHBOURS):
        r2, c2 = rr + dr, cc + dc
        inside = (r2 >= 0) & (r2 < 28) & (c2 >= 0) & (c2 < 28)
        r2c, c2c = np.clip(r2, 0, 27), np.clip(c2, 0, 27)
        valid = inside & body & body[r2c, c2c]
        y1, x1 = 8 + 16 * rr, 8 + 16 * cc
        y2, x2 = 8 + 16 * r2c, 8 + 16 * c2c
        ys = y1[..., None] + (y2 - y1)[..., None] * _T
        xs = x1[..., None] + (x2 - x1)[..., None] * _T
        edge = ndi.map_coordinates(grad, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(28, 28, -1).max(-1)
        diff = np.abs(means - means[r2c, c2c])
        ev[..., k] = np.where(valid, np.clip(edge / ref, 0, 1) * np.clip(diff / DIFF_SCALE, 0, 1), 0)
        ok[..., k] = valid
    return ev.reshape(784, 8), ok.reshape(784, 8)


def precompute(cases, cache, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        dest = out / f"{case}.npz"
        if dest.exists():
            continue
        meta, _, body, win = features.load(cache, case)
        zs = meta["sampled"]
        ev, ok = zip(*(slice_evidence(win[z], meta["boxes"][z], body[z]) for z in zs))
        np.savez_compressed(dest, evidence=np.stack(ev).astype(np.float16), valid=np.stack(ok), z=np.asarray(zs))
        print("boundary evidence", case, len(zs), flush=True)


def load(out, case):
    with np.load(Path(out) / f"{case}.npz") as f:
        return f["evidence"].astype(np.float32), f["valid"], f["z"]
