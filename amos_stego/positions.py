"""Generic, label-free patch coordinates relative to the body.

For each slice, the body bounding box is taken from the per-patch body
eligibility grid (raw-HU body mask, computed in features.py without labels).
Every patch of the 28x28 grid gets (x, y) in body-normalized units: 0..1 across
the body's extent (patches outside the body fall slightly outside 0..1).
Canonical orientation makes x = patient right -> left and y = anterior -> posterior
in every case. No organ-specific rule is involved.
"""
import numpy as np
import torch

N_FREQ = 4  # Fourier frequencies for the head's positional input


def grid_positions(body_grid):
    """body_grid: (784,) bool -> (784, 2) float32 body-normalized (x, y)."""
    b = np.asarray(body_grid, bool).reshape(28, 28)
    gy, gx = np.mgrid[:28, :28].astype(np.float32)
    if not b.any():
        return np.stack([gx.ravel() / 27, gy.ravel() / 27], 1)
    ys, xs = np.nonzero(b)
    x = (gx - xs.min()) / max(1, xs.max() - xs.min())
    y = (gy - ys.min()) / max(1, ys.max() - ys.min())
    return np.stack([x.ravel(), y.ravel()], 1).astype(np.float32)


def encoding(pos):
    """(N, 2) -> (N, 2 + 4*N_FREQ) Fourier features [p, sin(2^k pi p), cos(2^k pi p)]."""
    pos = torch.as_tensor(pos, dtype=torch.float32)
    parts = [pos]
    for k in range(N_FREQ):
        parts += [torch.sin((2 ** k) * np.pi * pos), torch.cos((2 ** k) * np.pi * pos)]
    return torch.cat(parts, dim=1)


ENC_DIM = 2 + 4 * N_FREQ


def maps(body, ix):
    """Body grids of slices `ix` -> (B, ENC_DIM, 28, 28) positional encoding maps, and raw (B, 784, 2)."""
    raw = np.stack([grid_positions(body[i]) for i in ix])
    enc = encoding(raw.reshape(-1, 2)).reshape(len(ix), 28, 28, ENC_DIM).permute(0, 3, 1, 2).contiguous()
    return enc, raw
