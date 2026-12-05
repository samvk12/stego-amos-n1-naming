"""Figures: raw CT | ground truth | prediction, for held-out slices of the N1 pipeline.

Predictions are regenerated from the saved per-fold heads and spherical centres. Each regenerated case is re-scored on
its full scoring scope and must reproduce the saved per-case IoU before it is
plotted.

  python -m amos_stego.visualize --work work --case amos_0038:78 --case amos_0009:36
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import data, features, n1
from .train_p1 import codes, load_head

LIVER_RGB, SPLEEN_RGB = (0.95, 0.30, 0.25), (0.20, 0.55, 1.00)


def overlay(ax, ct, liver, spleen, title):
    ax.imshow(ct, cmap="gray", vmin=0, vmax=1)
    for mask, rgb in ((liver, LIVER_RGB), (spleen, SPLEEN_RGB)):
        ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([rgb]), alpha=0.45, vmin=0, vmax=1)
        ax.contour(mask, levels=[0.5], colors=[rgb], linewidths=0.8)
    ax.set_title(title, fontsize=10); ax.axis("off")


def iou(m, y):
    u = (m | y).sum()
    return float((m & y).sum() / u) if u else 1.0


def n1_masks(work, case, z, folds, saved):
    f = next(k for k, v in folds.items() if case in v)
    fit = json.loads((work / "n1/fits.json").read_text())[str(f)]
    head = load_head(work / f"heads/fold{f}/final.pt")
    centres = np.load(work / f"n1/fold{f}_centres.npy")
    row = n1.score_case(lambda tok, body, ix: codes(head, features.tensor(tok, ix)), centres, fit["liver_cluster"], fit["spleen_cluster"], work / "features", work / "amos", case)
    for organ in ("liver", "spleen"):
        assert abs(row[organ + "_iou"] - saved[organ + "_iou"]) < 1e-9, (case, organ, row[organ + "_iou"], saved[organ + "_iou"])
    meta, tok, _, _ = features.load(work / "features", case)
    ids = (n1.normalize(codes(head, features.tensor(tok, [z]))) @ centres.T).argmax(1)
    h, w = meta["shape"]
    native = data.inverse_grid(ids.reshape(28, 28), {"box": meta["boxes"][z], "shape": [h, w]}, mode="nearest", outside=-1)
    return native == fit["liver_cluster"], native == fit["spleen_cluster"], f


def figure(work, pipeline, picks, folds, out):
    saved = {r["case"]: r for r in json.loads((work / pipeline / "per_case.json").read_text())}
    make = n1_masks
    name = "N1 pipeline: BiomedCLIP + STEGO head + spherical K-means (K=32) + N1 text naming"
    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, 3.6 * len(picks)))
    for r, (case, z) in enumerate(picks):
        meta, _, _, win = features.load(work / "features", case)
        ct = np.asarray(win[z], np.float32) / 65535.
        lab = data.load_label(work / "amos", case, meta["rule"])[z]
        gl, gs = lab == data.LIVER, lab == data.SPLEEN
        pl, ps = make(work, case, z, folds, saved[case])[:2]
        overlay(axes[r, 0], ct, np.zeros_like(gl), np.zeros_like(gs), f"{case}, slice {z}: raw CT")
        overlay(axes[r, 1], ct, gl, gs, "Ground truth")
        overlay(axes[r, 2], ct, pl, ps,
                f"Prediction (slice IoU liver {100*iou(pl, gl):.1f}, spleen {100*iou(ps, gs):.1f})\n"
                f"case IoU liver {100*saved[case]['liver_iou']:.1f}, spleen {100*saved[case]['spleen_iou']:.1f}")
    fig.legend(handles=[Patch(color=LIVER_RGB, label="liver"), Patch(color=SPLEEN_RGB, label="spleen")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle(name + "\nAMOS CT, held-out fold; HU window [-150, 250]; image right = patient left", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--case", action="append", required=True, help="CASE:SLICE, e.g. amos_0038:78")
    ap.add_argument("--cases-per-fold", type=int, default=2)
    a = ap.parse_args()
    work = Path(a.work)
    picks = [(c.split(":")[0], int(c.split(":")[1])) for c in a.case]
    folds = data.subset_folds(a.cases_per_fold)
    import torch
    (work / "figures").mkdir(exist_ok=True)
    # The saved N1 results were produced with heads already trained (features.extract left
    # 4 threads, non-deterministic mode); match that so the predictions reproduce exactly.
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    figure(work, "n1", picks, folds, work / "figures" / "n1_examples.png")


if __name__ == "__main__":
    main()
