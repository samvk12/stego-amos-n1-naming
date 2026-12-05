"""Figure for the final pipeline: raw CT | ground truth | prediction (and the cluster map).

Final pipeline = RP-MSE head + body-coordinate clustering (K=128) + per-organ
text-prompt naming + 56x56 fine grid + guided rendering + 3D cleanup.
Each case is regenerated from the saved heads/centres/N1 z-scores and must
reproduce its saved per-case IoU (stage3_per_case.json) before it is plotted.

  python -m amos_stego.visualize_final --work work25 --case amos_0038:78 --case amos_0051:78
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import data, features, n1, refine, train_rp
from .visualize import LIVER_RGB, SPLEEN_RGB, iou, overlay

VARIANT = "R3 56x56 + guided + 3D cleanup"


def predict_case(work, fold, case, k=128, lam=1.0, base="rp-mse"):
    out = work / f"n1_{base}+cpos{lam}_K{k}_cal"
    po = json.loads((out / "summary_per_organ.json").read_text())
    head = train_rp.load(work / f"heads_{base}" / f"fold{fold}/final.pt")
    centres, z = np.load(out / f"fold{fold}_centres.npy"), np.load(out / f"fold{fold}_N1_z.npy")
    lset, sset = n1.organ_sets_split(z, po["chosen_tau_liver"], po["chosen_tau_spleen"])
    meta, _, _, win = features.load(work / "features", case)
    ft = np.load(work / "fine" / f"{case}_fine.npy", mmap_mode="r"); fb = np.load(work / "fine" / f"{case}_fine_body.npy")
    zs = meta["sampled"]
    ids = [(n1.normalize(refine.fine_codes(head, lam, ft, fb, j)) @ centres.T).argmax(1) for j in range(len(zs))]
    pred = {"liver": [], "spleen": []}
    for j, zz in enumerate(zs):
        l, s = refine.render(ids[j], fb[j], lset, sset, meta["boxes"][zz], meta["shape"],
                             np.asarray(win[zz], np.float32) / 65535., 56, True)
        pred["liver"].append(l); pred["spleen"].append(s)
    pred = {o: refine.cleanup(np.stack(v)) for o, v in pred.items()}
    lab = data.load_label(work / "amos", case, meta["rule"])
    truth = {"liver": np.stack([lab[zz] == data.LIVER for zz in zs]), "spleen": np.stack([lab[zz] == data.SPLEEN for zz in zs])}
    saved = next(r for r in json.loads((out / "stage3_per_case.json").read_text()) if r["case"] == case and r["variant"] == VARIANT)
    got = refine.scores(pred, truth)
    for o in ("liver", "spleen"):
        assert abs(got[f"{o}_iou"] - saved[f"{o}_iou"]) < 1e-9, (case, o, got[f"{o}_iou"], saved[f"{o}_iou"])
    return meta, win, lab, pred, ids, fb, lset, sset, saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work25")
    ap.add_argument("--case", action="append", required=True, help="CASE:SLICE (slice must be a multiple of 3)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)   # numerics of the stage-3 run
    work = Path(a.work)
    folds = data.subset_folds(5)
    picks = [(c.split(":")[0], int(c.split(":")[1])) for c in a.case]
    fig, axes = plt.subplots(len(picks), 4, figsize=(14, 3.6 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, (case, zsl) in enumerate(picks):
        fold = next(f for f, v in folds.items() if case in v)
        meta, win, lab, pred, ids, fb, lset, sset, saved = predict_case(work, fold, case)
        j = meta["sampled"].index(zsl)
        ct = np.asarray(win[zsl], np.float32) / 65535.
        gl, gs = lab[zsl] == data.LIVER, lab[zsl] == data.SPLEEN
        pl, ps = pred["liver"][j], pred["spleen"][j]
        overlay(axes[r, 0], ct, np.zeros_like(gl), np.zeros_like(gs), f"{case}, slice {zsl} (fold {fold}): raw CT")
        overlay(axes[r, 1], ct, gl, gs, "Ground truth")
        overlay(axes[r, 2], ct, pl, ps,
                f"Prediction (slice IoU liver {100*iou(pl, gl):.1f}, spleen {100*iou(ps, gs):.1f})\n"
                f"case IoU liver {100*saved['liver_iou']:.1f}, spleen {100*saved['spleen_iou']:.1f}")
        # cluster map on the 56x56 grid, organ clusters highlighted
        cmap = data.inverse_grid(np.where(fb[j], ids[j], -1).reshape(56, 56), {"box": meta["boxes"][zsl], "shape": meta["shape"]}, mode="nearest", outside=-1)
        axes[r, 3].imshow(ct, cmap="gray", vmin=0, vmax=1)
        shown = np.ma.masked_where(cmap < 0, cmap % 20)
        axes[r, 3].imshow(shown, cmap="tab20", alpha=0.45, interpolation="nearest")
        for cs, rgb in ((lset, LIVER_RGB), (sset, SPLEEN_RGB)):
            axes[r, 3].contour(np.isin(cmap, list(cs)), levels=[0.5], colors=[rgb], linewidths=1.0)
        axes[r, 3].set_title(f"K=128 clusters (56x56 grid); text-named\nliver {len(lset)} clusters, spleen {len(sset)}", fontsize=10)
        axes[r, 3].axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=LIVER_RGB, label="liver"), Patch(color=SPLEEN_RGB, label="spleen")], loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Final N1 pipeline: BiomedCLIP + RP-MSE head + position-aware K-means (K=128) + per-organ text naming\n"
                 "+ 56x56 grid + guided rendering + 3D cleanup  |  held-out folds, no labels used for the masks", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = Path(a.out or work / "figures" / "final_pipeline_examples.png"); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200); plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
