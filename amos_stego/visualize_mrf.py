"""Figure: raw CT | ground truth | K-means assignment | 3D MRF assignment | MRF cluster map.

Both predictions are regenerated from the saved heads, centres and N1 names and must
reproduce their saved per-case IoU (neighbourhood_evaluation.json for K-means,
neighbourhood_mrf_extended.json for the MRF) before they are plotted. The slice shown is
the scored slice with the most of both organs in view (chosen with the label, for display only).

  python -m amos_stego.visualize_mrf --work work25 --case amos_0040 --case amos_0051
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from . import data, n1, neighbourhood as nb, refine, train_rp
from .visualize import LIVER_RGB, SPLEEN_RGB, iou, overlay

MRF = dict(name="mrf gamma=0.8 w3d=4.0", kind="mrf", params=dict(gamma=0.8, w3d=4.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work25")
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    work = Path(a.work)
    folds = data.subset_folds(5)
    nout = work / "n1_rp-mse+cpos1.0_K128_cal"
    po = json.loads((nout / "summary_per_organ.json").read_text())
    saved_k = {r["case"]: r for r in json.loads((work / "neighbourhood_evaluation.json").read_text())["rows"] if r["variant"] == "kmeans"}
    saved_m = {r["case"]: r for r in json.loads((work / "neighbourhood_mrf_extended.json").read_text())["rows"]}
    fig, axes = plt.subplots(len(a.case), 5, figsize=(17.5, 3.7 * len(a.case)))
    axes = np.atleast_2d(axes)
    for r, case in enumerate(a.case):
        f = next(f for f, v in folds.items() if case in v)
        head = train_rp.load(work / "heads_rp-mse" / f"fold{f}/final.pt")
        centres, z = np.load(nout / f"fold{f}_centres.npy"), np.load(nout / f"fold{f}_N1_z.npy")
        lset, sset = n1.organ_sets_split(z, po["chosen_tau_liver"], po["chosen_tau_spleen"])
        ci = nb.case_inputs(work, head, 1.0, centres, case)
        meta, win, zs = ci["meta"], ci["win"], ci["zs"]
        lab = data.load_label(work / "amos", case, meta["rule"])
        truth = {"liver": np.stack([lab[q] == data.LIVER for q in zs]), "spleen": np.stack([lab[q] == data.SPLEEN for q in zs])}
        pk = nb.predict(ci, dict(name="kmeans", kind="kmeans", centres=centres), lset, sset)
        pm = nb.predict(ci, dict(MRF, centres=centres), lset, sset)
        sk, sm = refine.scores(pk, truth), refine.scores(pm, truth)
        for o in ("liver", "spleen"):
            assert abs(sk[f"{o}_iou"] - saved_k[case][f"{o}_iou"]) < 1e-9, (case, "kmeans", o)
            assert abs(sm[f"{o}_iou"] - saved_m[case][f"{o}_iou"]) < 1e-9, (case, "mrf", o)
        j = int(np.argmax(np.minimum(truth["liver"].sum((1, 2)), truth["spleen"].sum((1, 2)))))
        q = zs[j]
        ct = np.asarray(win[q], np.float32) / 65535.
        gl, gs = truth["liver"][j], truth["spleen"][j]
        overlay(axes[r, 0], ct, np.zeros_like(gl), np.zeros_like(gs), f"{case}, slice {q} (fold {f})\nraw CT")
        overlay(axes[r, 1], ct, gl, gs, "Ground truth")
        for col, p, s, name in ((2, pk, sk, "K-means assignment (main)"), (3, pm, sm, "3D MRF assignment")):
            overlay(axes[r, col], ct, p["liver"][j], p["spleen"][j],
                    f"{name}\nslice IoU L {100*iou(p['liver'][j], gl):.1f} / S {100*iou(p['spleen'][j], gs):.1f}  |  "
                    f"case L {100*s['liver_iou']:.1f} / S {100*s['spleen_iou']:.1f}")
        ids = nb.mrf_stack(ci["scores"], ci["intens"], ci["bodies"], **MRF["params"])[j]
        cmap = data.inverse_grid(np.where(ci["bodies"][j], ids, -1).reshape(56, 56), {"box": meta["boxes"][q], "shape": meta["shape"]}, mode="nearest", outside=-1)
        axes[r, 4].imshow(ct, cmap="gray", vmin=0, vmax=1)
        axes[r, 4].imshow(np.ma.masked_where(cmap < 0, cmap % 20), cmap="tab20", alpha=0.45, interpolation="nearest")
        for cs, rgb in ((lset, LIVER_RGB), (sset, SPLEEN_RGB)):
            axes[r, 4].contour(np.isin(cmap, list(cs)), levels=[0.5], colors=[rgb], linewidths=1.0)
        axes[r, 4].set_title("MRF cluster map (56x56 grid)\noutlined: text-named liver / spleen clusters", fontsize=10)
        axes[r, 4].axis("off")
        print(case, "reproduced; slice", q, flush=True)
    fig.legend(handles=[Patch(color=LIVER_RGB, label="liver"), Patch(color=SPLEEN_RGB, label="spleen")], loc="lower center", ncol=2, frameon=False)
    fig.suptitle("BiomedCLIP + RP-MSE head + K=128 clusters + text naming: K-means vs 3D contrast-sensitive MRF assignment\n"
                 "held-out evaluation cases; no labels used to produce the masks", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = Path(a.out or work / "figures" / "mrf_pipeline_examples.png"); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
