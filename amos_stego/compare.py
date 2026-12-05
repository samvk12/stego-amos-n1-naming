"""Side-by-side comparison of the N1 head arms (writes work/comparison.md).

  python -m amos_stego.compare --work work
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import n1
from .run import dirs

NAMES = {"frozen": "Frozen BiomedCLIP (no head)", "stego": "STEGO P1 head (correspondence loss)",
         "rp-kl": "Relation-preserving head, KL (new)", "rp-mse": "Relation-preserving head, MSE (new)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    a = ap.parse_args()
    work = Path(a.work)
    arms = [h for h in ("frozen", "stego", "rp-kl", "rp-mse") if (dirs(work, h)[1] / "summary.json").exists()]
    summ = {h: json.loads((dirs(work, h)[1] / "summary.json").read_text()) for h in arms}
    per = {h: {r["case"]: r for r in json.loads((dirs(work, h)[1] / "per_case.json").read_text())} for h in arms}
    fits = {h: json.loads((dirs(work, h)[1] / "fits.json").read_text()) for h in arms}
    diag_path = work / "diagnostics_arms.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    L = ["## N1 results by head (10 AMOS cases, 5-fold out-of-fold, every third slice)", "",
         "| Arm | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | mIoU | mean Dice | folds with liver = spleen cluster |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for h in arms:
        s = summ[h]; same = sum(v["liver_cluster"] == v["spleen_cluster"] for v in fits[h].values())
        L.append(f"| {NAMES[h]} | {s['liver_iou']:.2f} | {s['liver_dice']:.2f} | {s['spleen_iou']:.2f} | {s['spleen_dice']:.2f} | "
                 f"**{s['miou_liver_spleen']:.2f}** | {s['mean_dice_liver_spleen']:.2f} | {same}/5 |")
    L += ["", "### Same clusters, patches outside the body set to background", "",
          "| Arm | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | mIoU | mean Dice |", "|---|---:|---:|---:|---:|---:|---:|"]
    for h in arms:
        b = summ[h].get("with_body_mask")
        if b:
            L.append(f"| {NAMES[h]} | {b['liver_iou']:.2f} | {b['liver_dice']:.2f} | {b['spleen_iou']:.2f} | {b['spleen_dice']:.2f} | "
                     f"**{b['miou_liver_spleen']:.2f}** | {b['mean_dice_liver_spleen']:.2f} |")
    L += ["", "### Paired per-case change in mIoU (liver+spleen)/2 versus the STEGO head", "",
          "| Arm | mean change (points) | cases improved / 10 |", "|---|---:|---:|"]
    for h in arms:
        if h == "stego": continue
        d = [100 * ((per[h][c]["liver_iou"] + per[h][c]["spleen_iou"]) - (per["stego"][c]["liver_iou"] + per["stego"][c]["spleen_iou"])) / 2 for c in per["stego"]]
        L.append(f"| {NAMES[h]} | {np.mean(d):+.2f} | {sum(x > 0 for x in d)} |")
    if diag:
        L += ["", "### Diagnostics (patch level, held-out cases; probes and oracles use labels and are diagnostic only)", "",
              "| Arm | relation r | probe liver | probe spleen | best single cluster liver / spleen | best cluster set liver / spleen | spleen clusters >5% |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for h in arms:
            if h not in diag: continue
            m = diag[h]["mean"]
            L.append(f"| {NAMES[h]} | {m['relation_r']:.3f} | {100*m['probe_liver']:.1f} | {100*m['probe_spleen']:.1f} | "
                     f"{100*m['oracle_single_liver']:.1f} / {100*m['oracle_single_spleen']:.1f} | "
                     f"{100*m['oracle_subset_liver']:.1f} / {100*m['oracle_subset_spleen']:.1f} | {m['spleen_clusters_over_5pct']:.1f} |")
    text = "\n".join(L) + "\n"
    (work / "comparison.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
