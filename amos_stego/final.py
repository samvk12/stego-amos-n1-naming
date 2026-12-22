"""Reproduce the final pipeline end to end (the README's headline result).

  python -m amos_stego.final --work work25

Steps (no labels in training or inference; labels of calibration cases only
choose settings, labels of evaluation cases only score):
 1. fetch the AMOS subset (first --cases-per-fold DEV cases per original fold)
    and extract frozen BiomedCLIP features (28x28 grid)
 2. train one RP-MSE head per fold (relation-preserving distillation of
    BiomedCLIP's patch relations; same architecture/budget as STEGO P1)
 3. spherical K-means (K=128) on [head code, lam * body-normalized (x, y)] and
    N1 text-prompt naming of several clusters per organ (n1.run_calibrated)
 4. per-organ naming thresholds chosen on calibration cases (n1.rescore_per_organ)
 5. 56x56 fine features, guided rendering and 3D cleanup (refine.evaluate)
 6. neighbourhood-aware cluster assignment (neighbourhood.py): the K-means
    nearest-centre assignment is replaced by a 3D contrast-sensitive Potts MRF;
    its settings (and the choice of MRF over edge-preserving smoothing and CT
    superpixels) are chosen on calibration cases in two grids, then the choice
    is scored once on the evaluation cases
Per fold, the first --n-eval cases are evaluation cases and the rest calibration.
"""
import argparse
import json
from pathlib import Path

import torch

from . import data, features, n1, neighbourhood, refine, train_rp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work25")
    ap.add_argument("--cases-per-fold", type=int, default=5)
    ap.add_argument("--n-eval", type=int, default=4)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the body-coordinate prior at clustering")
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(a.cases_per_fold)
    cases = [c for f in sorted(folds) for c in folds[f]]
    data.fetch_cases(cases, work / "amos")
    features.extract(cases, work / "amos", work / "features")
    for f in sorted(folds):
        train_rp.train_fold(f, [c for c in cases if c not in folds[f]], work / "features", work / "heads_rp-mse", "rp-mse")
    # same CPU numerics as the reported run (head training sets 2 deterministic threads)
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    head = f"rp-mse+cpos{a.lam}"
    out = work / f"n1_{head}_K{a.k}_cal"
    shared = n1.run_calibrated(folds, a.n_eval, work / "amos", work / "features", work / "heads_rp-mse", out, a.k, head)
    per_organ = n1.rescore_per_organ(folds, a.n_eval, work / "amos", work / "features", work / "heads_rp-mse", out, head)
    refine.extract_fine(cases, work / "amos", work / "features", work / "fine")
    stages = refine.evaluate(folds, a.n_eval, work, a.k, a.lam, "rp-mse", work / "fine")
    report = dict(shared_threshold=shared["eval"], per_organ_threshold=per_organ["eval"], refinement=stages)
    (out / "final_report.json").write_text(json.dumps(report, indent=2))
    kmeans = stages["R3 56x56 + guided + 3D cleanup"]
    print(f"K-means assignment (evaluation cases): mIoU {kmeans['miou_liver_spleen']:.2f}  "
          f"mean Dice {kmeans['mean_dice_liver_spleen']:.2f}", flush=True)
    neighbourhood.main(work)        # first grid: smoothing / MRF / superpixels, chosen on calibration
    neighbourhood.extend_mrf(work)  # second, stronger MRF grid, chosen on calibration
    final = json.loads((work / "neighbourhood_mrf_extended.json").read_text())["summary"]
    print(f"FINAL (evaluation cases, 3D MRF assignment): liver {final['liver_iou']:.2f}/{final['liver_dice']:.2f}  "
          f"spleen {final['spleen_iou']:.2f}/{final['spleen_dice']:.2f}  "
          f"mIoU {final['miou_liver_spleen']:.2f}  mean Dice {final['mean_dice_liver_spleen']:.2f}  "
          f"boundary F1 {final['mean_bf1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
