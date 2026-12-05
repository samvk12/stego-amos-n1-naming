"""Per-arm diagnostics for the N1 head comparison (out-of-fold, every third slice).

For each arm (stego, frozen, rp-kl, rp-mse) and fold, on the fold's held-out cases:
- relation_r: Pearson r between frozen-feature and code cosine similarities over
  sampled body patches (within + across held-out images): how well relations survive.
- probe_*: supervised linear probe (liver / spleen / other) trained on the fold's
  training patches, patch-level IoU on held-out patches. DIAGNOSTIC ONLY (uses labels):
  how much liver/spleen information the codes still carry.
- oracle_single_* / oracle_subset_*: best one cluster / best greedy set of the arm's
  N1 clusters, chosen with held-out labels. DIAGNOSTIC ceiling for any naming rule.
- spleen_clusters_over_5pct: how many clusters each carry >5% of the spleen's patches.
Patch label = majority native label of the patch footprint; IoU pooled per case.

  python -m amos_stego.diagnose --work work
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import data, features, n1
from .run import dirs

G = np.arange(784, dtype=np.float32).reshape(28, 28)


def patch_labels(meta, lab, z):
    h, w = meta["shape"]
    foot = data.inverse_grid(G, {"box": meta["boxes"][z], "shape": [h, w]}, mode="nearest", outside=784).astype(np.int64)
    hist = np.bincount((foot * 16 + lab[z]).ravel(), minlength=785 * 16).reshape(785, 16)[:784]
    return hist.argmax(1), hist.sum(1) > 0


def iou(pred, true):
    u = (pred | true).sum()
    return float((pred & true).sum() / u) if u else float("nan")


def greedy_subset(ids, truth, k):
    chosen, best = set(), 0.0
    while True:
        cand = None
        for j in range(k):
            if j in chosen: continue
            v = iou(np.isin(ids, list(chosen | {j})), truth)
            if v > best: best, cand = v, j
        if cand is None: return best
        chosen.add(cand)


def case_data(work, case, encode, labels=True):
    meta, tok, body, _ = features.load(work / "features", case)
    zs = meta["sampled"]
    codes = np.concatenate([encode(features.tensor(tok, zs[i:i + 16])) for i in range(0, len(zs), 16)])
    frozen = np.asarray(tok[zs], np.float32).reshape(-1, 768)
    out = dict(codes=codes, frozen=frozen, body=body[zs].reshape(-1))
    if labels:
        lab = data.load_label(work / "amos", case, meta["rule"])
        pl, vis = zip(*(patch_labels(meta, lab, z) for z in zs))
        out["plab"], out["visible"] = np.concatenate(pl), np.concatenate(vis)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--arms", nargs="+", default=list(n1.HEADS))
    ap.add_argument("--cases-per-fold", type=int, default=2)
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(a.cases_per_fold)
    cases = [c for f in sorted(folds) for c in folds[f]]
    torch.set_grad_enabled(False)
    report = {}
    for arm in a.arms:
        heads, out = dirs(work, arm)
        rows = []
        for f in sorted(folds):
            encode = n1.make_encoder(arm, heads, f)
            centres = np.load(out / f"fold{f}_centres.npy")
            train = [c for c in cases if c not in folds[f]]
            cd = {c: case_data(work, c, encode) for c in cases}
            X = np.concatenate([cd[c]["codes"][cd[c]["visible"]] for c in train])
            y = np.concatenate([cd[c]["plab"][cd[c]["visible"]] for c in train])
            y3 = np.where(y == data.LIVER, 1, np.where(y == data.SPLEEN, 2, 0))
            rng = np.random.default_rng(0)
            keep = np.concatenate([np.flatnonzero(y3 > 0), rng.choice(np.flatnonzero(y3 == 0), min(20000, int((y3 == 0).sum())), replace=False)])
            sc = StandardScaler().fit(X[keep])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[keep]), y3[keep])
            # relation fidelity over held-out body patches (within + across the fold's held-out images)
            pool = [(cd[c]["frozen"][cd[c]["body"]], cd[c]["codes"][cd[c]["body"]]) for c in folds[f]]
            fz = np.concatenate([p[0] for p in pool]); cz = np.concatenate([p[1] for p in pool])
            pick = rng.choice(len(fz), min(3000, len(fz)), replace=False)
            fz, cz = n1.normalize(fz[pick]), n1.normalize(cz[pick])
            off = ~np.eye(len(pick), dtype=bool)
            r = float(np.corrcoef((fz @ fz.T)[off], (cz @ cz.T)[off])[0, 1])
            for c in folds[f]:
                d = cd[c]; v = d["visible"]; plab = d["plab"][v]
                ids = (n1.normalize(d["codes"][v]) @ centres.T).argmax(1)
                pred = clf.predict(sc.transform(d["codes"][v]))
                row = dict(case=c, fold=f, relation_r=r)
                for organ, j, cls in (("liver", data.LIVER, 1), ("spleen", data.SPLEEN, 2)):
                    t = plab == j
                    share = np.bincount(ids[t], minlength=len(centres)) / max(1, t.sum())
                    row[f"probe_{organ}"] = iou(pred == cls, t)
                    row[f"oracle_single_{organ}"] = max(iou(ids == q, t) for q in range(len(centres)))
                    row[f"oracle_subset_{organ}"] = greedy_subset(ids, t, len(centres))
                    row[f"{organ}_clusters_over_5pct"] = int((share > .05).sum())
                rows.append(row)
        mean = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k not in ("case", "fold")}
        report[arm] = dict(mean=mean, per_case=rows)
        print(arm, json.dumps({k: round(v, 3) for k, v in mean.items()}), flush=True)
    (work / "diagnostics_arms.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
