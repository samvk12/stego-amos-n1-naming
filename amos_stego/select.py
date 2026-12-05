"""Stage-1 selection on CALIBRATION cases only (never the evaluation cases).

For each encoder configuration at fixed K, per fold f: fit spherical K-means on
codes of the fold's training cases (label-free), assign the fold's calibration
case, and measure the patch-level ceiling: best single cluster and best greedy
cluster set for liver and spleen (uses calibration labels; diagnostic ranking).
The configuration with the highest mean set ceiling (liver, spleen) is chosen.

  python -m amos_stego.select --work work25 --configs frozen rp-mse rp-pos-0.5 ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import data, features, n1, train_rp
from .diagnose import greedy_subset, iou, patch_labels
from .run import dirs


def heads_needed(cfg):
    base = cfg.split("+cpos")[0]
    return None if base == "frozen" else base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work25")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--cases-per-fold", type=int, default=5)
    ap.add_argument("--n-eval", type=int, default=4)
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(a.cases_per_fold)
    cases = [c for f in sorted(folds) for c in folds[f]]
    # train every needed head first (label-free), with the training seeds/threads of train_rp
    for cfg in a.configs:
        base = heads_needed(cfg)
        if base and base != "stego":
            for f in sorted(folds):
                train_rp.train_fold(f, [c for c in cases if c not in folds[f]], work / "features", dirs(work, base)[0], base)
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    out = work / "selection"; out.mkdir(exist_ok=True)
    table = {}
    for cfg in a.configs:
        path = out / f"{cfg}_K{a.k}.json"
        if path.exists():
            table[cfg] = json.loads(path.read_text()); continue
        rows = []
        for f in sorted(folds):
            base = heads_needed(cfg) or "frozen"
            encode = n1.make_encoder(cfg, dirs(work, base)[0], f)
            train = [c for c in cases if c not in folds[f]]
            centres = n1.fit_spherical(n1.training_codes(encode, train, work / "features"), a.k)
            for c in folds[f][a.n_eval:]:   # calibration cases of this fold
                meta, body, ids = n1.case_ids(encode, centres, work / "features", c)
                lab = data.load_label(work / "amos", c, meta["rule"])
                g, t = [], []
                for z in meta["sampled"]:
                    pl, vis = patch_labels(meta, lab, z)
                    keep = vis & body[z]
                    g.append(ids[z][keep]); t.append(pl[keep])
                g, t = np.concatenate(g), np.concatenate(t)
                r = dict(case=c, fold=f)
                for organ, j in (("liver", data.LIVER), ("spleen", data.SPLEEN)):
                    r[f"single_{organ}"] = max(iou(g == q, t == j) for q in range(a.k))
                    r[f"set_{organ}"] = greedy_subset(g, t == j, a.k)
                rows.append(r)
        mean = {k: 100 * float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("case", "fold")}
        mean["set_mean"] = (mean["set_liver"] + mean["set_spleen"]) / 2
        table[cfg] = dict(k=a.k, mean=mean, per_case=rows)
        path.write_text(json.dumps(table[cfg], indent=2))
        print(cfg, json.dumps({k: round(v, 1) for k, v in mean.items()}), flush=True)
    best = max(table, key=lambda c: table[c]["mean"]["set_mean"])
    (out / f"choice_K{a.k}.json").write_text(json.dumps(dict(best=best, table={c: v["mean"] for c, v in table.items()}), indent=2))
    print("BEST", best, flush=True)


if __name__ == "__main__":
    main()
