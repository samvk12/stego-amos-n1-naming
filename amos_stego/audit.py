"""Does the head erase distinctions that BiomedCLIP makes between neighbouring patches?

On the CALIBRATION cases (case 5 of each fold; each scored with its own fold's
head and K=128 centres), for every 8-connected pair of body patches:
  s_T = cosine of the frozen BiomedCLIP tokens, s_Z = cosine of the head's codes.
Reported per arm (frozen = no head, so s_Z = s_T):
- r_local / r_global: Pearson r(s_T, s_Z) over neighbour pairs / random within-case pairs
- lost_distinctions: of the pairs BiomedCLIP separates most (s_T in its lowest decile),
  the fraction the head ranks as similar (s_Z above its median) - label-free
- created_similarity: the same, other direction is not reported; see lost_distinctions
Label-based diagnostics (calibration labels only):
- auc_edge_*: how well 1 - similarity separates liver-edge pairs (one patch liver, one
  not) from liver-internal pairs, for BiomedCLIP, the head, and CT intensity evidence
- edge_split / internal_kept: fraction of liver-edge pairs whose two patches land in
  different clusters / of liver-internal pairs in the same cluster (K=128 + position)
Same for the spleen.

  python -m amos_stego.audit --work work25 --arms frozen rp-mse rp-bd-0.25
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import boundary, data, features, n1
from .diagnose import patch_labels


def pairs_for_case(work, case, encode, enc_pos, centres):
    meta, tok, body, _ = features.load(work / "features", case)
    lab = data.load_label(work / "amos", case, meta["rule"])
    ev, ok, zs = boundary.load(work / "boundary", case)
    out = {k: [] for k in ("sT", "sZ", "ev", "la", "lb", "same")}
    rnd = {"sT": [], "sZ": []}
    rng = np.random.default_rng(0)
    for j, z in enumerate(zs):
        z = int(z)
        t = n1.normalize(np.asarray(tok[z], np.float32))
        c = n1.normalize(encode(tok, body, [z]))
        ids = (n1.normalize(enc_pos(tok, body, [z])) @ centres.T).argmax(1)
        pl, _ = patch_labels(meta, lab, z)
        for k, (dr, dc) in enumerate(boundary.NEIGHBOURS):
            a = np.flatnonzero(ok[j][:, k])
            r, col = np.divmod(a, 28)
            b = (r + dr) * 28 + (col + dc)
            out["sT"].append((t[a] * t[b]).sum(1)); out["sZ"].append((c[a] * c[b]).sum(1))
            out["ev"].append(ev[j][a, k]); out["la"].append(pl[a]); out["lb"].append(pl[b])
            out["same"].append(ids[a] == ids[b])
        bodyp = np.flatnonzero(body[z])
        if len(bodyp) > 2:
            a, b = rng.choice(bodyp, 200), rng.choice(bodyp, 200)
            rnd["sT"].append((t[a] * t[b]).sum(1)); rnd["sZ"].append((c[a] * c[b]).sum(1))
    return {k: np.concatenate(v) for k, v in out.items()}, {k: np.concatenate(v) for k, v in rnd.items()}


def summarize(P, R):
    sT, sZ = P["sT"], P["sZ"]
    lowT = sT <= np.quantile(sT, 0.10)
    res = dict(pairs=int(len(sT)), r_local=float(np.corrcoef(sT, sZ)[0, 1]), r_global=float(np.corrcoef(R["sT"], R["sZ"])[0, 1]),
               lost_distinctions=float((sZ[lowT] > np.median(sZ)).mean()))
    for organ, j in (("liver", data.LIVER), ("spleen", data.SPLEEN)):
        ia, ib = P["la"] == j, P["lb"] == j
        edge, internal = ia ^ ib, ia & ib
        y = np.r_[np.zeros(internal.sum()), np.ones(edge.sum())]
        for name, score in (("biomedclip", 1 - sT), ("head", 1 - sZ), ("intensity", P["ev"])):
            res[f"auc_edge_{organ}_{name}"] = float(roc_auc_score(y, np.r_[score[internal], score[edge]]))
        res[f"{organ}_edge_split"] = float((~P["same"][edge]).mean())
        res[f"{organ}_internal_kept"] = float(P["same"][internal].mean())
        res[f"{organ}_edge_pairs"] = int(edge.sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work25")
    ap.add_argument("--arms", nargs="+", default=["frozen", "rp-mse", "rp-bd-0.25"])
    ap.add_argument("--k", type=int, default=128)
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(5)
    report = {}
    for arm in a.arms:
        P, R = None, None
        for f in sorted(folds):
            heads = work / f"heads_{arm}"
            encode = n1.make_encoder(arm, heads, f)
            enc_pos = n1.make_encoder(f"{arm}+cpos1.0", heads, f)
            centres = np.load(work / f"n1_{arm}+cpos1.0_K{a.k}_cal" / f"fold{f}_centres.npy")
            p, r = pairs_for_case(work, folds[f][4], encode, enc_pos, centres)   # calibration case of fold f
            P = p if P is None else {k: np.concatenate([P[k], p[k]]) for k in P}
            R = r if R is None else {k: np.concatenate([R[k], r[k]]) for k in R}
        report[arm] = summarize(P, R)
        print(arm, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in report[arm].items()}), flush=True)
    (work / "audit_feature_preservation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
