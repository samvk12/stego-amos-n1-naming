"""Run the N1 naming pipeline end to end on a subset of the original AMOS DEV folds.

  python -m amos_stego.run --cases-per-fold 2 --head stego
  python -m amos_stego.run --cases-per-fold 2 --head frozen rp-kl rp-mse

Steps: fetch the subset from amos22.zip (HTTP range requests, no full download)
-> frozen BiomedCLIP features -> one head per fold (unless --head frozen)
-> spherical K-means -> N1 text-prompt cluster naming -> scoring.
Heads: stego (STEGO P1 correspondence loss), rp-kl / rp-mse (relation-preserving
losses, see train_rp.py), frozen (no head). Every step is resumable; outputs go
to --work (heads/ and n1/ for stego, heads_<head>/ and n1_<head>/ otherwise).
"""
import argparse
import json
import time
from pathlib import Path

from . import data, features, n1, train_p1, train_rp


def dirs(work, head):
    """Heads are trained per base head; '+cpos' only changes clustering, not training."""
    base = head.split("+cpos")[0]
    suffix = "" if base == "stego" else f"_{base}"
    return work / f"heads{suffix}", work / f"n1_{head}".replace("n1_stego", "n1") if head != "stego" else work / "n1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-per-fold", type=int, default=2, help="first N DEV cases of each of the 5 original folds")
    ap.add_argument("--work", default="work", help="output folder (data, caches, heads, results)")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--head", nargs="+", default=["stego"],
                    help="stego, frozen, rp-kl, rp-mse, rp-pos-<alpha>, optionally + '+cpos<lambda>'")
    ap.add_argument("--n-eval", type=int, default=None,
                    help="calibrated mode: per fold, the first N cases are scored and the rest choose the naming threshold")
    ap.add_argument("--updates", type=int, default=None, help="override the 500 head updates (smoke tests only)")
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(a.cases_per_fold)
    cases = [c for f in sorted(folds) for c in folds[f]]
    t0 = time.time()
    data.fetch_cases(cases, work / "amos")
    features.extract(cases, work / "amos", work / "features")
    results = {}
    for head in a.head:   # train every requested head first, then run N1 for each
        heads, _ = dirs(work, head)
        base = head.split("+cpos")[0]
        for f in sorted(folds):
            train = [c for c in cases if c not in folds[f]]
            if base == "stego":
                train_p1.train_fold(f, train, work / "features", heads, a.updates)
            elif base.startswith("rp-"):
                train_rp.train_fold(f, train, work / "features", heads, base, a.updates)
    # Same CPU numerics for every arm's N1 step (head training sets 2 deterministic threads;
    # the saved STEGO N1 results ran with 4 threads in non-deterministic mode).
    import torch
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    for head in a.head:
        heads, out = dirs(work, head)
        if a.n_eval is not None:
            out = out.parent / f"{out.name}_K{a.k}_cal"
            results[head] = n1.run_calibrated(folds, a.n_eval, work / "amos", work / "features", heads, out, a.k, head)
        else:
            results[head] = n1.run(folds, work / "amos", work / "features", heads, out, a.k, head)
        print(f"N1[{head}]:", json.dumps(results[head]), flush=True)
    (work / "results.json").write_text(json.dumps(dict(folds=folds, k=a.k, n1=results,
                                                       minutes=(time.time() - t0) / 60), indent=2))


if __name__ == "__main__":
    main()
