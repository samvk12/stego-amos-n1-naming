"""Run the N1 naming pipeline end to end on a subset of the original AMOS DEV folds.

  python -m amos_stego.run --cases-per-fold 2

Steps: fetch the subset from amos22.zip (HTTP range requests, no full download)
-> frozen BiomedCLIP features -> one fresh STEGO P1 head per fold -> spherical
K-means -> N1 text-prompt cluster naming -> scoring. Every step is resumable;
outputs go to --work.
"""
import argparse
import json
import time
from pathlib import Path

from . import data, features, n1, train_p1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-per-fold", type=int, default=2, help="first N DEV cases of each of the 5 original folds")
    ap.add_argument("--work", default="work", help="output folder (data, caches, heads, results)")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--updates", type=int, default=None, help="override the 500 P1 updates (smoke tests only)")
    a = ap.parse_args()
    work = Path(a.work)
    folds = data.subset_folds(a.cases_per_fold)
    cases = [c for f in sorted(folds) for c in folds[f]]
    t0 = time.time()
    data.fetch_cases(cases, work / "amos")
    features.extract(cases, work / "amos", work / "features")
    for f in sorted(folds):
        train_p1.train_fold(f, [c for c in cases if c not in folds[f]], work / "features", work / "heads", a.updates)
    summary = n1.run(folds, work / "amos", work / "features", work / "heads", work / "n1", a.k)
    print("N1:", json.dumps(summary), flush=True)
    (work / "results.json").write_text(json.dumps(dict(folds=folds, k=a.k, n1=summary,
                                                       minutes=(time.time() - t0) / 60), indent=2))


if __name__ == "__main__":
    main()
