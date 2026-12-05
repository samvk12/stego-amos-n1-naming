"""Fresh STEGO P1 head per outer fold, trained on that fold's training cases only.

Mirrors audit/round27_uss/amendment1/p1_fresh.py: every-third-slice whole-frame
B12 tokens, src2 StegoHead (768->70 linear + 768->768->70 nonlinear,
Dropout2d .1), ColocatedCorrelationLoss with +/-1/+/-2 adjacent sampled-slice
partners, src2/configs/train_config.yaml (seed 0, batch 16, 500 updates,
Adam 5e-4). No labels are opened.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src2 import utils
from src2.collapse_monitor import measure
from src2.loss import ColocatedCorrelationLoss, adjacent_partners
from src2.modules import StegoHead, objective
from src2.state import capture

from . import features

CONFIG = Path(__file__).resolve().parents[1] / "src2/configs/train_config.yaml"


def train_fold(fold, train_cases, cache, out, updates=None):
    dest = Path(out) / f"fold{fold}"
    ck, rec = dest / "final.pt", dest / "receipt.json"
    if rec.exists():
        return ck
    dest.mkdir(parents=True, exist_ok=True)
    cfg = utils.load_config(CONFIG)
    utils.setup(cfg)
    ns = SimpleNamespace(**cfg["training"])
    steps = updates or ns.batches
    rows, geometry, arrays = [], [], {}
    for c in train_cases:
        meta, tok, _, _ = features.load(cache, c)
        arrays[c] = tok
        for z in meta["sampled"]:
            rows.append((c, z))
            geometry.append(dict(patient_id=c, series_uid=c, physical_position=z))

    def batch(ii):
        return torch.cat([features.tensor(arrays[rows[i][0]], [rows[i][1]]) for i in ii])

    # Reapply the original seed/thread settings before model construction (as p1_fresh).
    utils.setup(cfg)
    net = StegoHead(clean_teacher=False)
    optim = torch.optim.Adam(net.parameters(), lr=ns.lr)
    crit = ColocatedCorrelationLoss(ns, torch.ones(ns.batch_size, dtype=torch.bool))
    rng = np.random.default_rng(0)
    mrng = np.random.default_rng(ns.monitor_seed)
    mon = [int(mrng.choice([i for i, (cc, _) in enumerate(rows) if cc == c])) for c in train_cases]
    pos, valid, _ = adjacent_partners(geometry, mon, mrng)
    fixed, val = (batch(mon), batch(pos)), torch.tensor(valid)
    monitors = [dict(step=0, **measure(net, crit, ns, fixed, val))]
    order, cursor, bad, start = rng.permutation(len(rows)), 0, 0, time.monotonic()
    with (dest / "loss.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            if cursor + ns.batch_size > len(order):
                order, cursor = rng.permutation(len(rows)), 0
            ids = order[cursor:cursor + ns.batch_size]; cursor += ns.batch_size
            pos, valid, _ = adjacent_partners(geometry, ids, rng)
            crit.valid = torch.tensor(valid)
            net.train()
            ta, za = net(batch(ids)); tb, zb = net(batch(pos))
            loss, _ = objective(crit, ns, ta, tb, za, zb)
            assert torch.isfinite(loss)
            optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            entry = dict(step=step, loss=float(loss.detach()))
            if step % ns.monitor_every == 0:
                m = measure(net, crit, ns, fixed, val)
                bad = bad + 1 if not m["healthy"] else 0
                entry["monitor"] = m; monitors.append(dict(step=step, **m))
            print(json.dumps(entry), file=log, flush=True)
    torch.save(capture(net, optim, rng, order, cursor, steps, bad), ck)
    rec.write_text(json.dumps(dict(fold=fold, seed=0, updates=steps, train_cases=train_cases,
                                   training_slices=len(rows), labels_opened=0,
                                   seconds=time.monotonic() - start,
                                   final_monitor=monitors[-1]), indent=2))
    print(f"P1 fold {fold}: {steps} updates on {len(rows)} slices, "
          f"code_std={monitors[-1]['code_std']:.4f} healthy={monitors[-1]['healthy']}", flush=True)
    return ck


def load_head(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    head = StegoHead().eval().requires_grad_(False)
    head.load_state_dict(state["state_dict"], strict=True)
    return head


@torch.inference_mode()
def codes(head, x):
    """Optimized-P1 inference embedding (nonlinear branch, unnormalized), (B*784, 70)."""
    return head.embed(x).permute(0, 2, 3, 1).reshape(-1, 70).numpy()
