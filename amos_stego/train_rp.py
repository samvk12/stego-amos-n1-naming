"""Relation-preserving (RP) head: the head's codes must keep the pairwise
relationships that pixels (patches) have in the frozen BiomedCLIP feature space.

Same architecture, data, budget and seeds as the STEGO P1 head (train_p1.py):
src2 StegoHead, every-third-slice tokens of the fold's training cases, batch 16,
500 updates, Adam 5e-4, seed 0. Only the objective differs.

Per batch: sample 128 body patches from each of the 16 slices (2,048 patches).
  T = frozen, L2-normalized BiomedCLIP tokens of those patches (clean, no dropout)
  Z = L2-normalized head codes, computed on the inference branch (cluster2 of
      the dropout-perturbed tokens), so training and inference use the same map
  S_T = T T^T and S_Z = Z Z^T: cosine relations among ALL 2,048 patches, within
      and across images (cross-image relations keep clusters consistent between
      cases); the diagonal (self-similarity) is excluded.
  rp-kl  : for every patch, KL( softmax(S_T/tau) || softmax(S_Z/tau) ), tau = 0.1
           -> preserves each patch's neighbourhood ranking (what clustering uses)
  rp-mse : mean (S_Z - S_T)^2 over off-diagonal pairs
           -> preserves the absolute cosine values
No labels are opened.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src2 import utils
from src2.modules import StegoHead

from . import features
from .train_p1 import CONFIG

PATCHES_PER_SLICE = 128
TAU = 0.1


def relation_loss(t, z, kind):
    st, sz = t @ t.T, z @ z.T
    off = ~torch.eye(len(t), dtype=torch.bool)
    if kind == "rp-mse":
        return ((sz - st)[off] ** 2).mean()
    neg = torch.finfo(st.dtype).min
    log_p = F.log_softmax(st.masked_fill(~off, neg) / TAU, dim=1)
    log_q = F.log_softmax(sz.masked_fill(~off, neg) / TAU, dim=1)
    p = log_p.exp()
    return (p * (log_p - log_q)).masked_fill(~off, 0).sum(1).mean()


@torch.no_grad()
def monitor(head, t_fixed):
    """Relation fidelity (Pearson r between S_T and S_Z) and collapse indicators."""
    head.eval()
    z = F.normalize(head.cluster2(t_fixed[..., None, None])[..., 0, 0], dim=1)
    off = ~torch.eye(len(z), dtype=torch.bool)
    a, b = (t_fixed @ t_fixed.T)[off], (z @ z.T)[off]
    r = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    return dict(relation_r=r, code_std=float(z.std(0).mean()), mean_code_cosine=float(b.mean()),
                mean_feature_cosine=float(a.mean()))


def train_fold(fold, train_cases, cache, out, kind, updates=None):
    assert kind in ("rp-kl", "rp-mse")
    dest = Path(out) / f"fold{fold}"
    ck, rec = dest / "final.pt", dest / "receipt.json"
    if rec.exists():
        return ck
    dest.mkdir(parents=True, exist_ok=True)
    cfg = utils.load_config(CONFIG)
    utils.setup(cfg)
    ns = cfg["training"]
    steps = updates or ns["batches"]
    rows, arrays, bodies = [], {}, {}
    for c in train_cases:
        meta, tok, body, _ = features.load(cache, c)
        arrays[c], bodies[c] = tok, body
        rows.extend((c, z) for z in meta["sampled"])

    def sample(ii, rng):
        t = []
        for i in ii:
            c, z = rows[i]
            idx = np.flatnonzero(bodies[c][z])
            idx = rng.choice(idx, PATCHES_PER_SLICE, replace=len(idx) < PATCHES_PER_SLICE)
            t.append(np.asarray(arrays[c][z][idx], np.float32))
        return F.normalize(torch.from_numpy(np.concatenate(t)), dim=1)

    utils.setup(cfg)
    head = StegoHead(clean_teacher=True)
    optim = torch.optim.Adam(head.parameters(), lr=ns["lr"])
    rng = np.random.default_rng(0)
    mrng = np.random.default_rng(ns["monitor_seed"])
    t_fixed = sample([int(mrng.choice([i for i, (cc, _) in enumerate(rows) if cc == c])) for c in train_cases], mrng)
    monitors = [dict(step=0, **monitor(head, t_fixed))]
    order, cursor, start = rng.permutation(len(rows)), 0, time.monotonic()
    with (dest / "loss.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            if cursor + ns["batch_size"] > len(order):
                order, cursor = rng.permutation(len(rows)), 0
            ids = order[cursor:cursor + ns["batch_size"]]; cursor += ns["batch_size"]
            t = sample(ids, rng)
            head.train()
            z = F.normalize(head.cluster2(head.dropout(t[..., None, None]))[..., 0, 0], dim=1)
            loss = relation_loss(t, z, kind)
            assert torch.isfinite(loss)
            optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            entry = dict(step=step, loss=float(loss.detach()))
            if step % ns["monitor_every"] == 0:
                entry["monitor"] = monitor(head, t_fixed); monitors.append(dict(step=step, **entry["monitor"]))
            print(json.dumps(entry), file=log, flush=True)
    torch.save(dict(state_dict=head.state_dict(), kind=kind, step=steps), ck)
    rec.write_text(json.dumps(dict(fold=fold, kind=kind, seed=0, updates=steps, train_cases=train_cases,
                                   training_slices=len(rows), patches_per_slice=PATCHES_PER_SLICE, tau=TAU,
                                   labels_opened=0, seconds=time.monotonic() - start,
                                   initial_monitor=monitors[0], final_monitor=monitors[-1]), indent=2))
    m = monitors[-1]
    print(f"{kind} fold {fold}: {steps} updates, relation r {monitors[0]['relation_r']:.3f} -> {m['relation_r']:.3f}, "
          f"code_std {m['code_std']:.4f}", flush=True)
    return ck
