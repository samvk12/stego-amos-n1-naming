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

from torch import nn

from src2 import utils
from src2.modules import StegoHead

from . import boundary, features, positions
from .train_p1 import CONFIG


class PosHead(nn.Module):
    """STEGO-style head (linear + nonlinear 1x1 branches, Dropout2d .1) whose input is the
    frozen BiomedCLIP token plus a generic positional encoding of the patch's body-relative
    (x, y). Inference uses the nonlinear branch (as the optimized P1 head)."""

    def __init__(self, enc_dim=positions.ENC_DIM):
        super().__init__()
        self.dropout = nn.Dropout2d(p=.1)
        self.cluster1 = nn.Sequential(nn.Conv2d(768 + enc_dim, 70, 1))
        self.cluster2 = nn.Sequential(nn.Conv2d(768 + enc_dim, 768, 1), nn.ReLU(), nn.Conv2d(768, 70, 1))

    def embed(self, features, pos_maps):
        if self.training:
            raise ValueError("Inference requires eval mode")
        return self.cluster2(torch.cat([features, pos_maps], dim=1))

PATCHES_PER_SLICE = 128
TAU = 0.1


SIGMA = 0.1  # positional kernel width, body-normalized units


def teacher_relations(t, p, alpha):
    """(1 - alpha) * feature cosine + alpha * Gaussian kernel of body-normalized distance."""
    st = t @ t.T
    if p is None or alpha == 0:
        return st
    d2 = torch.cdist(p, p) ** 2
    return (1 - alpha) * st + alpha * torch.exp(-d2 / (2 * SIGMA ** 2))


def relation_loss(t, z, kind, p=None, alpha=0.0):
    st, sz = teacher_relations(t, p, alpha), z @ z.T
    off = ~torch.eye(len(t), dtype=torch.bool)
    if kind in ("rp-mse", "rp-pos"):
        return ((sz - st)[off] ** 2).mean()
    neg = torch.finfo(st.dtype).min
    log_p = F.log_softmax(st.masked_fill(~off, neg) / TAU, dim=1)
    log_q = F.log_softmax(sz.masked_fill(~off, neg) / TAU, dim=1)
    p = log_p.exp()
    return (p * (log_p - log_q)).masked_fill(~off, 0).sum(1).mean()


@torch.no_grad()
def monitor(head, t_fixed, p_fixed=None, alpha=0.0):
    """Relation fidelity (Pearson r between teacher and code relations) and collapse indicators."""
    head.eval()
    x = t_fixed[..., None, None]
    if p_fixed is not None:
        x = torch.cat([x, positions.encoding(p_fixed)[..., None, None]], dim=1)
    z = F.normalize(head.cluster2(x)[..., 0, 0], dim=1)
    off = ~torch.eye(len(z), dtype=torch.bool)
    a, b = teacher_relations(t_fixed, p_fixed, alpha)[off], (z @ z.T)[off]
    r = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    return dict(relation_r=r, code_std=float(z.std(0).mean()), mean_code_cosine=float(b.mean()),
                mean_feature_cosine=float(a.mean()))


NB_PAIRS = 64  # neighbour pairs per slice for the boundary term (half uniform, half evidence-weighted)


def parse(kind):
    """'rp-kl', 'rp-mse', 'rp-pos-<alpha>' or 'rp-bd-<beta>' -> (loss kind, alpha or beta)."""
    if kind.startswith("rp-pos"):   # 'rp-pos-0.5' -> alpha 0.5
        return "rp-pos", float(kind[len("rp-pos-"):]) if len(kind) > len("rp-pos") else 0.5
    if kind.startswith("rp-bd"):    # 'rp-bd-0.5' -> beta 0.5 (boundary-aware RP-MSE)
        return "rp-bd", float(kind[len("rp-bd-"):]) if len(kind) > len("rp-bd") else 0.5
    if kind.startswith("rp-fp"):    # 'rp-fp-1' -> mu 1 (local feature-relation preservation)
        return "rp-fp", float(kind[len("rp-fp-"):]) if len(kind) > len("rp-fp") else 1.0
    return kind, 0.0


COLLAPSE_WEIGHT = 1.0  # extra weight when the head makes a pair MORE similar than BiomedCLIP


def preservation_loss(head, arrays, bodies, rows, ids, rng):
    """Local feature-relation preservation on neighbouring body patches: the head's cosine
    must match BiomedCLIP's cosine (no intensity, no labels). Half of the pairs are sampled
    in proportion to how different BiomedCLIP considers them (1 - cosine), and errors where
    the head makes a pair more similar than BiomedCLIP does (collapse) are weighted extra."""
    ti, tj = [], []
    for i in ids:
        c, z = rows[i]
        tok = np.asarray(arrays[c][z], np.float32)
        t = tok / np.linalg.norm(tok, axis=1, keepdims=True)
        body = np.asarray(bodies[c][z], bool).reshape(28, 28)
        cand_a, cand_b = [], []
        for dr, dc in boundary.NEIGHBOURS:
            r, col = np.nonzero(body)
            r2, c2 = r + dr, col + dc
            keep = (r2 >= 0) & (r2 < 28) & (c2 >= 0) & (c2 < 28)
            r, col, r2, c2 = r[keep], col[keep], r2[keep], c2[keep]
            keep = body[r2, c2]
            cand_a.append((r * 28 + col)[keep]); cand_b.append((r2 * 28 + c2)[keep])
        a, b = np.concatenate(cand_a), np.concatenate(cand_b)
        if not len(a):
            continue
        half = NB_PAIRS // 2
        pick = rng.choice(len(a), half, replace=len(a) < half)
        w = np.clip(1 - (t[a] * t[b]).sum(1), 1e-6, None)
        pick = np.concatenate([pick, rng.choice(len(a), half, replace=True, p=w / w.sum())])
        ti.append(tok[a[pick]]); tj.append(tok[b[pick]])
    ti = F.normalize(torch.from_numpy(np.concatenate(ti)), dim=1)
    tj = F.normalize(torch.from_numpy(np.concatenate(tj)), dim=1)
    target = (ti * tj).sum(1)
    zi = F.normalize(head.cluster2(head.dropout(ti[..., None, None]))[..., 0, 0], dim=1)
    zj = F.normalize(head.cluster2(head.dropout(tj[..., None, None]))[..., 0, 0], dim=1)
    err = (zi * zj).sum(1) - target
    return (err ** 2 + COLLAPSE_WEIGHT * torch.relu(err) ** 2).mean()


def boundary_loss(head, arrays, evidence, rows, ids, rng, beta):
    """Neighbour pairs (i, j): student cosine must match the frozen cosine lowered by
    beta * boundary evidence, so adjacent patches separated by an anatomical edge are
    pushed apart and adjacent patches of the same tissue stay together."""
    ti, tj, bs = [], [], []
    for i in ids:
        c, z = rows[i]
        ev, ok, zmap = evidence[c]
        j = zmap[z]
        flat = np.flatnonzero(ok[j].ravel())
        if not len(flat):
            continue
        w = ev[j].ravel()[flat]
        half = NB_PAIRS // 2
        pick = rng.choice(flat, half, replace=len(flat) < half)
        if w.sum() > 0:
            pick = np.concatenate([pick, rng.choice(flat, half, replace=True, p=w / w.sum())])
        patch, k = np.divmod(pick, 8)
        r, col = np.divmod(patch, 28)
        dr, dc = np.array(boundary.NEIGHBOURS)[k].T
        nb = (r + dr) * 28 + (col + dc)
        tok = np.asarray(arrays[c][z], np.float32)
        ti.append(tok[patch]); tj.append(tok[nb]); bs.append(ev[j][patch, k])
    ti = F.normalize(torch.from_numpy(np.concatenate(ti)), dim=1)
    tj = F.normalize(torch.from_numpy(np.concatenate(tj)), dim=1)
    b = torch.from_numpy(np.concatenate(bs).astype(np.float32))
    target = ((ti * tj).sum(1) - beta * b).clamp(-1, 1)
    zi = F.normalize(head.cluster2(head.dropout(ti[..., None, None]))[..., 0, 0], dim=1)
    zj = F.normalize(head.cluster2(head.dropout(tj[..., None, None]))[..., 0, 0], dim=1)
    return (((zi * zj).sum(1) - target) ** 2).mean()


def train_fold(fold, train_cases, cache, out, kind, updates=None, boundary_dir=None):
    kind, alpha = parse(kind)
    assert kind in ("rp-kl", "rp-mse", "rp-pos", "rp-bd", "rp-fp")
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
    evidence = {}
    if kind == "rp-bd":   # label-free boundary evidence (boundary.py), precomputed per case
        bdir = Path(boundary_dir) if boundary_dir else Path(cache).parent / "boundary"
        for c in train_cases:
            ev, ok, zs = boundary.load(bdir, c)
            evidence[c] = (ev, ok, {int(z): j for j, z in enumerate(zs)})

    def sample(ii, rng, with_pos=False):
        t, p = [], []
        for i in ii:
            c, z = rows[i]
            idx = np.flatnonzero(bodies[c][z])
            idx = rng.choice(idx, PATCHES_PER_SLICE, replace=len(idx) < PATCHES_PER_SLICE)
            t.append(np.asarray(arrays[c][z][idx], np.float32))
            p.append(positions.grid_positions(bodies[c][z])[idx])
        t = F.normalize(torch.from_numpy(np.concatenate(t)), dim=1)
        return (t, torch.from_numpy(np.concatenate(p))) if with_pos else t

    pos = kind == "rp-pos"
    utils.setup(cfg)
    head = PosHead() if pos else StegoHead(clean_teacher=True)
    optim = torch.optim.Adam(head.parameters(), lr=ns["lr"])
    rng = np.random.default_rng(0)
    mrng = np.random.default_rng(ns["monitor_seed"])
    mon_ids = [int(mrng.choice([i for i, (cc, _) in enumerate(rows) if cc == c])) for c in train_cases]
    t_fixed, p_fixed = sample(mon_ids, mrng, with_pos=True)
    mon = lambda: monitor(head, t_fixed, p_fixed if pos else None, alpha)
    monitors = [dict(step=0, **mon())]
    order, cursor, start = rng.permutation(len(rows)), 0, time.monotonic()
    with (dest / "loss.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            if cursor + ns["batch_size"] > len(order):
                order, cursor = rng.permutation(len(rows)), 0
            ids = order[cursor:cursor + ns["batch_size"]]; cursor += ns["batch_size"]
            t, p = sample(ids, rng, with_pos=True)
            head.train()
            x = head.dropout(t[..., None, None])
            if pos:
                x = torch.cat([x, positions.encoding(p)[..., None, None]], dim=1)
            z = F.normalize(head.cluster2(x)[..., 0, 0], dim=1)
            loss = relation_loss(t, z, "rp-mse" if kind in ("rp-bd", "rp-fp") else kind, p if pos else None, alpha if pos else 0.0)
            entry = dict(step=step, relation=float(loss.detach()))
            if kind == "rp-bd":
                lb = boundary_loss(head, arrays, evidence, rows, ids, rng, alpha)
                loss = loss + lb
                entry["boundary"] = float(lb.detach())
            if kind == "rp-fp":
                lp = preservation_loss(head, arrays, bodies, rows, ids, rng)
                loss = loss + alpha * lp
                entry["preservation"] = float(lp.detach())
            assert torch.isfinite(loss)
            optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            entry["loss"] = float(loss.detach())
            if step % ns["monitor_every"] == 0:
                entry["monitor"] = mon(); monitors.append(dict(step=step, **entry["monitor"]))
            print(json.dumps(entry), file=log, flush=True)
    torch.save(dict(state_dict=head.state_dict(), kind=kind, alpha=alpha, sigma=SIGMA, step=steps), ck)
    rec.write_text(json.dumps(dict(fold=fold, kind=kind, alpha=alpha, sigma=SIGMA, seed=0, updates=steps, train_cases=train_cases,
                                   training_slices=len(rows), patches_per_slice=PATCHES_PER_SLICE, tau=TAU,
                                   labels_opened=0, seconds=time.monotonic() - start,
                                   initial_monitor=monitors[0], final_monitor=monitors[-1]), indent=2))
    m = monitors[-1]
    print(f"{kind}{'-' + str(alpha) if kind in ('rp-pos', 'rp-bd', 'rp-fp') else ''} fold {fold}: {steps} updates, relation r {monitors[0]['relation_r']:.3f} -> {m['relation_r']:.3f}, "
          f"code_std {m['code_std']:.4f}", flush=True)
    return ck


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    head = PosHead() if state.get("kind") == "rp-pos" else StegoHead()
    head.load_state_dict(state["state_dict"], strict=True)
    return head.eval().requires_grad_(False)
