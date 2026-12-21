"""Stage 3: label-free rendering refinement and a finer (56x56) feature grid.

All steps are fixed in advance (no tuning on evaluation cases) and use no labels:
- guided: each organ's patch-level mask is upsampled bilinearly into the crop and
  filtered with a guided filter whose guide is the windowed CT slice (box 17 px,
  eps 0.01, as Round 27's U2 rendering); threshold 0.5. Liver/spleen conflicts go
  to the higher filtered score.
- cleanup: per-slice hole filling, then the largest 26-connected 3D component
  per organ over the stack of scored slices.
- fine grid: four 448 crops shifted by half a patch (reflect padding of 8 px on
  the right/bottom; offsets (0,0), (0,8), (8,0), (8,8)) interleaved into a 56x56
  token grid (as Round 29's arm A1). Heads, centres and N1 names are reused.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from . import backbone, data, features, n1, positions, train_rp

OFFSETS = ((0, 0), (0, 8), (8, 0), (8, 8))


# ---------------------------------------------------------------- fine features
def fine_body(hu, box, g=56):
    """Body eligibility of a g x g grid whose centres sit at 8(k+1) px of the 448 crop."""
    h, w = hu.shape
    body = ndi.binary_fill_holes(data.largest(ndi.binary_opening(hu > -500, structure=data._DISK), np.ones((3, 3), int)))
    y0, x0, side = box
    k = (np.arange(g) + 1) * (448 / g) / 448 * side - .5
    cy, cx = np.meshgrid(y0 + k, x0 + k, indexing="ij")
    iy, ix = np.floor(cy + .5).astype(int).ravel(), np.floor(cx + .5).astype(int).ravel()
    inside = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    out = inside.copy(); out[inside] = body[iy[inside], ix[inside]]
    return out


def extract_fine(cases, data_root, cache, out, batch=4):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model = None
    for case in cases:
        dest = out / f"{case}_fine.npy"
        if dest.exists():
            continue
        model = model or backbone.load_dense()
        meta, _, _, win = features.load(cache, case)
        vol, _ = data.load_volume(data_root, case)
        zs = meta["sampled"]
        tok = np.lib.format.open_memmap(out / f"{case}_fine.partial.npy", mode="w+", dtype=np.float16, shape=(len(zs), 56, 56, 768))
        body = np.zeros((len(zs), 56 * 56), bool)
        for j in range(0, len(zs), batch):
            ix = zs[j:j + batch]
            x = torch.stack([data.image_tensor(data.crop_image(win[z].astype(np.float32) / 65535., meta["boxes"][z]), 448) for z in ix])
            x = F.pad(x, (0, 8, 0, 8), mode="reflect")
            grid = torch.empty(len(ix), 768, 56, 56)
            for dy, dx in OFFSETS:
                grid[:, :, dy // 8::2, dx // 8::2] = backbone.dense_tokens(model, x[:, :, dy:dy + 448, dx:dx + 448].contiguous())
            tok[j:j + len(ix)] = grid.permute(0, 2, 3, 1).numpy().astype(np.float16)
        for j, z in enumerate(zs):
            body[j] = fine_body(vol[z], meta["boxes"][z])
        tok.flush(); del tok
        (out / f"{case}_fine.partial.npy").replace(dest)
        np.save(out / f"{case}_fine_body.npy", body)
        print("fine features", case, len(zs), flush=True)


def fine_codes(head, lam, tok, body, j):
    """Codes of sampled slice j on the 56x56 grid (same encoder as '<base>+cpos<lam>');
    head=None means no head (frozen BiomedCLIP tokens)."""
    x = F.normalize(torch.from_numpy(np.asarray(tok[j], np.float32)).permute(2, 0, 1)[None], dim=1)
    if head is None:
        c = x[0].permute(1, 2, 0).reshape(-1, x.shape[1]).numpy()
    else:
        with torch.no_grad():
            c = head.embed(x)[0].permute(1, 2, 0).reshape(-1, 70).numpy()
    c = n1.normalize(c)
    b = body[j].reshape(56, 56)
    gy, gx = np.mgrid[:56, :56].astype(np.float32)
    if b.any():
        ys, xs = np.nonzero(b)
        p = np.stack([((gx - xs.min()) / max(1, xs.max() - xs.min())).ravel(), ((gy - ys.min()) / max(1, ys.max() - ys.min())).ravel()], 1)
    else:
        p = np.stack([gx.ravel() / 55, gy.ravel() / 55], 1)
    return np.concatenate([c, lam * (p - 0.5)], axis=1)


# ----------------------------------------------------------------- rendering
def guided(im, p, size=17, eps=0.01):
    mi = ndi.uniform_filter(im, size, mode="reflect"); mp = ndi.uniform_filter(p, size, mode="reflect")
    cov = ndi.uniform_filter(im * p, size, mode="reflect") - mi * mp
    var = ndi.uniform_filter(im * im, size, mode="reflect") - mi * mi
    a = cov / (var + eps); b = mp - a * mi
    return np.clip(ndi.uniform_filter(a, size, mode="reflect") * im + ndi.uniform_filter(b, size, mode="reflect"), 0, 1)


def render(grid_ids, body_grid, lset, sset, box, shape, window, g, use_guided):
    """One slice -> (liver, spleen) native boolean masks."""
    gid = np.where(body_grid, grid_ids, -1).reshape(g, g)
    half = box[2] / (2 * g) if g == 56 else 0.0       # fine-grid centres sit half a cell lower/right
    rec = {"box": [int(round(box[0] + half)), int(round(box[1] + half)), box[2]], "shape": shape}
    maps = []
    for cs in (lset, sset):
        m = np.isin(gid, list(cs)).astype(np.float32)
        if use_guided:
            soft = data.inverse_grid(m, rec, mode="bilinear", outside=0)
            maps.append(guided(window, soft))
        else:
            maps.append(data.inverse_grid(m, rec, mode="nearest", outside=0))
    liver, spleen = maps[0] >= .5, maps[1] >= .5
    both = liver & spleen
    liver[both] = maps[0][both] >= maps[1][both]; spleen[both] = ~liver[both]
    return liver, spleen


def cleanup(stack):
    stack = np.stack([ndi.binary_fill_holes(s) for s in stack])
    lab, n = ndi.label(stack, structure=np.ones((3, 3, 3), int))
    if not n:
        return stack
    counts = np.bincount(lab.ravel()); counts[0] = 0
    return lab == counts.argmax()


BF_TOL = 2  # boundary F1 tolerance, native pixels


def boundary_f1(pred, truth, tol=BF_TOL):
    """Boundary F1 over a stack of 2D slices: predicted / true organ edges (mask minus its
    erosion) count as matched when within `tol` pixels of the other's edge; pooled over slices."""
    tp_p = n_p = tp_t = n_t = 0
    for p, y in zip(pred, truth):
        bp, by = p & ~ndi.binary_erosion(p), y & ~ndi.binary_erosion(y)
        if bp.any():
            n_p += int(bp.sum())
            if by.any():
                tp_p += int((ndi.distance_transform_edt(~by)[bp] <= tol).sum())
        if by.any():
            n_t += int(by.sum())
            if bp.any():
                tp_t += int((ndi.distance_transform_edt(~bp)[by] <= tol).sum())
    if n_p == 0 and n_t == 0:
        return 1.0
    prec, rec = (tp_p / n_p if n_p else 0.0), (tp_t / n_t if n_t else 0.0)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def scores(pred, truth, with_boundary=True):
    out = {}
    for organ in ("liver", "spleen"):
        p, y = pred[organ], truth[organ]
        tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
        u = tp + fp + fn
        out[f"{organ}_iou"] = tp / u if u else 1.0
        out[f"{organ}_dice"] = 2 * tp / (2 * tp + fp + fn) if u else 1.0
        if with_boundary:
            out[f"{organ}_bf1"] = boundary_f1(p, y)
    return out


def evaluate(all_folds, n_eval, work, k, lam=1.0, base="rp-mse", fine_dir=None):
    work = Path(work)
    head_name = f"{base}+cpos{lam}"
    out = work / f"n1_{head_name}_K{k}_cal"
    po = json.loads((out / "summary_per_organ.json").read_text())
    tl, ts = po["chosen_tau_liver"], po["chosen_tau_spleen"]
    rows = []
    for f in sorted(all_folds):
        encode = n1.make_encoder(head_name, work / f"heads_{base}", f)
        head = None if base == "frozen" else train_rp.load(work / f"heads_{base}" / f"fold{f}/final.pt")
        centres, z = np.load(out / f"fold{f}_centres.npy"), np.load(out / f"fold{f}_N1_z.npy")
        lset, sset = n1.organ_sets_split(z, tl, ts)
        for i, c in enumerate(all_folds[f]):
            meta, tok, body, win = features.load(work / "features", c)
            lab = data.load_label(work / "amos", c, meta["rule"])
            zs, shape = meta["sampled"], meta["shape"]
            truth = {"liver": np.stack([lab[z] == data.LIVER for z in zs]), "spleen": np.stack([lab[z] == data.SPLEEN for z in zs])}
            grids = {"28": [(n1.normalize(encode(tok, body, [z])) @ centres.T).argmax(1) for z in zs]}
            bodies = {"28": [body[z] for z in zs]}
            if fine_dir is not None:
                ft = np.load(Path(fine_dir) / f"{c}_fine.npy", mmap_mode="r"); fb = np.load(Path(fine_dir) / f"{c}_fine_body.npy")
                grids["56"] = [(n1.normalize(fine_codes(head, lam, ft, fb, j)) @ centres.T).argmax(1) for j in range(len(zs))]
                bodies["56"] = list(fb)
            variants = [("R0 hard 28x28", "28", False, False), ("R1 + guided", "28", True, False), ("R2 + guided + 3D cleanup", "28", True, True)]
            if fine_dir is not None:
                variants += [("R3 56x56 hard", "56", False, False), ("R3 56x56 + guided + 3D cleanup", "56", True, True)]
            for name, g, use_g, clean in variants:
                pred = {"liver": [], "spleen": []}
                for j, zz in enumerate(zs):
                    l, s = render(grids[g][j], bodies[g][j], lset, sset, meta["boxes"][zz], shape,
                                  np.asarray(win[zz], np.float32) / 65535., int(g), use_g)
                    pred["liver"].append(l); pred["spleen"].append(s)
                pred = {o: np.stack(v) for o, v in pred.items()}
                if clean:
                    pred = {o: cleanup(v) for o, v in pred.items()}
                rows.append(dict(case=c, fold=f, role="eval" if i < n_eval else "calib", variant=name, **scores(pred, truth)))
        print("stage3 fold", f, "done", flush=True)
    summary = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        summary[name] = n1.summarize([r for r in rows if r["variant"] == name and r["role"] == "eval"])
    (out / "stage3_per_case.json").write_text(json.dumps(rows, indent=2))
    (out / "stage3_summary.json").write_text(json.dumps(dict(tau_liver=tl, tau_spleen=ts, k=k, variants=summary), indent=2))
    return summary
