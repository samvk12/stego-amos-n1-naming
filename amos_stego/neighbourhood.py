"""Neighbourhood-aware cluster assignment (label-free), replacing plain nearest-centre K-means
assignment while keeping the fold's RP-MSE head, K=128 centres and N1 names unchanged.

Inputs per scored slice, on the 56x56 fine grid: x = L2-normalized [head code, lam*(x, y)],
scores s_ik = cos(x_i, centre_k), CT guide I_i = mean windowed intensity of the cell.
  kmeans    : argmax_k s_ik                                   (baseline, = final pipeline)
  bilateral : x'_i = normalize(sum_j w_ij x_j) over a (2r+1)^2 window, then argmax;
              w_ij = exp(-d_ij^2 / 2 sigma_s^2) * exp(-(1 - cos(x_i, x_j)) / sigma_f)
                     * exp(-(I_i - I_j)^2 / 2 sigma_i^2)        (edge-preserving)
  mrf       : contrast-sensitive Potts model solved by ICM from the K-means labels:
              E = sum_i (1 - s_i,l_i) + gamma * sum_(i,j) w_ij [l_i != l_j],
              w_ij = exp(-(I_i - I_j)^2 / 2 sigma_i^2); 8-neighbours in-plane, optionally the
              same cell on the adjacent scored slices (3D)
  superpixel: SLIC regions of the windowed CT slice (inside the body); each region takes the
              argmax of its pixel-averaged cluster scores, so edges follow CT boundaries
Grid outputs go through the same guided rendering + 3D cleanup as the final pipeline;
superpixel outputs are already at native resolution and get the 3D cleanup only.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy import sparse
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from . import data, features, n1, refine, train_rp

G = 56
NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def cell_intensity(window_u16, box):
    crop = data.crop_image(np.asarray(window_u16, np.float32) / 65535., box)
    img = TF.resize(torch.from_numpy(crop)[None], [448, 448], interpolation=InterpolationMode.BILINEAR, antialias=True)[0].numpy()
    return img.reshape(G, 8, G, 8).mean(axis=(1, 3))


def shift(a, dy, dx, fill):
    """out[y, x] = a[y + dy, x + dx] (fill outside)."""
    out = np.full_like(a, fill)
    ys, yd = (slice(0, G - dy), slice(dy, G)) if dy >= 0 else (slice(-dy, G), slice(0, G + dy))
    xs, xd = (slice(0, G - dx), slice(dx, G)) if dx >= 0 else (slice(-dx, G), slice(0, G + dx))
    out[ys, xs] = a[yd, xd]
    return out


def bilateral(x, inten, body, r=2, sigma_s=1.5, sigma_f=0.2, sigma_i=0.05):
    X = x.reshape(G, G, -1); I = inten; B = body.reshape(G, G)
    acc = np.zeros_like(X); wsum = np.zeros((G, G), np.float32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            X2, I2, B2 = shift(X, dy, dx, 0.0), shift(I, dy, dx, 0.0), shift(B, dy, dx, False)
            w = np.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2)) * np.exp(-(1 - (X * X2).sum(-1)) / sigma_f)
            if sigma_i:
                w = w * np.exp(-((I - I2) ** 2) / (2 * sigma_i ** 2))
            w = np.where(B & B2, w, 0.0).astype(np.float32)
            acc += w[..., None] * X2; wsum += w
    out = np.where((wsum > 0)[..., None], acc / np.maximum(wsum, 1e-12)[..., None], X)
    return n1.normalize(out.reshape(G * G, -1))


def mrf_stack(scores, intens, bodies, gamma, sigma_i=0.05, w3d=0.0, iters=5):
    """ICM on a stack of slices. scores (S, 3136, K) cosine; returns labels (S, 3136)."""
    S, N, K = scores.shape
    cost = 1.0 - scores
    lab = scores.argmax(-1).reshape(S, G, G)
    body = bodies.reshape(S, G, G)
    I = intens
    links = []   # (weight (S,G,G), function to fetch neighbour labels)
    for dy, dx in NB8:
        w = np.exp(-((I - np.stack([shift(i, dy, dx, 0.0) for i in I])) ** 2) / (2 * sigma_i ** 2))
        w *= body & np.stack([shift(b, dy, dx, False) for b in body])
        links.append((w.astype(np.float32), ("xy", dy, dx)))
    if w3d > 0 and S > 1:
        for ds in (-1, 1):
            I2 = np.roll(I, -ds, axis=0); B2 = np.roll(body, -ds, axis=0)
            w = w3d * np.exp(-((I - I2) ** 2) / (2 * sigma_i ** 2)) * body * B2
            if ds == -1: w[0] = 0
            else: w[-1] = 0
            links.append((w.astype(np.float32), ("z", ds)))
    for _ in range(iters):
        agree = np.zeros((S, G, G, K), np.float32); wtot = np.zeros((S, G, G), np.float32)
        for w, spec in links:
            nb = np.stack([shift(l, spec[1], spec[2], -1) for l in lab]) if spec[0] == "xy" else np.roll(lab, -spec[1], axis=0)
            valid = (w > 0) & (nb >= 0)
            s_, y_, x_ = np.nonzero(valid)
            np.add.at(agree, (s_, y_, x_, nb[valid]), w[valid])
            wtot += np.where(valid, w, 0)
        total = cost.reshape(S, G, G, K) + gamma * (wtot[..., None] - agree)
        new = total.argmin(-1)
        new = np.where(body, new, scores.argmax(-1).reshape(S, G, G))
        if np.array_equal(new, lab):
            break
        lab = new
    return lab.reshape(S, N)


def superpixel_masks(window_u16, box, shape, scores, body_grid, lset, sset, n_segments, compactness):
    from skimage.segmentation import slic
    im = np.asarray(window_u16, np.float32) / 65535.
    h, w = shape
    half = box[2] / (2 * G)
    rec = {"box": [int(round(box[0] + half)), int(round(box[1] + half)), box[2]], "shape": shape}
    cell = data.inverse_grid(np.arange(G * G, dtype=np.float32).reshape(G, G), rec, mode="nearest", outside=-1).astype(np.int64)
    inbody = np.zeros(G * G, bool); inbody[:] = np.asarray(body_grid, bool)
    pix_body = (cell >= 0) & inbody[np.clip(cell, 0, None)]
    liver = np.zeros(shape, bool); spleen = np.zeros(shape, bool)
    if not pix_body.any():
        return liver, spleen
    sp = slic(im, n_segments=n_segments, compactness=compactness, channel_axis=None, mask=pix_body, start_label=1)
    m = (sp > 0)
    rows, cols = sp[m] - 1, cell[m]
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(sp.max(), G * G))
    lab = np.asarray((M @ scores) / np.maximum(M.sum(1), 1)).argmax(1)
    region = np.zeros(sp.max() + 1, np.int64) - 1; region[1:] = lab
    full = region[sp]
    liver = np.isin(full, list(lset)) & m
    spleen = np.isin(full, list(sset)) & m
    return liver, spleen


def case_inputs(work, head, lam, centres, case):
    meta, _, _, win = features.load(work / "features", case)
    ft = np.load(work / "fine" / f"{case}_fine.npy", mmap_mode="r"); fb = np.load(work / "fine" / f"{case}_fine_body.npy")
    zs = meta["sampled"]
    xs = [n1.normalize(refine.fine_codes(head, lam, ft, fb, j)) for j in range(len(zs))]
    return dict(meta=meta, win=win, zs=zs, xs=xs, scores=np.stack([x @ centres.T for x in xs]),
                intens=np.stack([cell_intensity(win[z], meta["boxes"][z]) for z in zs]), bodies=fb)


def predict(ci, variant, lset, sset):
    meta, win, zs = ci["meta"], ci["win"], ci["zs"]
    kind, p = variant["kind"], variant.get("params", {})
    if kind == "superpixel":
        out = [superpixel_masks(win[z], meta["boxes"][z], meta["shape"], ci["scores"][j], ci["bodies"][j], lset, sset, **p) for j, z in enumerate(zs)]
    else:
        if kind == "kmeans":
            ids = ci["scores"].argmax(-1)
        elif kind == "bilateral":
            centres = variant["centres"]
            ids = np.stack([(bilateral(ci["xs"][j], ci["intens"][j], ci["bodies"][j], **p) @ centres.T).argmax(1) for j in range(len(zs))])
        elif kind == "mrf":
            ids = mrf_stack(ci["scores"], ci["intens"], ci["bodies"], **p)
        out = [refine.render(ids[j], ci["bodies"][j], lset, sset, meta["boxes"][z], meta["shape"],
                             np.asarray(win[z], np.float32) / 65535., G, True) for j, z in enumerate(zs)]
    pred = {"liver": np.stack([o[0] for o in out]), "spleen": np.stack([o[1] for o in out])}
    return {o: refine.cleanup(v) for o, v in pred.items()}


def evaluate(work, variants, roles=("calib",), n_eval=4, k=128, lam=1.0, base="rp-mse", out_name="neighbourhood"):
    """Score each variant on the cases of the given roles; returns rows."""
    work = Path(work)
    folds = data.subset_folds(5)
    nout = work / f"n1_{base}+cpos{lam}_K{k}_cal"
    po = json.loads((nout / "summary_per_organ.json").read_text())
    rows = []
    for f in sorted(folds):
        head = None if base == "frozen" else train_rp.load(work / f"heads_{base}" / f"fold{f}/final.pt")
        centres, z = np.load(nout / f"fold{f}_centres.npy"), np.load(nout / f"fold{f}_N1_z.npy")
        lset, sset = n1.organ_sets_split(z, po["chosen_tau_liver"], po["chosen_tau_spleen"])
        for i, c in enumerate(folds[f]):
            role = "eval" if i < n_eval else "calib"
            if role not in roles:
                continue
            ci = case_inputs(work, head, lam, centres, c)
            lab = data.load_label(work / "amos", c, ci["meta"]["rule"])
            truth = {"liver": np.stack([lab[zz] == data.LIVER for zz in ci["zs"]]), "spleen": np.stack([lab[zz] == data.SPLEEN for zz in ci["zs"]])}
            for v in variants:
                v = dict(v, centres=centres)
                pred = predict(ci, v, lset, sset)
                rows.append(dict(case=c, fold=f, role=role, variant=v["name"], **refine.scores(pred, truth)))
        print(f"neighbourhood fold {f} done", flush=True)
    return rows


def grid():
    v = [dict(name="kmeans", kind="kmeans")]
    for sf in (0.1, 0.3):
        for si in (0.05, None):
            v.append(dict(name=f"bilateral sf={sf} si={si}", family="bilateral", kind="bilateral", params=dict(sigma_f=sf, sigma_i=si)))
    for g in (0.05, 0.1, 0.2, 0.4):
        for w3 in (0.0, 0.5, 1.0):
            v.append(dict(name=f"mrf gamma={g} w3d={w3}", family="mrf", kind="mrf", params=dict(gamma=g, w3d=w3)))
    for ns in (800, 2000, 4000):
        for cp in (0.02, 0.1):
            v.append(dict(name=f"superpixel n={ns} c={cp}", family="superpixel", kind="superpixel", params=dict(n_segments=ns, compactness=cp)))
    return v


def miou(rows):
    return 100 * float(np.mean([(r["liver_iou"] + r["spleen_iou"]) / 2 for r in rows]))


def main(work="work25"):
    """Choose each family's parameters on calibration cases, then score the choices once on
    evaluation cases; writes neighbourhood_{calibration,evaluation}.json under work/."""
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    work = Path(work)
    variants = grid()
    cal_path = work / "neighbourhood_calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else evaluate(work, variants, roles=("calib",))
    cal_path.write_text(json.dumps(cal, indent=2))
    table = {v["name"]: miou([r for r in cal if r["variant"] == v["name"]]) for v in variants}
    chosen = [variants[0]]
    for fam in ("bilateral", "mrf", "superpixel"):
        best = max((v for v in variants if v.get("family") == fam), key=lambda v: table[v["name"]])
        chosen.append(best)
        print(f"CALIB best {fam}: {best['name']} -> {table[best['name']]:.2f} (kmeans {table['kmeans']:.2f})", flush=True)
    overall = max(chosen, key=lambda v: table[v["name"]])
    ev = evaluate(work, chosen, roles=("eval",))
    summary = {}
    base = {r["case"]: (r["liver_iou"] + r["spleen_iou"]) / 2 for r in ev if r["variant"] == "kmeans"}
    rng = np.random.default_rng(0)
    for v in chosen:
        rr = [r for r in ev if r["variant"] == v["name"]]
        s = n1.summarize(rr)
        d = np.array([(r["liver_iou"] + r["spleen_iou"]) / 2 - base[r["case"]] for r in rr]) * 100
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        s.update(calib_miou=table[v["name"]], delta_vs_kmeans=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 better_cases=int((d > 0).sum()), chosen_on_calibration_overall=v["name"] == overall["name"])
        summary[v["name"]] = s
        print(f"EVAL {v['name']}: mIoU {s['miou_liver_spleen']:.2f} Dice {s['mean_dice_liver_spleen']:.2f} BF1 {s['mean_bf1']:.2f} "
              f"delta {s['delta_vs_kmeans']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] better {s['better_cases']}/20", flush=True)
    (work / "neighbourhood_evaluation.json").write_text(json.dumps(dict(calibration_table=table, chosen=[v["name"] for v in chosen],
                                                                       overall_choice=overall["name"], summary=summary, rows=ev), indent=2))


def extend_mrf(work="work25", gammas=(0.4, 0.8, 1.6), w3ds=(1.0, 2.0, 4.0)):
    """Second, stronger MRF grid (the first grid's best sat at its edge): choose on calibration
    cases only, then score the choice once on evaluation cases against K-means."""
    torch.use_deterministic_algorithms(False); torch.set_num_threads(4)
    work = Path(work)
    variants = [dict(name=f"mrf gamma={g} w3d={w}", family="mrf", kind="mrf", params=dict(gamma=g, w3d=w)) for g in gammas for w in w3ds]
    cal = evaluate(work, variants, roles=("calib",))
    table = {v["name"]: miou([r for r in cal if r["variant"] == v["name"]]) for v in variants}
    best = max(variants, key=lambda v: table[v["name"]])
    prev = json.loads((work / "neighbourhood_evaluation.json").read_text())
    base = {r["case"]: (r["liver_iou"] + r["spleen_iou"]) / 2 for r in prev["rows"] if r["variant"] == "kmeans"}
    ev = evaluate(work, [best], roles=("eval",))
    s = n1.summarize(ev)
    d = np.array([(r["liver_iou"] + r["spleen_iou"]) / 2 - base[r["case"]] for r in ev]) * 100
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    s.update(calib_miou=table[best["name"]], delta_vs_kmeans=float(d.mean()),
             ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], better_cases=int((d > 0).sum()))
    (work / "neighbourhood_mrf_extended.json").write_text(json.dumps(dict(calibration_table=table, chosen=best["name"], summary=s,
                                                                         calibration_rows=cal, rows=ev), indent=2))
    print(f"EVAL {best['name']}: mIoU {s['miou_liver_spleen']:.2f} Dice {s['mean_dice_liver_spleen']:.2f} BF1 {s['mean_bf1']:.2f}", flush=True)


if __name__ == "__main__":
    import sys
    extend_mrf() if "--extend-mrf" in sys.argv else main()
