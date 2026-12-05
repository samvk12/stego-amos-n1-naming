"""Pipeline B: frozen BiomedCLIP -> STEGO P1 head -> spherical K-means -> N1 naming.

Follows audit/p1_cosine_comparison/run.py (fit) and audit/p1_cosine_n1/run.py
(naming, prediction, scoring). Deviation required by an AMOS-only setup: the
original head and centres came from CHAOS; here the head is the same per-fold
AMOS P1 head as pipeline A, and the centres are fitted on that fold's AMOS
training cases (64 random patches per training slice, as the original drew from
CHAOS training slices).

N1 naming (label-free; text is used only here): for each cluster take the 200
highest-cosine body patches from the fold's training cases, crop 112 px of the
windowed CT around each patch centre (zero pad), resize to 224, embed with the
frozen BiomedCLIP image tower, average the normalized embeddings and normalize;
score against 16 fixed prompts (15 organ prompts + spleen override), z-score
each prompt across clusters, liver = argmax of prompt 0, spleen = argmax of
prompt 15. Hard prediction = nearest-cosine cluster ID, nearest inverse crop.
Scored on every third native slice, case-pooled IoU/Dice.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src2 import utils

from . import backbone, data, features
from .train_p1 import codes, load_head

HEADS = ("stego", "frozen", "rp-kl", "rp-mse")
_CROP_CACHE = {}  # (case, z, iy, ix) -> 512-d crop embedding, shared by all arms in a process


def make_encoder(kind, heads_dir, fold):
    """Patch encoder for one fold: (B, 768, 28, 28) tokens -> (B*784, d) codes."""
    if kind == "frozen":   # no head: cluster the frozen 768-d BiomedCLIP tokens directly
        return lambda x: x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).numpy()
    head = load_head(Path(heads_dir) / f"fold{fold}/final.pt")
    return lambda x: codes(head, x)

PROMPTS = json.loads((data.SPLITS / "prompt_contract.json").read_text())


def normalize(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Undefined direction")
    return rows / norms


def training_codes(encode, train_cases, cache):
    rng = np.random.default_rng(20261124)
    parts = []
    for c in train_cases:
        meta, tok, _, _ = features.load(cache, c)
        for z in meta["sampled"]:
            pick = rng.choice(784, 64, replace=False)
            parts.append(encode(features.tensor(tok, [z]))[pick])
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


def fit_spherical(codes_, k):
    """Copied logic of p1_cosine_comparison.run.fit (metric == 'cosine')."""
    x = normalize(codes_)
    rng = np.random.default_rng(0)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    sums = np.zeros_like(c, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    for _ in range(8):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 4096):
            batch = x[order[start:start + 4096]]
            ids = (batch @ c.T).argmax(axis=1)
            np.add.at(sums, ids, batch)
            counts += np.bincount(ids, minlength=k)
            occ = counts > 0
            c[occ] = normalize(sums[occ] / counts[occ, None])
    return c


def top200(scores, ids):
    """Copied from p1_cosine_n1.run.top: include ties at the cutoff, sort by global ID."""
    eligible = np.arange(len(ids))
    if len(ids) > 200:
        eligible = eligible[scores >= np.partition(scores, -200)[-200]]
    order = np.lexsort((ids[eligible], -scores[eligible]))[:200]
    ix = eligible[order]
    return scores[ix], ids[ix]


def candidates(encode, centres, train_cases, cache):
    k = len(centres); per_cluster = [[] for _ in range(k)]; rows = []
    for c in train_cases:
        meta, tok, body, _ = features.load(cache, c)
        offset = len(rows)
        rows.extend((c, z, meta["boxes"][z]) for z in meta["sampled"])
        x = np.concatenate([encode(features.tensor(tok, meta["sampled"][i:i + 16])) for i in range(0, len(meta["sampled"]), 16)])
        visible = np.flatnonzero(body[meta["sampled"]].ravel())
        s = normalize(x[visible]) @ centres.T
        gids = visible + offset * 784
        for j in range(k):
            per_cluster[j].append(top200(s[:, j], gids))
    nearest = []
    for j in range(k):
        v, i = zip(*per_cluster[j])
        nearest.append(top200(np.concatenate(v), np.concatenate(i))[1])
    return nearest, rows


def name_clusters(nearest, rows, cache, model, text):
    windows = {}
    means = []
    for ids in nearest:
        inputs, keys = [], []
        for key in ids:
            g, patch = divmod(int(key), 784)
            case, z, (y, x, s) = rows[g]
            if case not in windows:
                windows[case] = features.load(cache, case)[3]
            a, b = divmod(patch, 28)
            iy = int(np.floor(y + (a + .5) * s / 28)); ix = int(np.floor(x + (b + .5) * s / 28))
            keys.append((case, z, iy, ix))
            if keys[-1] not in _CROP_CACHE:
                im = data.crop_image(windows[case][z], [iy - 56, ix - 56, 112]).astype(np.float32) / 65535.
                inputs.append((keys[-1], data.image_tensor(im, 224)))
        for i in range(0, len(inputs), 50):
            block = inputs[i:i + 50]
            v = backbone.image_embeddings(model, torch.stack([t for _, t in block])).numpy()
            _CROP_CACHE.update({k: e for (k, _), e in zip(block, v)})
        means.append(np.stack([_CROP_CACHE[k] for k in keys]).mean(axis=0))
    means = normalize(np.stack(means))
    s = means @ text.T
    sd = s.std(axis=0)
    z = np.divide(s - s.mean(axis=0), sd, out=np.zeros_like(s), where=sd > 0)
    return int(z[:, 0].argmax()), int(z[:, 15].argmax()), z


def score_case(encode, centres, liver_c, spleen_c, cache, data_root, case):
    """Primary readout = original N1 (cluster applied to every patch in the crop).
    Secondary `_body` readout = same clusters, but patches outside the label-free
    raw-HU body mask are set to background (fixes 'spleen cluster = air')."""
    meta, tok, body, _ = features.load(cache, case)
    lab = data.load_label(data_root, case, meta["rule"])
    h, w = meta["shape"]
    counts = {f"{o}{v}": [0, 0, 0] for o in ("liver", "spleen") for v in ("", "_body")}   # tp, fp, fn
    for z in meta["sampled"]:
        ids = (normalize(encode(features.tensor(tok, [z]))) @ centres.T).argmax(1)
        for v, grid in (("", ids), ("_body", np.where(body[z], ids, -1))):
            native = data.inverse_grid(grid.reshape(28, 28), {"box": meta["boxes"][z], "shape": [h, w]}, mode="nearest", outside=-1)
            for organ, c, label_id in (("liver", liver_c, data.LIVER), ("spleen", spleen_c, data.SPLEEN)):
                m, y = native == c, lab[z] == label_id
                k = counts[organ + v]
                k[0] += int((m & y).sum()); k[1] += int((m & ~y).sum()); k[2] += int((~m & y).sum())
    row = dict(case=case)
    for key, (tp, fp, fn) in counts.items():
        organ, v = (key.split("_", 1) + [""])[:2]
        v = "_" + v if v else ""
        u = tp + fp + fn
        row[f"{organ}_iou{v}"] = tp / u if u else 1.0          # original: 100 when union is empty
        row[f"{organ}_dice{v}"] = 2 * tp / (2 * tp + fp + fn) if u else 1.0
    return row


def summarize(rows):
    """Mean over cases of case-pooled IoU/Dice (percent); mIoU/mean Dice average liver and spleen."""
    m = lambda key: 100 * float(np.nanmean([r[key] for r in rows]))
    s = dict(cases=len(rows), liver_iou=m("liver_iou"), liver_dice=m("liver_dice"),
             spleen_iou=m("spleen_iou"), spleen_dice=m("spleen_dice"))
    s["miou_liver_spleen"] = (s["liver_iou"] + s["spleen_iou"]) / 2
    s["mean_dice_liver_spleen"] = (s["liver_dice"] + s["spleen_dice"]) / 2
    if "liver_iou_body" in rows[0]:
        b = {k: m(f"{k}_body") for k in ("liver_iou", "liver_dice", "spleen_iou", "spleen_dice")}
        b["miou_liver_spleen"] = (b["liver_iou"] + b["spleen_iou"]) / 2
        b["mean_dice_liver_spleen"] = (b["liver_dice"] + b["spleen_dice"]) / 2
        s["with_body_mask"] = b
    return s


def run(folds, data_root, cache, heads_dir, out, k=32, head="stego"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cases = [c for f in sorted(folds) for c in folds[f]]
    model = backbone.load_standard()
    text = backbone.text_embeddings(model, PROMPTS["liver_prompts"] + [PROMPTS["spleen_prompt_override"]]).numpy()
    rows, fits = [], {}
    for f in sorted(folds):
        done = out / f"fold{f}.json"  # per-fold checkpoint: an interrupted run resumes here
        encode = make_encoder(head, heads_dir, f)
        if done.exists():
            saved = json.loads(done.read_text())
            fits[f] = saved["fit"]
            if "liver_iou_body" not in saved["rows"][0]:   # older run: rescore with saved centres
                centres = np.load(out / f"fold{f}_centres.npy")
                saved["rows"] = [dict(fold=f, **score_case(encode, centres, fits[f]["liver_cluster"], fits[f]["spleen_cluster"], cache, data_root, c)) for c in folds[f]]
                done.write_text(json.dumps(saved, indent=2))
            rows.extend(saved["rows"])
            continue
        train = [c for c in cases if c not in folds[f]]
        with utils.labels_closed():  # fitting and naming are label-free
            centres = fit_spherical(training_codes(encode, train, cache), k)
            nearest, crop_rows = candidates(encode, centres, train, cache)
            liver_c, spleen_c, z = name_clusters(nearest, crop_rows, cache, model, text)
        fits[f] = dict(train_cases=train, heldout=folds[f], liver_cluster=liver_c, spleen_cluster=spleen_c,
                       liver_z=float(z[liver_c, 0]), spleen_z=float(z[spleen_c, 15]))
        print(f"N1[{head}] fold {f}: liver cluster {liver_c}, spleen cluster {spleen_c}", flush=True)
        fold_rows = [dict(fold=f, **score_case(encode, centres, liver_c, spleen_c, cache, data_root, c)) for c in folds[f]]
        rows.extend(fold_rows)
        np.save(out / f"fold{f}_centres.npy", centres); np.save(out / f"fold{f}_N1_z.npy", z)
        done.write_text(json.dumps(dict(fit=fits[f], rows=fold_rows), indent=2))
    summary = summarize(rows)
    (out / "per_case.json").write_text(json.dumps(rows, indent=2))
    (out / "fits.json").write_text(json.dumps(fits, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
