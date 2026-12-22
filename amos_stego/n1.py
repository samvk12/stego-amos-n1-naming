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

from . import backbone, data, features, positions, train_rp

HEADS = ("stego", "frozen", "rp-kl", "rp-mse")  # plus 'rp-pos-<alpha>'
CROP_BUDGET = 6400   # crops per fold for N1 naming (200 per cluster at K=32, as the original)
_CROP_CACHE = {}  # (case, z, iy, ix) -> 512-d crop embedding, shared by all arms in a process


def make_encoder(kind, heads_dir, fold):
    """Patch encoder for one fold: encode(tokens, body, slice_ids) -> (len(ids)*784, d) codes.
    '<head>+cpos<lam>' appends lam * (body-normalized x, y - 0.5) to the L2-normalized codes,
    i.e. position enters only the clustering step (the head's training is unchanged)."""
    if "+cpos" in kind:
        base, lam = kind.split("+cpos")
        inner, lam = make_encoder(base, heads_dir, fold), float(lam)
        def encode(tok, body, ix):
            c = normalize(inner(tok, body, ix))
            p = np.concatenate([positions.grid_positions(body[i]) for i in ix]) - 0.5
            return np.concatenate([c, lam * p], axis=1).astype(np.float32)
        return encode
    flat = lambda y: y.permute(0, 2, 3, 1).reshape(-1, y.shape[1]).numpy()
    if kind == "frozen":   # no head: cluster the frozen 768-d BiomedCLIP tokens directly
        return lambda tok, body, ix: flat(features.tensor(tok, ix))
    head = train_rp.load(Path(heads_dir) / f"fold{fold}/final.pt")
    if kind.startswith("rp-pos"):
        def encode(tok, body, ix):
            with torch.no_grad():
                return flat(head.embed(features.tensor(tok, ix), positions.maps(body, ix)[0]))
        return encode
    def encode(tok, body, ix):
        with torch.no_grad():
            return flat(head.embed(features.tensor(tok, ix)))
    return encode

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
        meta, tok, body, _ = features.load(cache, c)
        for z in meta["sampled"]:
            pick = rng.choice(784, 64, replace=False)
            parts.append(encode(tok, body, [z])[pick])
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


def top200(scores, ids, n=200):
    """Copied from p1_cosine_n1.run.top: include ties at the cutoff, sort by global ID."""
    eligible = np.arange(len(ids))
    if len(ids) > n:
        eligible = eligible[scores >= np.partition(scores, -n)[-n]]
    order = np.lexsort((ids[eligible], -scores[eligible]))[:n]
    ix = eligible[order]
    return scores[ix], ids[ix]


def candidates(encode, centres, train_cases, cache):
    k = len(centres); n = max(25, CROP_BUDGET // k); per_cluster = [[] for _ in range(k)]; rows = []
    for c in train_cases:
        meta, tok, body, _ = features.load(cache, c)
        offset = len(rows)
        rows.extend((c, z, meta["boxes"][z]) for z in meta["sampled"])
        x = np.concatenate([encode(tok, body, meta["sampled"][i:i + 16]) for i in range(0, len(meta["sampled"]), 16)])
        visible = np.flatnonzero(body[meta["sampled"]].ravel())
        s = normalize(x[visible]) @ centres.T
        gids = visible + offset * 784
        for j in range(k):
            per_cluster[j].append(top200(s[:, j], gids, n))
    nearest = []
    for j in range(k):
        v, i = zip(*per_cluster[j])
        nearest.append(top200(np.concatenate(v), np.concatenate(i), n)[1])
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


def case_ids(encode, centres, cache, case):
    """Nearest-cosine cluster ID of every patch on every sampled slice (label-free)."""
    meta, tok, body, _ = features.load(cache, case)
    ids = {z: (normalize(encode(tok, body, [z])) @ centres.T).argmax(1) for z in meta["sampled"]}
    return meta, body, ids


def score_ids(meta, body, ids, lab, liver_set, spleen_set, body_mask=True):
    """Case-pooled IoU/Dice for organ cluster sets; outside-body patches -> background if body_mask."""
    h, w = meta["shape"]
    counts = {"liver": [0, 0, 0], "spleen": [0, 0, 0]}
    lset, sset = np.asarray(sorted(liver_set)), np.asarray(sorted(spleen_set))
    for z, g in ids.items():
        g = np.where(body[z], g, -1) if body_mask else g
        native = data.inverse_grid(g.reshape(28, 28), {"box": meta["boxes"][z], "shape": [h, w]}, mode="nearest", outside=-1)
        for organ, cs, label_id in (("liver", lset, data.LIVER), ("spleen", sset, data.SPLEEN)):
            m, y = np.isin(native, cs), lab[z] == label_id
            k = counts[organ]; k[0] += int((m & y).sum()); k[1] += int((m & ~y).sum()); k[2] += int((~m & y).sum())
    row = {}
    for organ, (tp, fp, fn) in counts.items():
        u = tp + fp + fn
        row[f"{organ}_iou"] = tp / u if u else 1.0
        row[f"{organ}_dice"] = 2 * tp / (2 * tp + fp + fn) if u else 1.0
    return row


def score_case(encode, centres, liver_c, spleen_c, cache, data_root, case):
    """Original single-cluster N1 readout (primary) plus the body-masked variant (`_body`)."""
    meta, body, ids = case_ids(encode, centres, cache, case)
    lab = data.load_label(data_root, case, meta["rule"])
    row = dict(case=case)
    row.update(score_ids(meta, body, ids, lab, {liver_c}, {spleen_c}, body_mask=False))
    row.update({f"{k}_body": v for k, v in score_ids(meta, body, ids, lab, {liver_c}, {spleen_c}, body_mask=True).items()})
    return row


def organ_sets(z, tau):
    """Text-prompt naming of several clusters per organ (label-free).
    Each cluster leans to liver (prompt 0) or spleen (prompt 15), whichever z-score is higher;
    it joins that organ if the z-score >= tau. Liver and spleen never share a cluster, and
    each organ always keeps at least its best remaining cluster. tau = inf -> one cluster each."""
    zl, zs = z[:, 0], z[:, 15]
    lean_liver = zl >= zs
    liver = {int(c) for c in np.flatnonzero(lean_liver & (zl >= tau))}
    spleen = {int(c) for c in np.flatnonzero(~lean_liver & (zs >= tau))}
    if not liver:
        liver = {int(next(c for c in np.argsort(-zl) if c not in spleen))}
    if not spleen:
        spleen = {int(next(c for c in np.argsort(-zs) if c not in liver))}
    return liver, spleen


def summarize(rows):
    """Mean over cases of case-pooled IoU/Dice (percent); mIoU/mean Dice average liver and spleen."""
    m = lambda key: 100 * float(np.nanmean([r[key] for r in rows]))
    s = dict(cases=len(rows), liver_iou=m("liver_iou"), liver_dice=m("liver_dice"),
             spleen_iou=m("spleen_iou"), spleen_dice=m("spleen_dice"))
    s["miou_liver_spleen"] = (s["liver_iou"] + s["spleen_iou"]) / 2
    s["mean_dice_liver_spleen"] = (s["liver_dice"] + s["spleen_dice"]) / 2
    if "liver_bf1" in rows[0]:
        s["liver_bf1"], s["spleen_bf1"] = m("liver_bf1"), m("spleen_bf1")
        s["mean_bf1"] = (s["liver_bf1"] + s["spleen_bf1"]) / 2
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


TAUS = (float("inf"), 2.5, 2.0, 1.5, 1.0, 0.5)


def run_calibrated(all_folds, n_eval, data_root, cache, heads_dir, out, k=32, head="stego", taus=TAUS):
    """N1 with multi-cluster naming. In fold f, the first n_eval cases are scored, the rest are
    calibration cases used ONLY to choose the naming threshold tau. Training (head, centres,
    naming crops) uses every case outside fold f, without labels. Body mask always on."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cases = [c for f in sorted(all_folds) for c in all_folds[f]]
    model = text = None
    records = []
    for f in sorted(all_folds):
        done = out / f"fold{f}.json"
        if done.exists():
            records.extend(json.loads(done.read_text())["rows"]); continue
        if model is None:
            model = backbone.load_standard()
            text = backbone.text_embeddings(model, PROMPTS["liver_prompts"] + [PROMPTS["spleen_prompt_override"]]).numpy()
        encode = make_encoder(head, heads_dir, f)
        train = [c for c in cases if c not in all_folds[f]]
        with utils.labels_closed():
            centres = fit_spherical(training_codes(encode, train, cache), k)
            nearest, crop_rows = candidates(encode, centres, train, cache)
            _, _, z = name_clusters(nearest, crop_rows, cache, model, text)
            per_case = {c: case_ids(encode, centres, cache, c) for c in all_folds[f]}
        rows = []
        for i, c in enumerate(all_folds[f]):
            meta, body, ids = per_case[c]
            lab = data.load_label(data_root, c, meta["rule"])
            for tau in taus:
                ls, ss = organ_sets(z, tau)
                rows.append(dict(case=c, fold=f, role="eval" if i < n_eval else "calib", tau=tau,
                                 liver_clusters=sorted(ls), spleen_clusters=sorted(ss),
                                 **score_ids(meta, body, ids, lab, ls, ss)))
        np.save(out / f"fold{f}_centres.npy", centres); np.save(out / f"fold{f}_N1_z.npy", z)
        done.write_text(json.dumps(dict(rows=rows), indent=2))
        print(f"N1[{head}, K={k}] fold {f} done", flush=True)
        records.extend(rows)
    calib = lambda t: np.mean([(r["liver_iou"] + r["spleen_iou"]) / 2 for r in records if r["role"] == "calib" and r["tau"] == t])
    tau = max(taus, key=lambda t: (calib(t), -t if np.isfinite(t) else -99))
    pick = lambda t: [r for r in records if r["role"] == "eval" and r["tau"] == t]
    result = dict(head=head, k=k, chosen_tau=tau, calib_miou_by_tau={str(t): 100 * calib(t) for t in taus},
                  eval=summarize(pick(tau)), eval_single_cluster=summarize(pick(float("inf"))))
    (out / "per_case.json").write_text(json.dumps(records, indent=2))
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    return result


def organ_sets_split(z, tau_liver, tau_spleen):
    """organ_sets with a separate threshold per organ (same lean rule, never shared)."""
    zl, zs = z[:, 0], z[:, 15]
    lean_liver = zl >= zs
    liver = {int(c) for c in np.flatnonzero(lean_liver & (zl >= tau_liver))}
    spleen = {int(c) for c in np.flatnonzero(~lean_liver & (zs >= tau_spleen))}
    if not liver:
        liver = {int(next(c for c in np.argsort(-zl) if c not in spleen))}
    if not spleen:
        spleen = {int(next(c for c in np.argsort(-zs) if c not in liver))}
    return liver, spleen


def rescore_per_organ(all_folds, n_eval, data_root, cache, heads_dir, out, head, taus=TAUS):
    """Per-organ naming thresholds chosen on CALIBRATION cases only (liver tau by calibration
    liver IoU, spleen tau by calibration spleen IoU), reusing the saved centres and N1 z-scores
    of run_calibrated. Evaluation cases are scored once with the chosen pair."""
    out = Path(out)
    rows = []
    for f in sorted(all_folds):
        encode = make_encoder(head, heads_dir, f)
        centres, z = np.load(out / f"fold{f}_centres.npy"), np.load(out / f"fold{f}_N1_z.npy")
        for i, c in enumerate(all_folds[f]):
            meta, body, ids = case_ids(encode, centres, cache, c)
            lab = data.load_label(data_root, c, meta["rule"])
            for tl in taus:
                for ts in taus:
                    ls, ss = organ_sets_split(z, tl, ts)
                    rows.append(dict(case=c, fold=f, role="eval" if i < n_eval else "calib", tau_liver=tl, tau_spleen=ts,
                                     **score_ids(meta, body, ids, lab, ls, ss)))
    def calib(organ, key, t):
        return np.mean([r[f"{organ}_iou"] for r in rows if r["role"] == "calib" and r[key] == t])
    order = lambda t: -t if np.isfinite(t) else -99
    tl = max(taus, key=lambda t: (calib("liver", "tau_liver", t), order(t)))
    ts = max(taus, key=lambda t: (calib("spleen", "tau_spleen", t), order(t)))
    chosen = [r for r in rows if r["role"] == "eval" and r["tau_liver"] == tl and r["tau_spleen"] == ts]
    result = dict(head=head, chosen_tau_liver=tl, chosen_tau_spleen=ts, eval=summarize(chosen))
    (out / "per_case_per_organ.json").write_text(json.dumps(rows, indent=2))
    (out / "summary_per_organ.json").write_text(json.dumps(result, indent=2))
    return result
