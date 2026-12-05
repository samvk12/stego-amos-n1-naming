"""Frozen BiomedCLIP feature cache for AMOS cases (no labels are read here).

Per case, for every native axial slice:
  window [-150,250] HU (uint16-quantized) -> intensity body box (x1.1 square)
  -> 448 resize -> BiomedCLIP normalization -> final-block LayerNorm patch
  tokens (CLS dropped) -> per-patch L2 -> 28x28x768 (stored fp16).
Also stored: crop boxes, per-patch body eligibility (raw-HU body mask), and the
windowed uint16 slices (needed for N1 crops). The original Round 16 cache held
every third slice (z = 0, 3, 6, ...); `sampled` marks those slices.
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import backbone, data


def case_paths(cache, case):
    cache = Path(cache)
    return {k: cache / f"{case}_{k}.npy" for k in ("tokens", "body", "window")} | {"meta": cache / f"{case}.json"}


def extract(cases, data_root, cache, batch=8, threads=4):
    torch.set_num_threads(threads)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    for case in cases:
        p = case_paths(cache, case)
        if p["meta"].exists():
            continue
        if model is None:
            model = backbone.load_dense()
        vol, rule = data.load_volume(data_root, case)
        n = len(vol)
        win = np.stack([data.window(s) for s in vol])
        tokens = np.lib.format.open_memmap(p["tokens"].with_suffix(".partial.npy"), mode="w+", dtype=np.float16, shape=(n, 784, 768))
        boxes, body, empty = [], np.zeros((n, 784), bool), []
        for z in range(n):
            box, e = data.body_box(win[z].astype(np.float32) / 65535.)
            boxes.append(box); empty.append(bool(e))
            body[z] = data.body_patches(vol[z], box)
        for start in range(0, n, batch):
            ix = range(start, min(n, start + batch))
            x = torch.stack([data.image_tensor(data.crop_image(win[z].astype(np.float32) / 65535., boxes[z]), 448) for z in ix])
            f = backbone.dense_tokens(model, x)
            tokens[start:start + len(ix)] = f.permute(0, 2, 3, 1).reshape(len(ix), 784, 768).numpy().astype(np.float16)
        tokens.flush(); del tokens
        p["tokens"].with_suffix(".partial.npy").replace(p["tokens"])
        np.save(p["body"], body)
        np.save(p["window"], win)
        meta = dict(case=case, slices=n, shape=list(vol.shape[1:]), rule=rule, boxes=boxes,
                    empty_body=empty, sampled=[z for z in range(n) if z % 3 == 0])
        p["meta"].write_text(json.dumps(meta))
        print(f"features {case}: {n} slices", flush=True)


def load(cache, case):
    p = case_paths(cache, case)
    meta = json.loads(p["meta"].read_text())
    return meta, np.load(p["tokens"], mmap_mode="r"), np.load(p["body"]), np.load(p["window"], mmap_mode="r")


def tensor(tokens, ix):
    """fp16 cache rows -> float32 (B, 768, 28, 28), re-L2-normalized like p1_fresh.batch."""
    x = torch.from_numpy(np.asarray(tokens[ix], np.float32)).reshape(-1, 28, 28, 768).permute(0, 3, 1, 2).contiguous()
    return torch.nn.functional.normalize(x, dim=1)
