"""AMOS CT loading and the original preprocessing, reimplemented without the
original project's caches, seals or hard-coded paths.

Every numerical step is copied from the source noted in its docstring
(Stego-Chaos, branch final-pipeline-n3, commit 44fdf9c3).
"""
import gzip
import io
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .remote_zip import open_remote_zip

AMOS_URL = "https://zenodo.org/api/records/7155725/files/amos22.zip/content"
MEAN = (0.48145466, 0.4578275, 0.40821073)   # src/chaos_preprocessing.py
STD = (0.26862954, 0.26130258, 0.27577711)
CT_WINDOW = (-150.0, 250.0)
LIVER, SPLEEN = 6, 1                           # AMOS label IDs (dataset.json)
N_CLASSES = 16
MAX_ANGLE_DEG = 2.5                            # audit/round13/orientation_contract.json
PKG = Path(__file__).resolve().parent
SPLITS = PKG / "splits"


# ----------------------------------------------------------------- subset
def development_folds():
    """The original 128-case DEV list and its 5 grouped folds (Round 15/16)."""
    dev = (SPLITS / "DEVELOPMENT.txt").read_text().split()
    folds = json.loads((SPLITS / "fold_membership.json").read_text())["folds"]
    return dev, {int(k): sorted(v) for k, v in folds.items()}


def subset_folds(cases_per_fold):
    """First `cases_per_fold` DEV cases (sorted) of every original fold."""
    _, folds = development_folds()
    return {f: ids[:cases_per_fold] for f, ids in folds.items()}


def fetch_cases(cases, root, url=AMOS_URL):
    """Download only the image and label members of `cases` from amos22.zip."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not ((root / "images" / f"{c}.nii.gz").exists()
                                     and (root / "labels" / f"{c}.nii.gz").exists())]
    if not todo:
        return
    z = open_remote_zip(url)
    names = set(z.namelist())
    for c in todo:
        for split in ("Tr", "Va"):
            img, lab = f"amos22/images{split}/{c}.nii.gz", f"amos22/labels{split}/{c}.nii.gz"
            if img in names and lab in names:
                break
        else:
            raise FileNotFoundError(f"{c} not found among labelled AMOS members")
        for member, sub in ((img, "images"), (lab, "labels")):
            dest = root / sub / f"{c}.nii.gz"
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(z.read(member))
            tmp.replace(dest)
        print("fetched", c, flush=True)


# ------------------------------------------------------------ orientation
def affine_rule(affine_ras, shape):
    """Nearest signed permutation to canonical (slice, row, column); no resampling.
    Copied from audit/round13/geometry.py::affine_rule (tolerance inlined)."""
    a = np.asarray(affine_ras, dtype=float)
    lps = np.diag([-1., -1., 1., 1.]) @ a
    mat = lps[:3, :3]
    spacing = np.linalg.norm(mat, axis=0)
    v = mat / spacing
    if not np.allclose(v.T @ v, np.eye(3), rtol=0, atol=.001):
        raise ValueError("Sheared/nonorthogonal affine unsupported; no resampling")
    axes = np.argmax(abs(v), axis=0).tolist()
    if len(set(axes)) != 3:
        raise ValueError("Ambiguous nearest signed axes")
    angles = np.degrees(np.arccos(np.clip(np.max(abs(v), axis=0), 0, 1)))
    if max(angles) > MAX_ANGLE_DEG + 1e-7:
        raise ValueError("Orientation exceeds declared angular tolerance")
    perm = [axes.index(i) for i in [2, 1, 0]]
    flip = [v[[2, 1, 0][j], i] < 0 for j, i in enumerate(perm)]
    return dict(perm=perm, flip=list(map(bool, flip)), shape=list(shape))


def to_canonical(a, rule):
    """Copied from audit/round13/geometry.py::to_canonical."""
    a = np.asarray(a)
    n = a.ndim - 3
    a = a.transpose(list(range(n)) + [n + i for i in rule["perm"]])
    for j, f in enumerate(rule["flip"]):
        if f:
            a = np.flip(a, n + j)
    return np.ascontiguousarray(a)


def _nifti(path):
    raw = gzip.decompress(Path(path).read_bytes())
    img = nib.Nifti1Image.from_bytes(raw)
    s, sc = img.get_sform(coded=True)
    q, qc = img.get_qform(coded=True)
    return img, (s if sc else q if qc else img.affine)


def load_volume(root, case):
    """Canonical HU volume (slices, rows, cols); rows run anterior->posterior,
    columns patient-right->patient-left (image right = patient left)."""
    img, affine = _nifti(Path(root) / "images" / f"{case}.nii.gz")
    rule = affine_rule(affine, img.shape)
    return to_canonical(img.get_fdata(dtype=np.float32), rule), rule


def load_label(root, case, rule):
    img, _ = _nifti(Path(root) / "labels" / f"{case}.nii.gz")
    lab = to_canonical(np.asarray(img.dataobj), rule)
    return np.rint(lab).astype(np.uint8)


# ---------------------------------------------------------- preprocessing
def window(hu):
    """[-150, 250] HU -> [0, 1], quantized to uint16 like the original PNG/cache
    contract (audit/round16/stageA_v2/rerun_v2.py::extract)."""
    low, high = CT_WINDOW
    x = np.clip((np.asarray(hu, np.float32) - low) / (high - low), 0, 1).astype(np.float32)
    return np.rint(x * 65535).astype(np.uint16)


def body_box(im):
    """Copied from audit/final_pipeline_n3/segment_ct.py::body_box."""
    lab, n = ndi.label(im > 0.05, structure=np.ones((3, 3), dtype=int))
    if n:
        counts = np.bincount(lab.ravel()); counts[0] = 0
        body = ndi.binary_fill_holes(lab == counts.argmax()); yy, xx = np.where(body)
        side = int(np.ceil(max(yy.max() - yy.min() + 1, xx.max() - xx.min() + 1) * 1.1))
        y0 = int(np.floor((yy.min() + yy.max() + 1 - side) / 2)); x0 = int(np.floor((xx.min() + xx.max() + 1 - side) / 2))
        return [y0, x0, side], False
    return [0, 0, max(im.shape)], True


def crop_image(im, box):
    """Copied from audit/final_pipeline_n3/segment_ct.py::crop_image."""
    y, x, s = box; h, w = im.shape; out = np.zeros((s, s), np.float32)
    ya, xa, yb, xb = max(0, y), max(0, x), min(h, y + s), min(w, x + s)
    out[ya - y:yb - y, xa - x:xb - x] = im[ya:yb, xa:xb]
    return out


def image_tensor(im, res, mean=MEAN, std=STD):
    """Copied from audit/final_pipeline_n3/segment_ct.py::image_tensor."""
    t = torch.from_numpy(np.array(im, dtype=np.float32)).unsqueeze(0).repeat(3, 1, 1)
    t = TF.resize(t, [res, res], interpolation=InterpolationMode.BILINEAR, antialias=True)
    return TF.normalize(t, mean, std)


def inverse_grid(grid, record, mode="nearest", outside=8):
    """Copied from audit/final_pipeline_n3/segment_ct.py::inverse_grid."""
    y, x, s = record["box"]; h, w = record["shape"]
    t = torch.from_numpy(np.asarray(grid, dtype=np.float32).copy())[None, None]
    kwargs = dict(align_corners=False) if mode == "bilinear" else {}
    crop = F.interpolate(t, size=(s, s), mode=mode, **kwargs)[0, 0].numpy()
    result = np.full((h, w), outside, dtype=np.float32)
    ya, xa, yb, xb = max(0, y), max(0, x), min(h, y + s), min(w, x + s)
    result[ya:yb, xa:xb] = crop[ya - y:yb - y, xa - x:xb - x]
    return result


def largest(mask, structure):
    """Copied from audit/final_pipeline_n3/segment_ct.py::largest."""
    lab, n = ndi.label(mask, structure=structure)
    if not n:
        return mask
    counts = np.bincount(lab.ravel()); counts[0] = 0
    return lab == counts.argmax()


_DISK = (lambda yy, xx: xx * xx + yy * yy <= 25)(*np.mgrid[-5:6, -5:6])


def body_patches(hu, box):
    """Per-patch body eligibility: patch centre inside the raw-HU body mask
    (HU > -500, disk-5 opening, largest component, holes filled).
    Copied from audit/naming/stage_a.py lines 29-38 (as reused by Round 16)."""
    h, w = hu.shape
    body = ndi.binary_fill_holes(largest(ndi.binary_opening(hu > -500, structure=_DISK), np.ones((3, 3), int)))
    y0, x0, side = box
    gy, gx = np.mgrid[:28, :28]
    cy = y0 + (gy.ravel() + .5) * side / 28 - .5
    cx = x0 + (gx.ravel() + .5) * side / 28 - .5
    ix = np.floor(cx + .5).astype(int); iy = np.floor(cy + .5).astype(int)
    inside = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    eligible = inside.copy()
    eligible[inside] = body[iy[inside], ix[inside]]
    return eligible
