# stego-amos-n1-naming

Annotation-free liver and spleen segmentation on AMOS CT:

**frozen BiomedCLIP → relation-preserving distillation head → position-aware K-means → text-prompt cluster naming → refinement**

- **No labels, no pseudo-labels.** Masks are built without annotations. BiomedCLIP's text prompts are used only to decide which clusters are liver and which are spleen.
- **Where labels are used:** only to choose settings on held-out calibration cases, and to score the evaluation cases.
- **Origin:** this started as a runnable, AMOS-only reimplementation of the N1 pipeline from the Stego-Chaos project (`audit/p1_cosine_n1`). It runs from a fresh clone on CPU and downloads only what it needs.

## Headline result

20 AMOS evaluation cases (4 per original fold, never used for tuning; 5-fold out-of-fold; every third slice; IoU and Dice pooled per case). mIoU and mean Dice average liver and spleen.

| Liver IoU / Dice | Spleen IoU / Dice | **mIoU** | **mean Dice** |
|---:|---:|---:|---:|
| 61.13 / 74.78 | 50.95 / 65.79 | **56.04** | **70.29** |

For comparison, the starting point (the original N1 design with a STEGO head, K=32 and one cluster per organ) scored mIoU 29.88 / mean Dice 39.99 on 10 of these cases.

![Final pipeline examples](results/figures/final_pipeline_examples.png)

Columns: raw CT, ground truth, prediction, and the K=128 cluster map with the text-named clusters outlined. Rows 1–3 are typical and good cases. Row 4 (fold 4) is a failure case, discussed under [Known gaps](#known-gaps).

## Quick start

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/bin/pip install -r requirements.txt
```

Reproduce the headline result (25 cases: 5 per fold, of which 4 are scored and 1 is used for calibration):

```bash
.venv/bin/python -m amos_stego.final --work work25
```

Draw the figure:

```bash
.venv/bin/python -m amos_stego.visualize_final --work work25 --case amos_0038:78 --case amos_0009:36 --case amos_0006:78 --case amos_0051:78
```

**What the run does:**
- **Picks a subset:** the first `--cases-per-fold` cases of each of the original 5 AMOS development folds (`amos_stego/splits/`).
- **Downloads only those cases:** image and label members are extracted from the public `amos22.zip` on Zenodo (record 7155725, CC-BY-4.0) through HTTP range requests, about 20–30 MB per case.
- **Downloads BiomedCLIP once** from the Hugging Face hub (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`).
- **Writes everything under `--work`**, and every step resumes if interrupted.
- **Cost:** on 4 CPU cores, roughly half a day from scratch, mostly feature extraction (about 0.7 s per slice, 4× that for the 56×56 grid) and N1 crop embedding (6,400 crops per fold).

## Pipeline

1. **Preprocessing** (copied from the original code):
   - Orientation: canonical axial orientation from the NIfTI affine, with no resampling. Image right is the patient's left.
   - Intensity: HU window [-150, 250], quantized to uint16.
   - Crop: an intensity body box (×1.1 square), resized to 448, with BiomedCLIP normalization.
2. **Frozen features:** BiomedCLIP ViT-B/16 final-block LayerNorm patch tokens, L2-normalized, giving 28×28×768 (`features.py`).
3. **Distillation head, RP-MSE** (`train_rp.py`): STEGO's head architecture (768→70 linear plus 768→768→70 nonlinear branch, Dropout2d 0.1), trained per fold with no labels.
   - **Loss:** the head's cosine similarities between patches must match frozen BiomedCLIP's (relation-preserving distillation). Relations cover 128 body patches per slice, across all 16 slices of a batch, within and across images.
   - **Budget, same as STEGO P1:** 500 updates, batch 16, Adam 5e-4, seed 0.
   - **Input:** BiomedCLIP features only; the head doesn't see position.
4. **Position-aware clustering** (`n1.py`): spherical K-means, **K=128**, on `[normalized head code, λ·(body-normalized x, y) − 0.5]` with λ=1. The coordinates are generic, computed from the body outline (`positions.py`), not from labels or organ rules.
5. **Text-prompt naming of several clusters per organ** (`n1.py`, N1 rule):
   - **Crops:** for each cluster, the training-case body patches closest to its centre (6,400 crops per fold) are cropped and embedded with BiomedCLIP's image encoder.
   - **Scoring:** the embeddings are compared with 16 fixed prompts (`splits/prompt_contract.json`) and z-scored across clusters.
   - **Assignment:** each cluster leans to liver or spleen, whichever z-score is higher, and joins that organ if its z-score passes τ. Thresholds are per organ: liver 1.5, spleen 2.5.
   - **Constraints:** liver and spleen never share a cluster, and patches outside the body are background.
6. **Refinement** (`refine.py`, label-free, fixed in advance):
   - **56×56 grid:** four 448 crops shifted by half a patch are interleaved into a 56×56 token grid. Heads, centres and names are reused unchanged.
   - **Guided-filter rendering:** organ masks are smoothed with the CT slice as guide (box 17 px, ε 0.01, threshold 0.5).
   - **Cleanup:** per-slice hole filling, then the largest 3D connected component per organ.

Labels are blocked (`src2.utils.labels_closed()`) during feature extraction, head training, clustering and naming.

## How the settings were chosen

All choices used only the 5 calibration cases (case 5 of each fold). The 20 evaluation cases were scored once.

**Stage 1, encoder at K=32.** Ranked by the calibration cluster ceiling: the mean liver/spleen IoU of the best possible cluster set, using labels diagnostically (`select.py`).

| Encoder | Ceiling |
|---|---:|
| frozen BiomedCLIP | 34.0 |
| RP-MSE | 33.9 |
| frozen + position at clustering, λ = 0.5 / 1 / 2 | 34.6 / **38.1** / 27.2 |
| RP-MSE + position at clustering, λ = 0.5 / 1 / 2 | 34.2 / **37.9** / 27.0 |
| position inside the head's distillation target (`rp-pos`, α = 0 / 0.25 / 0.5 / 0.75) | 33.8 / 28.2 / 11.5 / 12.0 |

Position helps only when added at the clustering step. Inside the distillation target, it breaks the codes into spatial blocks.

**Ceiling by K** (calibration):

| Encoder | K=32 | K=64 | K=128 | K=256 |
|---|---:|---:|---:|---:|
| frozen + position (λ=1) | 38.1 | 46.0 | 54.7 | 60.2 |
| **RP-MSE + position (λ=1)** | 37.9 | 44.2 | **56.5** | **61.3** |

**Stage 2, K.** With real N1 naming on calibration cases, K=128 beat K=256 (47.7 vs 40.7 mIoU). At K=256 each cluster gets only 25 crops, and text naming becomes unreliable.

**Per-organ thresholds:** τ liver = 1.5 and τ spleen = 2.5, each chosen by its own organ's IoU on the calibration cases.

**Refinement:** the full refinement scored best on calibration cases too (53.1, against 47.7–51.3 for the partial variants).

## Results step by step (20 evaluation cases)

| Step | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice |
|---|---:|---:|---:|---:|
| RP-MSE + position, K=128, shared τ | 55.36 / 70.01 | 33.37 / 48.44 | 44.36 | 59.22 |
| + per-organ τ | 56.35 / 71.19 | 43.88 / 59.58 | 50.11 | 65.38 |
| + guided rendering | 59.62 / 73.76 | 48.53 / 63.80 | 54.08 | 68.78 |
| + 3D cleanup | 59.90 / 73.86 | 48.94 / 64.16 | 54.42 | 69.01 |
| **+ 56×56 fine grid (final)** | **61.13 / 74.78** | **50.95 / 65.79** | **56.04** | **70.29** |

Detailed outputs are in `results/pos_calibrated/`:
- selection tables and cluster ceilings
- the N1 z-scores for each fold
- per-stage summaries and per-case scores

## Experiment: boundary-aware distillation head

**Idea:** the head should learn that two neighbouring patches belong to different clusters when there is evidence of an anatomical boundary between them, without labels.

**Boundary evidence** (`boundary.py`, label-free): for each pair of 8-connected neighbouring body patches, the evidence is (edge strength along the segment joining the patch centres, normalized per slice) × (difference in the patches' mean intensity, full evidence at ≈40 HU). Requiring both stops vessels inside an organ from counting as a boundary.

Checked on calibration cases only:

| Pair type | Median evidence |
|---|---:|
| inside the liver | 0.008 |
| across the liver's edge | 0.45 (AUC 0.93 against liver-internal pairs) |
| across the spleen's edge | 0.60 |

The evidence is weak where liver and spleen touch, since their intensities are similar. Numbers are in `results/boundary_aware/boundary_evidence_check.json`.

**Head** (`train_rp.py`, `rp-bd-<β>`):
- **Loss:** RP-MSE relational distillation plus a neighbour term. For adjacent patch pairs, the target similarity is BiomedCLIP's cosine minus β × evidence, so neighbours across an edge are pushed apart and same-tissue neighbours stay together.
- **Neighbour pairs:** 64 per slice, half uniform and half weighted by evidence.
- **Everything else** (architecture, budget, seeds) matches RP-MSE. No labels or pseudo-labels.

**Choosing β** (calibration cases, K=128 with position; best possible cluster set, mean of liver and spleen):

| Head | Best single liver cluster | Liver set | Spleen set | Mean |
|---|---:|---:|---:|---:|
| RP-MSE | 44.6 | 67.4 | 45.6 | **56.5** |
| rp-bd β=0.25 | 41.9 | 67.6 | 41.2 | 54.4 |
| rp-bd β=0.5 | 48.8 | 67.3 | 40.6 | 53.9 |
| rp-bd β=1.0 | 53.3 | 64.6 | 39.0 | 51.8 |

The best single liver cluster rises with β, so the liver becomes more coherent. But the spleen ceiling falls, and none beats RP-MSE. β=0.25, the best on calibration, went through the full pipeline.

**Full pipeline on the 20 evaluation cases** (identical naming, per-organ thresholds, 56×56 grid and refinement; boundary F1 at a 2-pixel tolerance):

| Head | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice | Boundary F1 (liver / spleen) |
|---|---:|---:|---:|---:|---:|
| **RP-MSE (current)** | 61.13 / 74.78 | 50.95 / 65.79 | **56.04** | **70.29** | 24.06 (17.0 / 31.1) |
| Boundary-aware, β=0.25 | 57.82 / 71.48 | 48.78 / 63.58 | 53.30 | 67.53 | **25.04** (19.4 / 30.7) |
| Frozen BiomedCLIP, no head | 63.17 / 76.77 | 46.48 / 61.87 | 54.83 | 69.32 | 23.09 (16.8 / 29.4) |

Case by case against RP-MSE (bootstrap over the 20 cases):
- **Boundary-aware:** −2.74 mIoU (95% CI −8.71 to +2.95), better on 9/20 cases.
- **Frozen:** −1.22 mIoU (95% CI −3.54 to +1.04), better on 9/20 cases.

**Conclusions:**
- **The boundary term doesn't improve overlap.** It gives slightly better liver edges (boundary F1 +2.4 on liver), but lower IoU, mainly because the spleen gets worse. Pushing apart neighbours with intensity edges also separates organ interiors from their own bright rims and vessels, which fragments small organs.
- **The head itself adds little over frozen features:** +1.2 mIoU and +1.0 Dice, inside the noise of 20 cases. Frozen features give the best liver; the RP-MSE head gives the better spleen.
- **Boundary F1 is low for every arm (23–25).** The edges are the 56×56 grid's boundaries refined by a guided filter, still several pixels from the true contour. Edge accuracy remains a gap.

Reproduce:

```bash
python -m amos_stego.final --work work25 --base rp-bd-0.25
```

```bash
python -m amos_stego.final --work work25 --base frozen
```

Outputs are in `results/boundary_aware/`.

## Audit: does the head lose BiomedCLIP's information?

**Question:** does the segmentation head make neighbouring patches similar when BiomedCLIP's own embeddings tell them apart (lost information)?

**Method** (`audit.py`): compare BiomedCLIP's cosine with the head's cosine for every pair of neighbouring body patches on the 5 calibration cases. The edge diagnostics use calibration labels only.

| | Frozen BiomedCLIP | RP-MSE head | Boundary-aware head (β=0.25) |
|---|---:|---:|---:|
| Correlation of head vs BiomedCLIP similarity, neighbour pairs | 1.000 | 0.990 | 0.918 |
| Correlation, random pairs | 1.000 | 0.995 | 0.940 |
| Lost distinctions (BiomedCLIP's most-separated pairs that the head ranks as similar) | 0% | 0% | 0% |
| Liver / spleen edge AUC from similarity | 0.843 / 0.752 | 0.837 / 0.740 | 0.881 / 0.813 |
| Liver / spleen edge AUC from CT intensity evidence | 0.929 / 0.912 | | |
| Liver-edge pairs split into different clusters | 67.8% | 68.7% | 78.2% |
| Spleen-internal pairs kept in the same cluster | 63.0% | 62.9% | 58.7% |

**Findings:**
- **The RP-MSE head doesn't lose BiomedCLIP's local distinctions.** It keeps them at r = 0.99 with no lost distinctions. (The original STEGO head did lose information: r = 0.71.)
- **The limit is the backbone.** BiomedCLIP's patch features separate organ edges less well than raw CT intensity, so no head trained only to preserve them can recover that.
- **The boundary-aware head trades one gain for a loss.** It splits more liver edges correctly, but also breaks up the spleen's interior, which matches its lower spleen score.

**A local feature-relation preservation head was implemented but not evaluated** (`rp-fp-<μ>` in `train_rp.py`). It adds to RP-MSE a neighbour-pair term matching BiomedCLIP's cosine, samples half the pairs by BiomedCLIP dissimilarity, and penalises collapse extra. Given the audit, training was stopped after 3 of 5 folds (relation r 0.993–0.994, the same as RP-MSE), and no segmentation result was produced. Numbers are in `results/feature_preservation/audit.json`.

## Experiment: neighbourhood-aware cluster assignment

**Idea:** instead of assigning each patch to its nearest K-means centre independently, use its neighbours. The RP-MSE head, the fold's K=128 centres and the text-assigned names stay unchanged; only the assignment step changes (`neighbourhood.py`). All methods are label-free, and CT intensity is used as an edge guide because the information-loss audit showed it separates organ edges better than BiomedCLIP features.

| Family | Method |
|---|---|
| Edge-preserving smoothing | each patch's code is averaged over a 5×5 window, weighted by distance, code similarity and CT-intensity similarity, then assigned |
| **Contrast-sensitive MRF** | Potts energy: cost of each cluster (1 − cosine), plus γ × a penalty for disagreeing with neighbours. The penalty is weighted by exp(−ΔI²/2σ²), so labels may change at intensity edges. Neighbours are the 8 in-plane cells, plus the same cell on the adjacent scored slices (3D, weight w3d). Solved by ICM from the K-means labels. |
| CT superpixels | SLIC regions of the CT slice inside the body; each region takes the cluster with the highest average score |

**Selection, on calibration cases only:** a first grid of 22 settings (the K-means baseline, 4 smoothing, 12 MRF and 6 superpixel settings; `results/neighbourhood/neighbourhood_calibration.json`), then a second, stronger MRF grid, because the first grid's best MRF sat at its edge. Final MRF: γ=0.8, w3d=4.0, calibration mIoU 57.44 against 53.11 for K-means. At w3d=4.0, the score is flat across γ = 0.4–1.6 (57.3–57.4), but w3d is still the grid's largest value.

**Results on the 20 evaluation cases** (same pipeline otherwise: guided rendering on the 56×56 grid plus 3D cleanup; the CI is a paired bootstrap over cases):

| Assignment | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice | Boundary F1 (liver / spleen) | Δ mIoU vs K-means [95% CI] | Cases better |
|---|---:|---:|---:|---:|---:|---:|---:|
| K-means (`main`) | 61.13 / 74.78 | 50.95 / 65.79 | 56.04 | 70.29 | 24.06 (17.0 / 31.1) | — | — |
| Edge-preserving smoothing | 61.66 / 75.17 | 50.87 / 65.69 | 56.26 | 70.43 | 26.41 (19.5 / 33.4) | +0.22 [−0.16, +0.61] | 10/20 |
| CT superpixels | 59.30 / 73.35 | 48.64 / 63.73 | 53.97 | 68.54 | 28.04 (23.5 / 32.6) | −2.07 [−2.84, −1.27] | 3/20 |
| MRF, γ 0.4, w3d 1.0 (first grid) | 64.22 / 77.10 | 51.41 / 66.25 | 57.81 | 71.68 | 29.37 (29.2 / 29.6) | +1.77 [+0.85, +2.64] | 17/20 |
| **MRF, γ 0.8, w3d 4.0 (final)** | **64.87 / 77.58** | **53.07 / 67.69** | **58.97** | **72.64** | **31.14** | **+2.93 [+2.25, +3.62]** | **20/20** |

**Conclusions:**
- **The 3D contrast-sensitive MRF is the first change whose gain is clearly beyond noise.** It improves all 20 evaluation cases, mostly on the liver (+3.7 IoU; liver boundary F1 17 → 29), and also the spleen (+2.1).
- **The 3D links matter most.** Agreement with the same position on adjacent slices removes cluster flicker inside organs, which was fragmenting the liver.
- **Superpixels hurt.** Single-intensity regions merge organs with neighbouring tissue of similar density.

Reproduce, after `python -m amos_stego.final --work work25` has produced the baseline:

```bash
python -m amos_stego.neighbourhood
```

```bash
python -m amos_stego.neighbourhood --extend-mrf
```

Outputs are in `results/neighbourhood/`.

## Known gaps

- **Fold 4 fails on liver** (30–44 liver IoU on all four evaluation cases with K-means assignment, and 22 on its calibration case).
  - **Not a scan-type problem.** Aorta HU shows three of the four are non-contrast scans, but non-contrast cases in other folds score 69–78 liver IoU, and fold 4's contrast-enhanced amos_0059 also fails.
  - **A fold-level model problem.** Fold 4's clusters have the lowest liver ceiling of any fold (54.8 on calibration, against 66–74), and text naming then picks only a small posterior part of the liver.
- **Parts of the liver are missed.** The left lobe and the front of the liver often fall into clusters that text naming doesn't select. The largest-component cleanup can also drop a separately connected lobe.
- **The clusters cap accuracy.** At K=128, the best possible cluster choice on calibration cases is about 56, and the final calibration score (53.1) is close to it. Further gains need better clusters, not only better naming.
- **The distillation head adds little over frozen features so far.** The cluster ceilings differ by about 1–2 points in either direction (table above). Running frozen + position through the full final pipeline is the outstanding ablation.
- **Evidence limits:**
  - Per-organ thresholds were proposed after seeing stage-2 evaluation numbers (their values were still chosen on calibration cases).
  - It's one seed, 20 evaluation cases from the AMOS development set, every third slice, and the locked AMOS test set hasn't been used.

## Earlier experiments

### Starting point: N1 with a STEGO head (10 cases, 2 per fold)

frozen BiomedCLIP → STEGO P1 head (`train_p1.py`, `src2/` reused unchanged; STEGO correspondence loss) → spherical K-means, K=32 → N1 naming with one cluster per organ → nearest-neighbour rendering.

| Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice |
|---:|---:|---:|---:|
| 53.52 / 68.53 | 6.24 / 11.45 | 29.88 | 39.99 |

In 4 of 5 folds, liver and spleen got the same cluster. In 4 of 10 cases, the "spleen" cluster was mostly outside the body. Per-case values are in `results/n1/`; figure: `results/figures/n1_examples.png`.

```bash
python -m amos_stego.run --cases-per-fold 2 --head stego
```

### Relation-preserving head instead of STEGO's loss (10 cases)

Same features, folds, seeds, training budget, K=32 and N1 naming; only the head's loss changes. STEGO's loss turns each frozen-feature relationship into a thresholded attract/repel signal. RP-KL and RP-MSE preserve the relationships: KL on per-patch similarity distributions, MSE on the cosine matrix.

| Arm | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice | relation r | spleen probe |
|---|---:|---:|---:|---:|---:|---:|
| Frozen (no head) | 48.52 / 63.81 | 8.22 / 14.43 | 28.37 | 39.12 | 1.000 | 57.6 |
| STEGO P1 | 53.52 / 68.53 | 6.24 / 11.45 | 29.88 | 39.99 | 0.709 | 27.4 |
| RP-KL | 50.63 / 66.76 | 7.78 / 13.78 | 29.21 | 40.27 | 0.995 | 43.1 |
| RP-MSE | 52.38 / 68.40 | 8.08 / 14.55 | 30.23 | 41.47 | 0.991 | 39.9 |

- **Relation r:** correlation between the frozen and head similarities.
- **Spleen probe:** linear-probe IoU, a diagnostic only, showing how much spleen information the codes carry.

The relation-preserving heads keep the frozen relationships (r ≈ 0.99) and far more spleen information than STEGO. But at K=32 no cluster isolated the spleen in any arm, so final scores stayed within noise. That pointed to the changes above: position at clustering, more clusters, and several clusters per organ. Full tables are in `results/comparison.md` and `results/diagnostics_arms.json`.

```bash
python -m amos_stego.run --cases-per-fold 2 --head stego frozen rp-kl rp-mse
```

```bash
python -m amos_stego.diagnose
```

```bash
python -m amos_stego.compare
```

## Differences from the original N1 run (Stego-Chaos)

- **AMOS only:** heads and centres are trained or fitted on each AMOS training fold, not on CHAOS.
- **Subset of development cases:** subset scores are noisy.
- **Original audit machinery removed:** no sealed manifests or hash gates, hard-coded paths, macOS-only checks or Apple MPS.
- **Thread-count sensitivity:** results are deterministic for a given CPU thread count; changing it can renumber clusters.

## Licenses

- **STEGO:** MIT, Mark Hamilton (`THIRD_PARTY_LICENSES/STEGO_MIT_LICENSE`).
- **AMOS:** CC-BY-4.0.
- **BiomedCLIP:** see its Hugging Face model card.
