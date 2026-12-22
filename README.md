# stego-amos-n1-naming

Annotation-free liver and spleen segmentation on AMOS CT:

**frozen BiomedCLIP → relation-preserving distillation head → position-aware K-means → text-prompt cluster naming → neighbourhood-aware (3D MRF) cluster assignment → refinement**

- **No labels, no pseudo-labels.** Masks are built without annotations. BiomedCLIP's text prompts are used only to decide which clusters are liver and which are spleen.
- **Where labels are used:** only to choose settings on held-out calibration cases, and to score the evaluation cases.
- **Origin:** this started as a runnable, AMOS-only reimplementation of the N1 pipeline from the Stego-Chaos project (`audit/p1_cosine_n1`). It runs from a fresh clone on CPU and downloads only what it needs.

## Headline result

20 AMOS evaluation cases (4 per original fold, never used for tuning; 5-fold out-of-fold; every third slice; IoU and Dice pooled per case). mIoU and mean Dice average liver and spleen.

| Cluster assignment | Liver IoU / Dice | Spleen IoU / Dice | **mIoU** | **mean Dice** | Boundary F1 |
|---|---:|---:|---:|---:|---:|
| **3D contrast-sensitive MRF (final)** | **64.87 / 77.58** | **53.07 / 67.69** | **58.97** | **72.64** | **31.14** |
| nearest-centre K-means (previous final) | 61.13 / 74.78 | 50.95 / 65.79 | 56.04 | 70.29 | 24.06 |

The MRF improves every one of the 20 evaluation cases: +2.93 mIoU, 95% CI +2.25 to +3.62 (paired bootstrap over cases). Boundary F1 counts predicted and true organ edges as matched within 2 pixels.

For comparison, the starting point (the original N1 design with a STEGO head, K=32 and one cluster per organ) scored mIoU 29.88 / mean Dice 39.99 on 10 of these cases.

![Final pipeline examples](results/figures/mrf_pipeline_examples.png)

Columns: raw CT, ground truth, the K-means assignment, the 3D MRF assignment, and the MRF cluster map with the text-named clusters outlined. Rows 1–3 are good and typical cases. Row 4 (fold 4) is a failure case, discussed under [Known gaps](#known-gaps). The figure regenerates each case and checks it against the saved per-case IoU before plotting.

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
.venv/bin/python -m amos_stego.visualize_mrf --work work25 --case amos_0040 --case amos_0018 --case amos_0087 --case amos_0051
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
6. **56×56 grid** (`refine.py`): four 448 crops shifted by half a patch are interleaved into a 56×56 token grid. Heads, centres and names are reused unchanged.
7. **Neighbourhood-aware cluster assignment** (`neighbourhood.py`, label-free): instead of assigning each cell to its nearest centre independently, a contrast-sensitive Potts MRF is solved by ICM, starting from the K-means labels.
   - **Energy:** Σ(1 − cosine to the chosen centre) + γ·Σ w_ij·[labels differ].
   - **Neighbour weights:** w_ij = exp(−ΔI²/2σ²), with I the cell's mean windowed CT intensity and σ 0.05, so labels may change where the intensity changes.
   - **Neighbours:** the 8 in-plane cells, plus the same cell on the adjacent scored slices with weight w3d (3D).
   - **Settings:** γ = 0.8, w3d = 4.0.
8. **Refinement** (`refine.py`, label-free, fixed in advance):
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

**Cluster assignment.** Three label-free neighbourhood methods replaced the nearest-centre assignment, with heads, centres and names unchanged:
- **Edge-preserving smoothing:** codes averaged over a 5×5 window, weighted by code and CT-intensity similarity.
- **The contrast-sensitive MRF** (step 7).
- **CT SLIC superpixels:** each region takes its best average cluster.

A first grid of 22 settings on the calibration cases gave K-means 53.11, smoothing 54.19, MRF 55.82 (γ 0.4, w3d 1.0) and superpixels 51.69. The best MRF sat at the grid's edge, so a second, stronger MRF grid was run, also on calibration cases. It chose γ 0.8, w3d 4.0 (57.44); at w3d 4.0 the score is flat across γ 0.4–1.6 (57.3–57.4). The decision to run the second grid was made after seeing the first grid's evaluation result, but its values were chosen on calibration cases only.

| Assignment (20 evaluation cases) | mIoU | mean Dice | Boundary F1 | Δ mIoU vs K-means [95% CI] | Cases better |
|---|---:|---:|---:|---:|---:|
| K-means | 56.04 | 70.29 | 24.06 | — | — |
| Edge-preserving smoothing | 56.26 | 70.43 | 26.41 | +0.22 [−0.16, +0.61] | 10/20 |
| CT superpixels | 53.97 | 68.54 | 28.04 | −2.07 [−2.84, −1.27] | 3/20 |
| MRF, γ 0.4, w3d 1.0 (first grid) | 57.81 | 71.68 | 29.37 | +1.77 [+0.85, +2.64] | 17/20 |
| **MRF, γ 0.8, w3d 4.0 (final)** | **58.97** | **72.64** | **31.14** | **+2.93 [+2.25, +3.62]** | **20/20** |

The gain is mostly on the liver (+3.7 IoU; liver boundary F1 17 → 29): agreement with adjacent slices removes cluster flicker that fragmented the liver. Superpixels hurt because regions of similar intensity merge organs with neighbouring tissue. All tables are in `results/neighbourhood/`.

## Results step by step (20 evaluation cases)

| Step | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice |
|---|---:|---:|---:|---:|
| RP-MSE + position, K=128, shared τ | 55.36 / 70.01 | 33.37 / 48.44 | 44.36 | 59.22 |
| + per-organ τ | 56.35 / 71.19 | 43.88 / 59.58 | 50.11 | 65.38 |
| + guided rendering | 59.62 / 73.76 | 48.53 / 63.80 | 54.08 | 68.78 |
| + 3D cleanup | 59.90 / 73.86 | 48.94 / 64.16 | 54.42 | 69.01 |
| + 56×56 fine grid | 61.13 / 74.78 | 50.95 / 65.79 | 56.04 | 70.29 |
| **+ 3D MRF cluster assignment (final)** | **64.87 / 77.58** | **53.07 / 67.69** | **58.97** | **72.64** |

Detailed outputs are in `results/pos_calibrated/`:
- selection tables and cluster ceilings
- the N1 z-scores for each fold
- per-stage summaries and per-case scores

## Known gaps

- **Fold 4 fails on liver** (32–47 liver IoU on all four evaluation cases, even with the MRF).
  - **Not a scan-type problem.** Aorta HU shows three of the four are non-contrast scans, but non-contrast cases in other folds score 69–78 liver IoU, and fold 4's contrast-enhanced amos_0059 also fails.
  - **A fold-level model problem.** Fold 4's clusters have the lowest liver ceiling of any fold (54.8 on calibration, against 66–74), and text naming then picks only a small posterior part of the liver.
- **Parts of the liver are missed.** The left lobe and the front of the liver often fall into clusters that text naming doesn't select. The largest-component cleanup can also drop a separately connected lobe.
- **Cluster quality and naming still limit accuracy.** At K=128, the best possible cluster choice on calibration cases is 56.5, measured with plain K-means assignment on the 28×28 grid. The final pipeline now scores 57.44 on calibration, above that ceiling, because the finer grid, the MRF and the refinement go beyond the per-patch clusters the ceiling measures. The remaining misses are mostly naming: front and left-lobe liver clusters exist but aren't named liver.
- **The distillation head adds little over frozen features.** The cluster ceilings differ by about 1–2 points in either direction (table above). Frozen + position through the full K-means pipeline scored 54.83 mIoU against RP-MSE's 56.04 (−1.22, 95% CI −3.54 to +1.04); details are on the `boundary-aware` branch.
- **Evidence limits:**
  - Per-organ thresholds were proposed after seeing stage-2 evaluation numbers, and the second MRF grid after seeing the first grid's evaluation result. In both cases the values were still chosen on calibration cases.
  - It's one seed, 20 evaluation cases from the AMOS development set, every third slice, and the locked AMOS test set hasn't been used.

## Earlier experiments

**Experiments kept on their own branches** (not part of this pipeline):
- **`boundary-aware`:** a head trained so that neighbouring patches separated by CT intensity edges get different codes. No gain over RP-MSE (53.30 mIoU on the full pipeline).
- **`feature-preservation`:** an audit of whether the head erases distinctions BiomedCLIP makes between neighbouring patches. It doesn't (r = 0.99); BiomedCLIP itself separates organ edges less well than CT intensity.
- **`neighbourhood-clustering`:** the development history of the MRF step now on `main`.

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
