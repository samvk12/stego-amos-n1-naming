# stego-amos-n1-naming

Annotation-free liver and spleen segmentation on AMOS CT:

**frozen BiomedCLIP → STEGO P1 head → spherical K-means → N1 text-prompt cluster naming**

BiomedCLIP's text prompts are used **only** to decide which cluster is liver and which is spleen. No labels are used to build the masks; they are read only for scoring.

This is a runnable, AMOS-only reimplementation of the N1 pipeline from the Stego-Chaos project (`audit/p1_cosine_n1`). It runs from a fresh clone on CPU and downloads only what it needs.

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

```bash
.venv/bin/python -m amos_stego.run --cases-per-fold 2 --work work
```

```bash
.venv/bin/python -m amos_stego.visualize --work work --case amos_0038:78 --case amos_0009:36
```

**What the run does:**
- **Picks a subset:** the first `--cases-per-fold` cases of each of the original 5 AMOS development folds (`amos_stego/splits/`). Every case is scored by models fitted without it.
- **Downloads only those cases:** image and label members are extracted from the public `amos22.zip` on Zenodo (record 7155725, CC-BY-4.0) through HTTP range requests, about 20–30 MB per case.
- **Downloads BiomedCLIP once** from the Hugging Face hub (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`).
- **Writes everything under `work/`**, and every step resumes if interrupted. The N1 step saves each fold as it finishes.
- **Cost:** on 4 CPU cores, the 10-case run takes a few hours. Feature extraction is about 0.7 s per slice, and N1 naming embeds 6,400 image crops per fold.

## Pipeline

1. **Preprocessing** (copied from the original code):
   - Orientation: canonical axial orientation from the NIfTI affine, with no resampling. Image right is the patient's left.
   - Intensity: HU window [-150, 250], quantized to uint16.
   - Crop: an intensity body box (×1.1 square), resized to 448, with BiomedCLIP normalization.
2. **Frozen features:** BiomedCLIP ViT-B/16 final-block LayerNorm patch tokens, L2-normalized, giving 28×28×768 (`amos_stego/features.py`).
3. **STEGO P1 head:** a fresh head per fold, trained on that fold's training cases using every third slice (`amos_stego/train_p1.py`, with `src2/` reused unchanged from the original).
   - Architecture: 768→70 linear plus 768→768→70 nonlinear branch, Dropout2d 0.1.
   - Loss: STEGO correspondence loss with self, adjacent-slice and random terms.
   - Optimizer: seed 0, batch 16, 500 updates, Adam 5e-4.
   - Inference: the nonlinear branch.
4. **Spherical K-means, K=32** on normalized head codes (64 random patches per training slice; mini-batch, 8 epochs).
5. **N1 naming** (`amos_stego/n1.py`):
   - For each cluster, take the 200 training-case body patches with the highest cosine to its centre.
   - Crop 112 px of CT around each, resize to 224, and embed with BiomedCLIP's image encoder. Average the embeddings.
   - Score against 16 fixed prompts (`amos_stego/splits/prompt_contract.json`) and z-score each prompt across clusters.
   - Liver is the cluster with the highest z-score for prompt 0; spleen, for prompt 15.
6. **Prediction and scoring:** nearest-cosine cluster per patch, drawn back at full resolution (nearest neighbour). IoU and Dice are pooled over each case's pixels, on every third slice.

Labels are blocked (`src2.utils.labels_closed()`) during feature extraction, training, clustering and naming.

## Current results (10 cases: 2 per fold, 5-fold out-of-fold)

| Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | mIoU (liver, spleen) | mean Dice |
|---:|---:|---:|---:|---:|---:|
| 53.52 | 68.53 | 6.24 | 11.45 | 29.88 | 39.99 |

Per-case values and the clusters N1 chose are in `results/n1/`. The original full-scale result (128 cases, with a head and centres trained on CHAOS) was liver 65.02 / spleen 5.19 IoU, mIoU 35.11.

![N1 examples](results/figures/n1_examples.png)

## Experiment: relation-preserving head instead of STEGO's loss

**Question:** STEGO's loss turns each frozen-feature pixel relationship into a thresholded attract/repel signal, clipped at zero. Does a head trained to *preserve* the frozen relationships give better N1 segmentation?

**Arms:** all four use the same features, folds, seeds, training budget, K=32 spherical K-means, N1 naming and scoring. Only the patch encoder changes.

| Arm | Encoder |
|---|---|
| Frozen | no head; cluster the frozen 768-d BiomedCLIP tokens |
| STEGO P1 | STEGO head with STEGO's correspondence loss (`train_p1.py`) |
| RP-KL | same STEGO head architecture, new loss: each patch's softmax similarity distribution over all other patches (τ = 0.1) must match the frozen one (`train_rp.py`) |
| RP-MSE | same head, new loss: the cosine-similarity matrix must match the frozen one |

**How the RP heads are trained:** 128 body patches are sampled per slice. Relations are taken over the whole batch, across images as well as within them. The teacher relations come from clean frozen tokens, and the loss is applied to the branch used at inference. No labels are used. All settings were fixed before any result was seen.

**Results** (10 cases, 5-fold out-of-fold, every third slice; `results/comparison.md`):

| Arm | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice | folds where liver and spleen got the same cluster |
|---|---:|---:|---:|---:|---:|
| Frozen (no head) | 48.52 / 63.81 | 8.22 / 14.43 | 28.37 | 39.12 | 3/5 |
| STEGO P1 | 53.52 / 68.53 | 6.24 / 11.45 | 29.88 | 39.99 | 4/5 |
| RP-KL | 50.63 / 66.76 | 7.78 / 13.78 | 29.21 | 40.27 | 2/5 |
| RP-MSE | 52.38 / 68.40 | 8.08 / 14.55 | **30.23** | **41.47** | 3/5 |

Against STEGO, case by case: RP-MSE changes mIoU by +0.36 points (5/10 cases better) and RP-KL by −0.67 (5/10). Setting patches outside the body to background changes these numbers by at most 0.15. All four arms are within about 2 mIoU points, which is within noise for 10 cases.

**Diagnostics** (patch level, held-out cases; `results/diagnostics_arms.json`). The probe and best-cluster columns use labels and are diagnostic only.

| Arm | relation r | probe liver / spleen | best single cluster, liver / spleen | spleen clusters >5% |
|---|---:|---:|---:|---:|
| Frozen | 1.000 | 70.3 / 57.6 | 52.5 / 12.7 | 2.6 |
| STEGO P1 | 0.709 | 50.5 / 27.4 | 54.7 / 8.5 | 3.0 |
| RP-KL | 0.995 | 63.0 / 43.1 | 52.2 / 12.3 | 2.1 |
| RP-MSE | 0.991 | 61.5 / 39.9 | 54.1 / 11.4 | 2.4 |

The relation r column is the correlation between frozen and head similarities. The probe columns are linear-probe IoU, showing how much liver and spleen information the codes carry.

**Interpretation:**
- **The change works as designed.** The RP heads keep the frozen relationships almost perfectly (r ≈ 0.99, against 0.71 for STEGO). They retain far more liver and spleen information (spleen probe 40–43, against 27 for STEGO), though less than the frozen features (58): the 70-d bottleneck still loses some.
- **The final scores barely move.** In every arm, the best single cluster for spleen reaches only about 8–13 IoU. No whole-image K=32 cluster isolates the spleen, so no naming rule can do better. A head that faithfully preserves the frozen relations also inherits the frozen features' clustering problem: liver and spleen are close neighbours in that space.
- **STEGO's distortion has a trade-off.** It sharpens the liver cluster (best liver arm, 53.5) while destroying spleen information.
- **What would move the needle is downstream of the head:** separating liver from spleen during clustering (position-aware features as in Round 36, larger K with more than one cluster per organ), and a stronger spleen-naming rule.

Reproduce:

```bash
python -m amos_stego.run --cases-per-fold 2 --head stego frozen rp-kl rp-mse
```

```bash
python -m amos_stego.diagnose
```

```bash
python -m amos_stego.compare
```

## Improved pipeline: position-aware clustering, multi-cluster text naming, refinement

**Constraints kept:**
- frozen BiomedCLIP, plus a segmentation head distilled from BiomedCLIP's feature relationships (RP-MSE)
- no labels and no pseudo-labels in training or inference
- clusters named with text prompts only

**Evaluation:** 25 AMOS cases (first 5 of each original fold).
- **Calibration (settings only):** case 5 of each fold. These choose every setting.
- **Evaluation:** cases 1–4 of each fold, 20 in total. They are scored once and never used for tuning.
- Every case is processed by models fitted without its fold.

**Pipeline:**
1. **Head:** RP-MSE, unchanged. It is a pure BiomedCLIP relational distiller; no position enters its training target.
2. **Clustering:** spherical K-means with **K=128** on `[normalized head code, λ·(body-normalized x, y)]`, λ=1. The generic body coordinates are computed from the body outline, not from labels or organ rules.
3. **Naming (text prompts only):**
   - each cluster leans to liver or spleen by its N1 z-scores
   - it joins that organ if the z-score passes τ, with separate τ per organ (liver 1.5, spleen 2.5, chosen on calibration)
   - liver and spleen never share a cluster
   - patches outside the body are background
4. **Refinement (label-free, fixed in advance):**
   - finer features: 4 half-patch-shifted 448 crops interleaved into a 56×56 grid
   - guided-filter rendering with the CT slice as guide
   - hole filling and the largest 3D component per organ

**How settings were chosen (all on calibration cases):**
- **Stage 1, encoder:** at K=32, adding position to the head's training target (`rp-pos`, α>0) hurt (cluster ceiling 11–28). Adding position at clustering helped (38). RP-MSE + position ≈ frozen + position at K=32.
- **Ceiling by K:** the cluster ceiling (best possible cluster set, labels used diagnostically) rose with K: 37.9 / 44.2 / 56.5 / 61.3 at K = 32 / 64 / 128 / 256. RP-MSE + position was best at K=128 and 256.
- **Stage 2, K:** real N1 naming on calibration preferred K=128 over K=256 (47.7 vs 40.7). With only 25 crops per cluster at K=256, text naming becomes unreliable.

**Results on the 20 evaluation cases** (every third slice; case-pooled; mIoU = mean of liver and spleen IoU):

| Step | Liver IoU / Dice | Spleen IoU / Dice | mIoU | mean Dice |
|---|---:|---:|---:|---:|
| RP-MSE + position, K=128, shared τ | 55.36 / 70.01 | 33.37 / 48.44 | 44.36 | 59.22 |
| + per-organ τ | 56.35 / 71.19 | 43.88 / 59.58 | 50.11 | 65.38 |
| + guided rendering | 59.62 / 73.76 | 48.53 / 63.80 | 54.08 | 68.78 |
| + 3D cleanup | 59.90 / 73.86 | 48.94 / 64.16 | 54.42 | 69.01 |
| **+ 56×56 fine grid (final)** | **61.13 / 74.78** | **50.95 / 65.79** | **56.04** | **70.29** |

For reference, the earlier RP-MSE pipeline (K=32, single-cluster naming, 10 cases) scored mIoU 30.23 / mean Dice 41.47.

**Caveats:**
- **Per-organ thresholds were added after seeing stage-2 evaluation numbers.** Their values were still chosen on calibration cases only.
- **Small sample:** one seed, 20 evaluation cases, development data.
- **Fold 4 is weak:** liver IoU is 30–44 on all four of its evaluation cases.

Detailed outputs are in `results/pos_calibrated/`.

## Known gaps (from diagnostics on this run)

- **Spleen naming fails:**
  - In 4 of 5 folds, N1 picked the same cluster for liver and spleen.
  - In 4 of 10 cases, the "spleen" cluster lies half or entirely outside the body. Naming uses body patches only, but prediction applies the cluster everywhere, with no body mask.
- **No spleen-pure cluster exists:** the spleen's patches spread over about 5 clusters, all dominated by liver. Even the best cluster chosen with labels reaches only about 17 spleen IoU.
- **The STEGO head loses information:** a linear probe recovers spleen at about 58 IoU from the frozen features, but only about 27 from the head's output.
- **One cluster per organ:** the liver spreads over about 3 clusters, so naming a single cluster misses part of it.
- **The 28×28 grid caps accuracy:** perfect per-patch labels would reach about 87 liver and 78 spleen IoU at full resolution. There's no cleanup or edge refinement yet.

## Differences from the original N1 run

- **AMOS only:** the head and centres are trained or fitted on each AMOS training fold, not on CHAOS.
- **Subset of development cases:** subset scores are noisy.
- **Original audit machinery removed:** no sealed manifests or hash gates, hard-coded paths, macOS-only checks or Apple MPS.
- **Thread-count sensitivity:** results are deterministic for a given CPU thread count; changing it can renumber clusters.

## Licenses

- **STEGO:** MIT, Mark Hamilton (`THIRD_PARTY_LICENSES/STEGO_MIT_LICENSE`).
- **AMOS:** CC-BY-4.0.
- **BiomedCLIP:** see its Hugging Face model card.
