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
