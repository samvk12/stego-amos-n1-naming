## N1 results by head (10 AMOS cases, 5-fold out-of-fold, every third slice)

| Arm | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | mIoU | mean Dice | folds with liver = spleen cluster |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen BiomedCLIP (no head) | 48.52 | 63.81 | 8.22 | 14.43 | **28.37** | 39.12 | 3/5 |
| STEGO P1 head (correspondence loss) | 53.52 | 68.53 | 6.24 | 11.45 | **29.88** | 39.99 | 4/5 |
| Relation-preserving head, KL (new) | 50.63 | 66.76 | 7.78 | 13.78 | **29.21** | 40.27 | 2/5 |
| Relation-preserving head, MSE (new) | 52.38 | 68.40 | 8.08 | 14.55 | **30.23** | 41.47 | 3/5 |

### Same clusters, patches outside the body set to background

| Arm | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | mIoU | mean Dice |
|---|---:|---:|---:|---:|---:|---:|
| Frozen BiomedCLIP (no head) | 48.52 | 63.81 | 8.22 | 14.43 | **28.37** | 39.12 |
| STEGO P1 head (correspondence loss) | 53.52 | 68.53 | 6.39 | 11.75 | **29.95** | 40.14 |
| Relation-preserving head, KL (new) | 50.63 | 66.76 | 7.78 | 13.78 | **29.21** | 40.27 |
| Relation-preserving head, MSE (new) | 52.38 | 68.40 | 8.08 | 14.55 | **30.23** | 41.47 |

### Paired per-case change in mIoU (liver+spleen)/2 versus the STEGO head

| Arm | mean change (points) | cases improved / 10 |
|---|---:|---:|
| Frozen BiomedCLIP (no head) | -1.51 | 4 |
| Relation-preserving head, KL (new) | -0.67 | 5 |
| Relation-preserving head, MSE (new) | +0.36 | 5 |

### Diagnostics (patch level, held-out cases; probes and oracles use labels and are diagnostic only)

| Arm | relation r | probe liver | probe spleen | best single cluster liver / spleen | best cluster set liver / spleen | spleen clusters >5% |
|---|---:|---:|---:|---:|---:|---:|
| Frozen BiomedCLIP (no head) | 1.000 | 70.3 | 57.6 | 52.5 / 12.7 | 54.3 / 12.7 | 2.6 |
| STEGO P1 head (correspondence loss) | 0.709 | 50.5 | 27.4 | 54.7 / 8.5 | 54.9 / 8.5 | 3.0 |
| Relation-preserving head, KL (new) | 0.995 | 63.0 | 43.1 | 52.2 / 12.3 | 53.1 / 12.3 | 2.1 |
| Relation-preserving head, MSE (new) | 0.991 | 61.5 | 39.9 | 54.1 / 11.4 | 54.1 / 11.4 | 2.4 |
