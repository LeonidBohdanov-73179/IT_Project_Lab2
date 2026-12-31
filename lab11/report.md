# Lab 11: Robust, secure and responsible AI

**Student:** Leonid Bohdanov  **Student ID:** 73179

## Setup
Code: `src/run_lab11.py`. Seed 42, CPU. Run on a 2-core Linux virtual machine. Baseline: the Lab 7 checkpoint. Test accuracy is on all 10,000 images.

## 1. Corruptions (task 1)
Noise, blur (PIL `GaussianBlur`) and brightness are applied to pixels in [0, 1], then normalized.

| Corruption | Severity | Baseline | Adversarially trained |
|---|---:|---:|---:|
| noise sigma | 0 | 91.83% | 90.30% |
| | 0.05 | 90.37% | 89.88% |
| | 0.1 | 86.79% | 88.31% |
| | 0.2 | 67.58% | 67.76% |
| blur radius | 0 | 91.83% | 90.30% |
| | 1 | 88.12% | 83.98% |
| | 2 | 65.99% | 62.24% |
| brightness factor | 0.5 | 85.57% | 83.38% |
| | 0.75 | 90.35% | 89.37% |
| | 1.0 | 91.83% | 90.30% |
| | 1.25 | 91.38% | 90.25% |
| | 1.5 | 90.18% | 90.13% |

![robustness](results/robustness_curves.png)

Strong blur and strong noise hurt the most (about -25 points). Brightness is much less harmful. Adversarial training is not general robustness: it helps a bit with noise 0.1 but makes blur worse.

## 2. FGSM and adversarial training (task 2)
`x_adv = clip(x + eps * sign(grad), 0, 1)`, the gradient is of the loss with respect to the input. The adversarial model was trained from scratch for 8 epochs.

| epsilon | Baseline | Adversarially trained |
|---:|---:|---:|
| 0 | 91.83% | 90.30% |
| 0.01 | 80.92% | 87.93% |
| 0.02 | 69.47% | 85.52% |
| 0.05 | 43.45% | 76.87% |
| 0.1 | 20.62% | 61.06% |

![fgsm](results/fgsm.png)

**Trade-off:** we lose 1.5 points of clean accuracy and get +33 points at epsilon 0.05. Training is also more expensive, because every batch needs an extra forward and backward pass for the attack and a forward pass on twice the data.

## 3. Fairness on Adult (task 3)
Logistic regression, 60/10/30 split, preprocessing from Lab 4 fitted on train. `sex` and `race` are not features. Thresholds were chosen on validation and measured on test (14,653 rows).

| Attribute | Method | Accuracy | Demographic parity diff. | Equalized odds diff. |
|---|---|---:|---:|---:|
| sex | threshold 0.5 | 85.77% | 0.166 | 0.068 |
| sex | equal TPR thresholds | 85.48% | 0.135 | 0.048 |
| sex | equal positive rate thresholds | 83.42% | 0.007 | 0.320 |
| race | threshold 0.5 | 85.77% | 0.173 | 0.265 |
| race | equal TPR thresholds | 85.67% | 0.157 | 0.116 |
| race | equal positive rate thresholds | 84.70% | 0.207 | 0.372 |

Per group at threshold 0.5 (all methods are in `results/fairness_groups.md`):

| Group | n | Positives | Accuracy | Positive rate | TPR | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Female | 4,857 | 553 | 93.1% | 0.079 | 0.544 | 0.019 |
| Male | 9,796 | 2,953 | 82.1% | 0.245 | 0.610 | 0.087 |
| White | 12,455 | 3,156 | 85.2% | 0.201 | 0.604 | 0.065 |
| Black | 1,471 | 188 | 91.4% | 0.096 | 0.537 | 0.031 |
| Asian-Pac-Islander | 461 | 127 | 82.4% | 0.243 | 0.622 | 0.099 |
| Amer-Indian-Eskimo | 138 | 21 | 89.1% | 0.101 | 0.476 | 0.034 |
| Other | 128 | 14 | 89.8% | 0.070 | 0.357 | 0.035 |

- Removing the sensitive columns does not remove the gaps: other features are related to them (for example `relationship` has Husband and Wife).
- Higher accuracy does not mean better treatment: women have 93% accuracy, but the model finds fewer of the women who really earn >50K.
- **Chosen mitigation:** equal TPR thresholds. It costs 0.1-0.3 points of accuracy and lowers the equalized odds difference (race 0.265 to 0.116). It changes demographic parity only a little.
- Equal positive rate almost removes the parity gap for sex, but equalized odds becomes much worse, because the real share of >50K is different in the groups. Both cannot be fixed at once here.
- Per-group thresholds need the sensitive attribute at decision time, which may not be allowed in a real system. The groups Other and Amer-Indian-Eskimo have very few positives, so their TPR is very uncertain.

## 4. Model card (task 4)
See `model_card.md`.

## 5. Project hardening (task 5)
**Not finished: no results yet.** The apartment dataset is not in `project/data/raw/`. The script `project/src/harden.py` is ready: it tests missing values and wrong area, computes MAPE by price quartile, city, area and build year, and compares a candidate fix (training with 20% of values randomly blanked). It was only checked for errors on fake data. After running it I will write here which weakness is the most serious and whether the fix helps.

```
cd project
python src/prepare_data.py
python src/train_baseline.py
python src/harden.py
```

## How to reproduce
From `lab11/`, after Lab 7:
```
python src/run_lab11.py all
```
