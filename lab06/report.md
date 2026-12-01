# Lab 6: Training pipelines and project proposal

**Student:** Leonid Bohdanov  **Student ID:** 73179

## Setup
- Model: FashionCNN, the best model from Lab 3 (89.94% test accuracy, 20,490 parameters, 2 conv layers + linear).
- Data: Fashion-MNIST, split 55,000 train / 5,000 validation / 10,000 test, seed 42 (same split as Lab 3).
- Hardware: CPU only (no GPU used; throughput is about 1,000-1,650 samples/s).
- Software: Python 3.11, torch 2.3.1, torchvision 0.18.1, mlflow 2.14.1 (versions pinned in `requirements.txt`).
- Defaults unless a study changes them: Adam, lr 1e-3, batch size 128, `num_workers=0`, no scheduler.
- All numbers below are single runs with seed 42 and come from `results/*.csv`. With one seed, differences of a few tenths of a percent are within run-to-run noise.

## 1. YAML-driven pipeline with MLflow (task 1)
Training is a script (`src/train.py`) driven by one config object (`src/config.yaml`) with seed, model, data, optimizer, scheduler, gradient accumulation and checkpoint settings. Any value can be overridden from the command line (`--set train.epochs=10`). The shared code is in `src/pipeline.py`.

- **Seed:** `random`, `numpy` and `torch` are seeded from the config; the train/validation split uses its own generator with the same seed.
- **Checkpoints:** saved after every epoch (`results/checkpoints/`). A checkpoint holds model, optimizer, scheduler, epoch counter, history and random-number-generator states, so training can resume exactly (task 7).
- **MLflow (experiment `lab06`):** parameters (the whole flattened config, device, parameter count), per-epoch metrics (train loss, validation loss, validation accuracy, learning rate, samples/s, time split), final metrics (test accuracy, peak memory), and artifacts (config, history CSV, checkpoint). Every study run below is a separate MLflow run tagged with its study name.

MLflow UI with the runs of the `lab06` experiment:

![MLflow runs](results/mlflow_runs.png)

## 2. Profiling one epoch (task 2)
`src/profile_epoch.py` profiles one full epoch (430 steps, batch 128, `num_workers=0`) with `torch.profiler`, labelling each stage with `record_function`.

| Stage | Total time (ms) | Share |
|---|---:|---:|
| Data loading (fetch batch + move to device) | 32,609 | 50.6% |
| Forward pass | 14,810 | 23.0% |
| Backward pass | 15,971 | 24.8% |
| Optimizer step | 1,053 | 1.6% |

**Conclusion.** With a single process loading data, half of the epoch is spent waiting for the next batch; the model itself (forward + backward) is only about 48% and the optimizer step is negligible. The top-operator list (`results/profile_top_ops.txt`) shows the time is inside the `DataLoader` iterator (Fashion-MNIST images are converted and normalized one sample at a time in Python). This small CNN is fast, so loading data is the first thing to fix, which task 3 tests.

## 3. Number of DataLoader workers (task 3)
Epoch 2 of a 2-epoch run is reported (workers are already started, so start-up cost is excluded).

| num_workers | Epoch time (s) | Samples/s | Waiting for data (s) | Model compute (s) | Data wait share |
|---:|---:|---:|---:|---:|---:|
| 0 | 55.06 | 999 | 23.82 | 31.24 | 43.3% |
| 1 | 33.27 | 1,653 | 0.43 | 32.85 | 1.3% |
| 2 | 33.02 | 1,666 | 0.43 | 32.59 | 1.3% |
| 4 | 33.13 | 1,660 | 0.42 | 32.71 | 1.3% |
| 8 | 33.57 | 1,639 | 0.50 | 33.07 | 1.5% |

![workers study](results/workers_study.png)

**Bottleneck.** With 0 workers the training loop waits for data 43% of the epoch (consistent with 50.6% in the profile; the profiler adds some overhead). One worker is enough to hide almost all loading time: epoch time drops from 55 s to 33 s (about 1.65x faster) and the data wait falls to about 1%. After that the epoch is limited by model compute (about 32-33 s), so 2, 4 and 8 workers give no further gain, and 8 is slightly slower. This runs on the CPU, so extra worker processes compete with the model for the same cores; the best setting here is 1-2 workers.

## 4. Batch-size study (task 4)
5 epochs, Adam lr 1e-3 for every batch size (learning rate not rescaled).

| Batch size | Throughput (samples/s) | Peak memory (MB) | Val. accuracy after 5 epochs | Test accuracy |
|---:|---:|---:|---:|---:|
| 32 | 850 | 456.0 | 90.56% | 90.16% |
| 64 | 962 | 460.2 | 90.50% | 90.01% |
| 128 | 928 | 459.6 | 89.84% | 89.51% |
| 256 | 1,123 | 466.4 | 88.86% | 88.83% |
| 512 | 1,275 | 504.8 | 87.86% | 87.62% |

![batch size study](results/batch_size_study.png)

**Conclusion.** Larger batches give higher throughput (850 to 1,275 samples/s from 32 to 512, with a small dip at 128 that is likely noise) but lower accuracy after a fixed 5 epochs: 90.6% at batch 32 versus 87.9% at batch 512. With the same learning rate and number of epochs, a large batch means far fewer weight updates (1,719 per epoch at 32 vs 108 at 512), so the model has not converged yet. Peak memory is almost flat (456 to 505 MB) because it is measured as peak process RSS on the CPU and is dominated by the Python/PyTorch runtime itself, not by activations of this tiny model; only batch 512 shows a visible increase. If a larger batch is used for speed, the learning rate or the number of epochs should be increased.

## 5. Learning-rate schedules and optimizers (task 5)
All runs use the same 10-epoch budget. Adam lr 1e-3 with four schedule variants; SGD with momentum 0.9 and lr 0.05, constant. StepLR: step 3, gamma 0.5. Cosine: T_max 10. ReduceLROnPlateau: factor 0.5, patience 1.

| Run | Final train loss | Final val loss | Final val acc | Best val acc | Test acc |
|---|---:|---:|---:|---:|---:|
| Adam, constant | 0.2107 | 0.2517 | 91.02% | 91.02% | 90.49% |
| Adam + StepLR | 0.2201 | 0.2622 | 90.68% | 90.68% | 90.26% |
| Adam + CosineAnnealingLR | 0.2139 | 0.2599 | 90.58% | 90.60% | 90.36% |
| Adam + ReduceLROnPlateau | 0.2107 | 0.2517 | 91.02% | 91.02% | 90.49% |
| SGD + momentum, constant | 0.2055 | 0.2660 | 90.50% | 90.50% | 90.24% |

![scheduler and optimizer study](results/scheduler_optimizer_study.png)

**Conclusion.** All five variants end within 0.5 percentage points of each other (test accuracy 90.2% to 90.5%), which is close to the noise level of a single-seed run, so none of them is clearly better for this small model and short budget. ReduceLROnPlateau gives exactly the same numbers as constant Adam because validation loss kept improving, so its learning rate was never reduced in 10 epochs. StepLR and Cosine lower the learning rate on a fixed plan and finish slightly behind constant Adam: with only 10 epochs the model is still improving, so decaying the rate early costs a little more than it gains. SGD with momentum reaches the lowest training loss (0.2055) but a higher validation loss (0.2660), so it fits the training data slightly more and generalizes slightly worse here. The wall-clock time of the constant-Adam run (2,087 s) is much longer than the others (583-820 s), probably because the computer was busy during that run, so running times are not compared across schedules.

## 6. Gradient accumulation (task 6)
Batch 256 without accumulation compared with batch 64 and 4 accumulation steps (effective batch 256), Adam lr 1e-3, 5 epochs.

| Run | Final train loss | Final val acc | Test acc | Peak memory (MB) | Total time (s) |
|---|---:|---:|---:|---:|---:|
| Batch 256, no accumulation | 0.2942 | 88.86% | 88.83% | 465.1 | 265 |
| Batch 64 x 4 accumulation | 0.2942 | 88.80% | 88.77% | 460.4 | 299 |

![gradient accumulation study](results/grad_accumulation_study.png)

**Conclusion.** The two runs behave the same: identical final training loss (0.2942) and validation accuracy within 0.06 percentage points. This is expected, because the loss of each micro-batch is divided by 4 before `backward()`, so the summed gradient equals the gradient of one batch of 256, and this model has no batch normalization that would make the two differ. Accumulation used slightly less memory (460 vs 465 MB; the difference is small for this model) and was about 13% slower, since it runs 4 smaller forward/backward passes per update.

## 7. Interrupting and resuming training (task 7)
A 6-epoch run (Adam, cosine schedule, so the scheduler state also has to be restored) was compared with the same run interrupted after epoch 3 and resumed from `resume_test.pt`.

| Epoch | Val acc (uninterrupted) | Val acc (resumed) | Train loss (uninterrupted) | Train loss (resumed) |
|---:|---:|---:|---:|---:|
| 1 | 86.36% | 86.36% | 0.5347 | 0.5347 |
| 2 | 87.74% | 87.74% | 0.3497 | 0.3497 |
| 3 | 88.78% | 88.78% | 0.3031 | 0.3031 |
| 4 | 89.24% | 89.24% | 0.2787 | 0.2787 |
| 5 | 89.42% | 89.42% | 0.2612 | 0.2612 |
| 6 | 89.72% | 89.72% | 0.2500 | 0.2500 |

![resume study](results/resume_study.png)

**Conclusion.** The curves continue smoothly through the interruption point (epoch 3): the resumed run matches the uninterrupted run exactly (difference 0.0 in every epoch). This works because the checkpoint stores not only the weights but also the optimizer state, the scheduler state and the random-number-generator states, so the data order and learning rate after epoch 3 are the same as without the interruption. In MLflow the resumed run continues in the same run (same run ID), so the metric curves are continuous there too.

## 8. Individual project proposal (task 8)
See [`project_proposal.md`](project_proposal.md): apartment fair-price estimation for Poland, with knowledge distillation as the planned optimization (latency at most 50 ms, model size at most 5 MB). The topic was approved by the instructor.

## How to reproduce
Run from `lab06/` with the project environment:
```
python src/train.py
python src/profile_epoch.py
python src/studies.py workers
python src/studies.py batch
python src/studies.py schedulers
python src/studies.py accum
python src/studies.py resume
```
