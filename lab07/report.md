# Lab 7: Compression (pruning and distillation)

**Student:** Leonid Bohdanov  **Student ID:** 73179

## Setup
- Data: Fashion-MNIST, 55,000 train / 5,000 validation / 10,000 test. Same split as in Labs 3 and 6 (seed 42).
- All models are CNNs trained with Adam. Code is in `src/common.py` (data, models, pruning, measurements) and `src/run_lab7.py` (one stage per task).
- Hardware: desktop CPU, no GPU, PyTorch 2.3.1.
- Latency = forward pass of one batch on one CPU thread, median of 60 calls after a warm-up. All models are timed together in several rounds and I take the best round (`robust_latency_ms`). The PC is noisy: batch 1 numbers jump by about 25% between runs, so I only trust bigger differences than that.
- Accuracy is test accuracy on 10,000 images. The pruning levels came from the lab text, I did not pick them using the test set.
- Energy is a CodeCarbon estimate for training / fine-tuning (kWh). It is not a real wall-power measurement.

## 1. Oversized baseline (task 1)
CNN with three conv layers (32, 64, 128 filters) and a hidden layer of 800 units, 8 epochs.

| Parameters | Size on disk | Test accuracy | Latency batch 1 | Latency batch 128 | MACs per image | Training time / energy |
|---:|---:|---:|---:|---:|---:|---|
| 1,023,082 | 3,999.6 KB (3.9 MB) | 91.83% | 3.58 ms | 235.7 ms | 8.38 M | 2,082 s / 0.0094 kWh |

The best model from Lab 3 (CNN with 20k parameters) had 89.94%, so this one is better. It is also the teacher for task 4.

## 2. Magnitude pruning (task 2)
I rank conv and linear weights (not biases) by absolute value and set the smallest ones to zero.
- Global: one threshold for the whole network. Layer-wise: the same fraction is removed in every layer.
- After pruning I fine-tune for 3 epochs (Adam, lr 5e-4). The mask stays fixed, so masked weights are set back to zero after every step. Sparsity 0 is just the baseline and gets no fine-tuning.
- Structured: I remove whole conv filters with the smallest L2 norm in every conv layer (10%, 25%, 50%). The input channels of the next layer go away with them, so the network really becomes smaller. Then 3 epochs of normal fine-tuning.

| Method | Target | Params removed | Accuracy right after pruning | Accuracy after 3 epochs fine-tune |
|---|---:|---:|---:|---:|
| Baseline | 0 | 0% | 91.83% | 91.83% |
| Global | 25% | 25.0% | 91.78% | 91.86% |
| Global | 50% | 49.9% | 91.76% | 91.88% |
| Global | 75% | 74.9% | 90.92% | 92.05% |
| Global | 90% | 89.9% | 81.15% | 91.83% |
| Global | 95% | 94.9% | 59.04% | 91.47% |
| Layer-wise | 25% | 25.0% | 91.01% | 91.81% |
| Layer-wise | 50% | 49.9% | 86.47% | 91.93% |
| Layer-wise | 75% | 74.9% | 54.14% | 91.48% |
| Layer-wise | 90% | 89.9% | 21.55% | 88.83% |
| Layer-wise | 95% | 94.9% | 7.59% | 85.93% |
| Structured (filters) | 10% | 10.8% | 90.34% | 92.01% |
| Structured (filters) | 25% | 26.5% | 88.92% | 91.93% |
| Structured (filters) | 50% | 51.8% | 72.76% | 91.54% |

![accuracy vs sparsity](results/prune_curves.png)

What I see in the results:
- The model is way too big for this dataset. With global pruning accuracy stays at 91.5-92.1% even at 95% sparsity. The small gains over the baseline (92.05% at 75%) are probably just noise, and these models also got 3 extra epochs of training that the baseline did not. So I would not say pruning made the model better.
- Global pruning is much better than layer-wise at high sparsity (91.47% vs 85.93% at 95%). `fc1` has 92% of all parameters and a lot of them are tiny, while the conv layers have few weights and each one matters. Layer-wise pruning cuts the same share from every layer, even the very small first conv, and that hurts most (21.6% right after pruning at 90%). Global pruning mostly takes weights from `fc1`.
- Right after pruning the accuracy collapses at high sparsity, and fine-tuning brings most of it back. So fine-tuning is needed.
- Structured pruning of 50% of the filters removes 51.8% of the parameters and costs only 0.3 points after fine-tuning. Without fine-tuning it drops to 72.8%.

## 3. Latency and size on disk (task 3)
All models are measured together (batch 1 and batch 128, one thread). "Dense" is the normal float32 weights file. "CSR" stores each weight matrix as values + column indices + row pointers (SciPy CSR, no compression).

| Model | Params | Non-zero params | Dense size | CSR size | CSR / dense | Latency b1 | Latency b128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1,023,082 | 1,023,082 | 4,000 KB | 7,998 KB | 2.00 | 3.58 ms | 235.7 ms |
| global 50% | 1,023,082 | 512,058 | 4,000 KB | 4,006 KB | 1.00 | 3.61 ms | 230.6 ms |
| global 90% | 1,023,082 | 103,239 | 4,000 KB | 811.7 KB | 0.20 | 3.44 ms | 229.4 ms |
| global 95% | 1,023,082 | 52,137 | 4,000 KB | 412.5 KB | 0.10 | 3.53 ms | 237.7 ms |
| layer-wise 90% | 1,023,082 | 103,240 | 4,000 KB | 811.7 KB | 0.20 | 3.47 ms | 226.4 ms |
| layer-wise 95% | 1,023,082 | 52,138 | 4,000 KB | 412.5 KB | 0.10 | 3.42 ms | 222.3 ms |
| structured 10% | 912,441 | 912,441 | 3,568 KB | 7,134 KB | 2.00 | 3.21 ms | 212.1 ms |
| structured 25% | 752,234 | 752,234 | 2,942 KB | 5,882 KB | 2.00 | 2.71 ms | 146.0 ms |
| structured 50% | 492,906 | 492,906 | 1,929 KB | 3,856 KB | 2.00 | 1.83 ms | 92.3 ms |

Extra test: one matrix-vector product with the 800x1152 `fc1` weight, dense vs CSR (median of 500 calls):

| Model | fc1 sparsity | Dense | CSR |
|---|---:|---:|---:|
| baseline | 0% | 502 µs | 3,814 µs |
| global 50% | 52% | 452 µs | 1,844 µs |
| global 90% | 92% | 501 µs | 386 µs |
| global 95% | 96% | 472 µs | 148 µs |
| layer-wise 90% | 90% | 480 µs | 385 µs |
| layer-wise 95% | 95% | 564 µs | 182 µs |

Conclusions:
- **Size.** If you save a pruned model normally (dense float32), the file is exactly the same size, 4,000 KB, because zeros take as much space as any other number. Only a sparse format helps. CSR keeps an index for every value, so at 0% sparsity it is 2x bigger than dense, at about 50% it breaks even (1.00), and at 90-95% the file is 5-10x smaller.
- **Latency.** Unstructured pruning did not make the model faster: 3.44-3.61 ms at 50-95% sparsity against 3.58 ms for the baseline (that is inside the noise), and the same at batch 128. Dense kernels still do every multiplication, also the ones with zero, so the amount of work is the same. Sparse formats skip that work, but they need an index lookup per value and jump around in memory, so they lose to a fast dense kernel unless the matrix is very sparse. In the `fc1` test CSR is about 7.6x slower at 0% sparsity, 4x slower at 52%, about equal at 90-92% and 3.2x faster at 96%. This is only for the one big linear layer, the conv layers still run dense.
- **Structured pruning** does speed things up because the layers are physically smaller. It removes 51.8% of the parameters and 71% of the multiply-accumulates (8.38 M to 2.39 M), and latency goes down 1.95x at batch 1 (3.58 to 1.83 ms) and 2.6x at batch 128 (235.7 to 92.3 ms). The CSR column does not matter here since there are no zeros to use.

## 4. Knowledge distillation (task 4)
- Teacher: the baseline (1,023,082 parameters, 91.83%).
- Student: small CNN with 16 and 32 filters and a hidden layer of 64 units, 105,866 parameters (about 100k).
- Loss: `alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T))`, with T = 4 and alpha = 0.5. In code it is `F.kl_div` on the student log-softmax and the teacher softmax. Teacher outputs are computed once for all training images.
- Each student is trained for 8 epochs (Adam, lr 1e-3), with and without the teacher, 3 seeds (0, 1, 2).

| Model | Parameters | Size | Test accuracy (mean ± std, 3 seeds) | Per-seed accuracy | Latency b1 | Latency b128 | MACs |
|---|---:|---:|---|---|---:|---:|---:|
| Teacher | 1,023,082 | 3,999.6 KB | 91.83% | - | 3.58 ms | 235.7 ms | 8.38 M |
| Student, plain | 105,866 | 416.3 KB | 90.62% ± 0.54 | 90.87 / 90.00 / 91.00 | 1.23 ms | 66.2 ms | 1.12 M |
| Student, distilled | 105,866 | 416.3 KB | 90.18% ± 0.13 | 90.24 / 90.27 / 90.04 | 1.25 ms | 68.0 ms | 1.12 M |

- Compared to the teacher the student has 9.7x fewer parameters, a 9.6x smaller file, 7.5x fewer MACs, 2.9x lower latency at batch 1 and 3.5x at batch 128. It loses 1.2-1.7 points of accuracy.
- Distillation did not help here. The distilled student (90.18%) is 0.4 points below the plain one (90.62%). But the plain student alone varies by 0.54 between seeds, so the difference is smaller than the noise. I would say there is no visible benefit, not that distillation made it worse. Both students have the same architecture, so size and latency are the same.
- Why it may not have worked (I did not test this): the teacher is only 91.8% accurate, so its soft labels do not add much over the real labels. The student may also already be near the limit of this architecture after 8 epochs. T = 4 and alpha = 0.5 were given in the lab and I did not tune them. With only 3 seeds, small effects are hard to see.

## 5. Summary by efficiency pillars (task 5)
| Variant | DATA | MODEL: params / non-zero / size | COMPUTE: MACs (dense) / latency b1 / b128 | ENERGY: training or fine-tune (kWh) | Test accuracy |
|---|---|---|---|---:|---:|
| Baseline | 55,000 images, 8 epochs | 1,023,082 / 1,023,082 / 4,000 KB | 8.38 M / 3.58 ms / 235.7 ms | 0.00942 | 91.83% |
| Global pruning 90% | same data + 3 fine-tune epochs | 1,023,082 / 103,239 / 4,000 KB dense (812 KB CSR) | 8.38 M / 3.44 ms / 229.4 ms | 0.00444 | 91.83% |
| Layer-wise pruning 90% | same data + 3 fine-tune epochs | 1,023,082 / 103,240 / 4,000 KB dense (812 KB CSR) | 8.38 M / 3.47 ms / 226.4 ms | 0.00412 | 88.83% |
| Structured pruning 50% | same data + 3 fine-tune epochs | 492,906 / 492,906 / 1,929 KB | 2.39 M / 1.83 ms / 92.3 ms | 0.00170 | 91.54% |
| Student, plain | same data, 8 epochs | 105,866 / 105,866 / 416 KB | 1.12 M / 1.23 ms / 66.2 ms | 0.00119 | 90.62% |
| Student, distilled | same data, 8 epochs + teacher soft labels | 105,866 / 105,866 / 416 KB | 1.12 M / 1.25 ms / 68.0 ms | 0.00119 | 90.18% |

Notes:
1. Energy comes from CodeCarbon. The baseline value is 8 epochs of the full model, the pruned ones are only the 3 fine-tuning epochs on top, so the real total for a pruned model is baseline + fine-tuning. The `global_0.5` fine-tuning run showed 0.19 kWh, which is not realistic because the computer went to sleep during that run. I dropped this value and it is not used anywhere in the report.
2. "MACs (dense)" is what a dense kernel really computes, so unstructured pruning does not reduce it.

**Conclusion.**
- **Data:** nothing changed, all models use the same 55,000 images and compression did not need more data. Distillation adds the teacher's soft labels, but it gave no gain in accuracy.
- **Model:** unstructured pruning can remove up to 90% of the weights without losing accuracy (global), but the saving is real only in a sparse file format (5x smaller as CSR). Structured pruning (2x fewer parameters) and the student (9.7x fewer) make the dense network itself smaller.
- **Compute:** on a CPU only the models with smaller dense layers are faster: structured pruning 50% gives 1.95x lower latency and the student 2.9x. Unstructured sparsity gives no speed-up with dense kernels.
- **Energy:** training the small student takes about 8x less estimated energy than the baseline (0.0012 vs 0.0094 kWh), and fine-tuning a pruned model takes about 20-50% of the baseline training energy. I did not measure inference energy, but it should follow latency and MACs, so smaller dense models should be cheaper there too.
- **Overall:** for CPU deployment without sparse kernels, structured pruning is the best trade-off here (51.8% fewer parameters, 1.95x faster, -0.3 points). If the size and speed budget is tighter, the student is the choice (90.2-90.6%, 416 KB, 2.9x faster). Global unstructured pruning makes sense only when file size matters and a sparse format is available.

## How to reproduce
Run from `lab07/` (`..\.venv\Scripts\python.exe` is the shared project environment):
```
python src/run_lab7.py baseline
python src/run_lab7.py prune
python src/run_lab7.py latency
python src/run_lab7.py distill
python src/run_lab7.py summary
```
