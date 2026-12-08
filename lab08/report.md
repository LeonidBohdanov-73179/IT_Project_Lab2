# Lab 8: Quantization and deployment

**Student:** Leonid Bohdanov  **Student ID:** 73179

## Setup
- The models come from Lab 7: **baseline** (1,023,082 params, 91.83%), **pruned** (structured pruning of 50% of the conv filters, `structured_0.5`, 492,906 params, 91.54%) and **distilled** (the 105,866-parameter student trained with distillation, seed 0, 90.24%).
- CPU only, backend `fbgemm`, 1 thread. Accuracy is test accuracy on 10,000 images. Size is the size of the saved weights (KB).
- Latency in task 6 is the median of 60 calls. All variants are timed together in several rounds and I keep the best round (same method as in Lab 7). The PC is shared and noisy, so **batch 1 differences below about 25-30% are not reliable**. Tables 2 and 3 came from separate runs, so their latency columns differ from the final comparison in task 6. I only use task 6 for conclusions about speed.
- Code is in `src/run_lab8.py` (stages `manual`, `dynamic`, `static`, `onnx`, `variants`).

## 1. Manual quantization (task 1)
Symmetric linear quantization: `scale = max|W| / (2^(b-1) - 1)`, `q = round(W / scale)` clipped to the integer range, and back with `W' = q * scale`. I applied it to two weight tensors of the baseline, with one scale per tensor or one scale per output channel. Quality is measured with MSE and SQNR (signal-to-quantization-noise ratio, higher is better).

| Tensor | Bits | Scaling | MSE | SQNR (dB) | Distinct levels used |
|---|---:|---|---:|---:|---:|
| fc1.weight (800x1152) | 8 | per-tensor | 8.1e-7 | 32.8 | 188 |
| fc1.weight | 8 | per-channel | 1.4e-7 | 40.6 | 255 |
| fc1.weight | 4 | per-tensor | 2.7e-4 | 7.6 | 14 |
| fc1.weight | 4 | per-channel | 4.5e-5 | 15.4 | 15 |
| fc1.weight | 2 | per-tensor | 1.5e-3 | 0.03 | 3 |
| fc1.weight | 2 | per-channel | 1.2e-3 | 1.0 | 3 |
| conv3.weight (128x64x3x3) | 8 | per-tensor | 1.2e-6 | 35.0 | 159 |
| conv3.weight | 8 | per-channel | 2.8e-7 | 41.1 | 253 |
| conv3.weight | 4 | per-tensor | 3.9e-4 | 9.8 | 12 |
| conv3.weight | 4 | per-channel | 9.3e-5 | 15.9 | 15 |
| conv3.weight | 2 | per-tensor | 3.6e-3 | 0.05 | 3 |
| conv3.weight | 2 | per-channel | 2.8e-3 | 1.2 | 3 |

![manual quantization](results/manual_quantization.png)

Example (`results/manual_quantization_example.txt`): for fc1 the 8-bit scale is 0.003121, the first weight -0.00994 becomes the integer -3 and is restored as -0.00936.

What I see:
- Every bit less costs about 6 dB, so going from 8 to 4 bits loses roughly 17-25 dB. At 8 bits the error is small (SQNR 33-41 dB). At 4 bits it is already noticeable (8-16 dB). At 2 bits there are only 3 levels (-1, 0, 1) and almost all of the signal is gone (SQNR about 0-1 dB).
- Per-channel is better than per-tensor at every bit width (about +6-8 dB at 8 and 4 bits). With one scale for the whole tensor, the biggest weight sets the scale, so channels with small weights only use a few integer levels (188 of 255 for fc1, 159 for conv3). Per-channel scales fit the range of each channel and use almost all levels (255 and 253).
- At 2 bits even per-channel barely helps (about 1 dB). I only measured MSE and SQNR here, not the accuracy of a network with such weights, so I can't say what accuracy 4-bit or 2-bit would give.

## 2. Dynamic quantization (task 2)
`torch.ao.quantization.quantize_dynamic`: weights of `nn.Linear` layers are stored as int8 and activations are quantized on the fly. Convolutions stay float32.

| Model | Accuracy | Size | Latency b1 | Latency b128 |
|---|---:|---:|---:|---:|
| baseline fp32 | 91.83% | 3,999.6 KB | 2.93 ms | 305.1 ms |
| baseline + dynamic int8 | 91.81% | 1,277.7 KB | 3.11 ms | 280.8 ms |
| pruned fp32 | 91.54% | 1,928.6 KB | 1.85 ms | 120.2 ms |
| pruned + dynamic int8 | 91.52% | 556.7 KB | 1.56 ms | 127.1 ms |
| distilled fp32 | 90.24% | 416.3 KB | 0.90 ms | 108.1 ms |
| distilled + dynamic int8 | 90.17% | 121.9 KB | 1.27 ms | 101.9 ms |

- Accuracy drops by 0.02-0.07 points and the size is 3.1-3.4x smaller (baseline 3,999.6 to 1,277.7 KB). It is not 4x because only the linear layers are quantized (`fc1` has 92% of the baseline weights), and the biases and conv weights stay float32.
- Latency does not get better in a consistent way. The model is mostly convolutions and they are not quantized, so there is not much to gain. In this table the quantized models are sometimes even slower (baseline b1 3.11 vs 2.93 ms, distilled b1 1.27 vs 0.90 ms), probably because dynamic quantization adds work at run time (finding activation scales, quantize/dequantize). But differences like this are inside the noise of my PC, so I would just say there is no clear speed-up from dynamic quantization for this model.

## 3. Static quantization (task 3)
Eager-mode post-training static quantization: `QuantStub`/`DeQuantStub` around the model, `Conv+ReLU` and `fc1+ReLU` fused, `fbgemm` qconfig, then calibration on 500 training images (the observers record activation ranges) and `convert`. Weights and activations are int8, convolutions too.

| Model | Calibration | Accuracy | Size | Latency b1 | Latency b128 |
|---|---|---:|---:|---:|---:|
| baseline fp32 | - | 91.83% | 3,999.6 KB | 3.68 ms | 302.9 ms |
| baseline + static int8 | 500 random images | 91.83% | 1,027.7 KB | 3.22 ms | 123.5 ms |
| baseline + static int8 | 500 images of class 0 only | 91.68% | 1,027.7 KB | 2.98 ms | 126.4 ms |
| pruned fp32 | - | 91.54% | 1,928.6 KB | 2.12 ms | 128.0 ms |
| pruned + static int8 | 500 random images | 91.42% | 507.9 KB | 1.64 ms | 74.9 ms |
| distilled fp32 | - | 90.24% | 416.3 KB | 1.45 ms | 99.6 ms |
| distilled + static int8 | 500 random images | 90.17% | 113.2 KB | 2.31 ms | 61.3 ms |

- Static quantization gives the full ~3.9x smaller size (3,999.6 to 1,027.7 KB) for 0-0.12 points of accuracy, and it clearly speeds up big batches: 2.4x on the baseline at batch 128 (302.9 to 123.5 ms), 1.7x on the pruned model and 1.6x on the distilled one.
- At batch 1 the results are mixed (the distilled int8 model is slower, 2.31 vs 1.45 ms, the others are a bit faster). For a model that takes about 1 ms, the fixed overhead of quantizing the input and dequantizing the output plus the noise is bigger than the effect, so I don't make a conclusion for batch 1.
- **Why calibration data should be representative.** Calibration only sets the ranges (scale and zero point) of the activations. If the images don't look like the real inputs, the ranges are wrong: values outside the range get clipped, and ranges that are too wide waste levels and increase the rounding error. With calibration on class 0 only I got 91.68% instead of 91.83% (-0.15 points). The loss is small, probably because Fashion-MNIST images have similar pixel statistics in all classes and the network is fairly robust. On a more diverse dataset or with a smaller model I would expect more. I only did one calibration set per case, so 0.15 points could partly be noise, but it goes in the expected direction.

## 4. ONNX export and ONNX Runtime (task 4)
I export the models with `torch.onnx.export` (opset 17, dynamic batch axis) and run them in ONNX Runtime on CPU (1 thread).

| Model | Max abs. difference of outputs vs PyTorch | < 1e-4 | Prediction agreement | Accuracy (first 1,000 test images) | ONNX size | PyTorch b1 | ORT b1 | ORT b128 |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| baseline | 9.5e-6 | yes | 100% | 91.6% | 3,998 KB | 3.60 ms | 0.94 ms | 137.6 ms |
| pruned | 7.6e-6 | yes | 100% | 92.4% | 1,927 KB | 2.34 ms | 0.58 ms | 33.4 ms |
| distilled | 5.7e-6 | yes | 100% | 90.9% | 415 KB | 1.38 ms | 0.20 ms | 13.2 ms |

- The outputs match PyTorch up to about 1e-5 (the limit is 1e-4) for all three models, and the predicted classes are identical.
- ONNX Runtime is 3.8-6.9x faster than PyTorch eager at batch 1 (for example baseline 3.60 to 0.94 ms). I think this is because it has less Python/framework overhead and uses fused, optimized kernels. The accuracy column uses only the first 1,000 test images, so it is different from the full test set numbers.

## 5. Where each variant can be deployed (task 5)
The budget from the lab is 50 ms latency and 5 MB size. All variants fit it (see task 6), so the choice depends on the platform. The recommendations are my reasoning from the measurements above (CPU, size, accuracy). I did not measure phones, microcontrollers or GPUs.

| Platform | Typical limits | Recommended variant | Reason |
|---|---|---|---|
| **Cloud** (server CPU/GPU, big batches) | Lots of memory, throughput and cost per request matter, accuracy matters most | baseline or pruned + static int8 | Batch 128 is where int8 helped most (2.4x faster) and accuracy drops only 0.1-0.4 points. Baseline fp32 if the last 0.3 points matter. |
| **Edge** (gateway/camera, small CPU, batch 1) | A few hundred MB of RAM, low latency | pruned + static int8 (507.9 KB, 91.42%) via ONNX Runtime | Best accuracy among the small variants: structured pruning halves the model, int8 makes it 4x smaller, and ONNX Runtime gives low batch-1 latency. |
| **Mobile** (phone, battery) | Small app size, energy | distilled + static int8 (113 KB, 90.17%) | Smallest and fastest for bigger batches (61 ms for 128). It has 0.1-1.7 points less accuracy than the others, which is fine for most mobile uses. |
| **TinyML** (microcontroller, tens to hundreds of KB RAM/flash) | < ~256 KB of weights, no float hardware, often no framework | distilled + static int8 (113 KB), converted to a microcontroller runtime | Only this variant fits, and int8 integer math is what such chips support. I did not check activation memory or the runtime size, so it is not guaranteed to fit. |

## 6. Combined comparison against the budget and project milestone (task 6)
Nine variants measured together. The "meets 50 ms" column is about batch 1.

| Variant | Accuracy | Size | Latency b1 | Latency b128 | <= 50 ms | <= 5 MB |
|---|---:|---:|---:|---:|:---:|:---:|
| baseline (fp32) | 91.83% | 3,999.6 KB | 3.88 ms | 271.8 ms | yes | yes |
| pruned (fp32) | 91.54% | 1,928.6 KB | 2.29 ms | 113.9 ms | yes | yes |
| distilled (fp32) | 90.24% | 416.3 KB | 1.22 ms | 87.6 ms | yes | yes |
| baseline + dynamic int8 | 91.81% | 1,277.7 KB | 3.33 ms | 171.6 ms | yes | yes |
| baseline + static int8 | 91.83% | 1,027.7 KB | 3.11 ms | 107.7 ms | yes | yes |
| pruned + dynamic int8 | 91.52% | 556.7 KB | 2.54 ms | 72.9 ms | yes | yes |
| pruned + static int8 | 91.42% | 507.9 KB | 2.47 ms | 70.5 ms | yes | yes |
| distilled + dynamic int8 | 90.17% | 121.9 KB | 2.01 ms | 79.6 ms | yes | yes |
| distilled + static int8 | 90.17% | 113.2 KB | 1.85 ms | 61.1 ms | yes | yes |

![variant comparison](results/variant_comparison.png)

- The "yes" in the 50 ms column is for one image (batch 1): 1.2-3.9 ms for every variant. At batch 128 a whole batch takes 61-272 ms, so the 50 ms limit is met per request, not per batch of 128.
- Smallest and fastest is distilled + static int8 (113 KB, 1.85 ms, 61 ms at batch 128). Best accuracy for a small size is pruned + static int8 (508 KB, 91.42%). Compared to the baseline it is 7.9x smaller and 3.9x faster at batch 128 for 0.4 points of accuracy.
- The methods stack: structured pruning (about 2x) and static int8 (about 4x) together make the model about 8x smaller. Quantizing the distilled model changes accuracy by no more than 0.07 points.
- Dynamic quantization at batch 1 is not faster than fp32 here (distilled 2.01 vs 1.22 ms), which matches task 2. So for this conv model dynamic quantization is not useful for latency, and static quantization and ONNX Runtime are the steps that help.
- Noise: the PC is shared and every number comes from one run and one seed per model, so batch 1 differences under about 25-30% should not be trusted.

### Project milestone (solo project)
Project: estimating a fair apartment price in Poland. The same steps apply there: a gradient-boosting baseline, then a compact model (distillation) and quantization, and I measure accuracy, size and latency against the targets in `lab06/project_proposal.md` (<= 50 ms, <= 5 MB). The data pipeline (`project/src/prepare_data.py`) and the baseline training script (`project/src/train_baseline.py`) are ready. The baseline metrics will appear in `project/results/metrics.json` after I run them on the Kaggle dataset. Optimizing the project model is planned for later (Lab 12).

## How to reproduce
Run from `lab08/` after Lab 7 (the checkpoints are in `results/` of Lab 7):
```
python src/run_lab8.py manual
python src/run_lab8.py dynamic
python src/run_lab8.py static
python src/run_lab8.py onnx
python src/run_lab8.py variants
```
