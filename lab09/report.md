# Lab 9: Benchmarking and acceleration concepts

**Student:** Leonid Bohdanov  **Student ID:** 73179

## Setup
- The protocol is in `protocol.md`, written before measuring. Model: the Lab 7 baseline CNN.
- Machine: my laptop, Intel Core i5-7200U (2 cores, 4 threads), Windows 10 (see `results/environment.json`).
- Seed 42, 10 warm-up calls, 100 repetitions, 1 thread unless said otherwise.
- Code: `src/run_lab9.py`.

## 1. Single-sample latency (task 2)

| p50 | p95 | p99 | mean | std |
|---:|---:|---:|---:|---:|
| 1.65 ms | 1.81 ms | 2.07 ms | 1.62 ms | 0.15 ms |

![latency](results/latency_hist.png)

The histogram has two peaks (about 1.47 ms and 1.73 ms). A likely reason is that the CPU changes frequency or the thread moves between cores, but I did not check this.

**Cold start** (median of 5 new processes): loading the model takes 16.4 ms and the first call takes 5.39 ms, about 3.4x the steady value (1.57 ms for calls 21-30). Already the second call is close to normal. This is why warm-up calls are not counted.

## 2. Throughput and batch size (task 3)

| Batch | p50 (ms) | Images/s |
|---:|---:|---:|
| 1 | 1.40 | 716 |
| 2 | 4.04 | 495 |
| 4 | 4.87 | 821 |
| 8 | 7.59 | 1,054 |
| 16 | 13.34 | 1,200 |
| 32 | 25.39 | 1,261 |
| 64 | 49.73 | 1,287 |
| 128 | 100.56 | 1,273 |

![throughput](results/batch_throughput.png)

Throughput stops improving at about batch 16-32 (about 1,200-1,290 images/s). After that latency just doubles with the batch. The dip at batch 2 is probably noise (its p99 is 12 ms against a p50 of 4 ms).

## 3. Threads (task 4)

| Batch | Threads | p50 (ms) | Speedup | Ideal |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1.41 | 1.00 | 1 |
| 1 | 2 | 1.91 | 0.74 | 2 |
| 1 | 4 | 1.77 | 0.80 | 4 |
| 64 | 1 | 49.68 | 1.00 | 1 |
| 64 | 2 | 51.67 | 0.96 | 2 |
| 64 | 4 | 29.22 | 1.70 | 4 |

![threads](results/thread_scaling.png)

The maximum here is 4 logical threads, but there are only 2 physical cores. For one image more threads make it **slower**: the work is so small that splitting and synchronizing it costs more than it saves. For batch 64 only 4 threads help (1.7x). I don't know why 2 threads give nothing there; it may be noise or both threads landing on the same physical core.

## 4. Roofline (task 5)
FLOP/s for matmul is `2*n^3 / time`, bandwidth for add is `3*4*N / time`. Both used 2 threads.

**Published peaks for the i5-7200U:** 2 cores x 2.5 GHz x 32 (AVX2, two FMA units) = 160 GFLOP/s, and 34.1 GB/s memory bandwidth (Intel ARK). The roofs cross at 4.7 FLOP/byte.

| Workload | Size | GFLOP/s | GB/s | FLOP/byte | Class |
|---|---:|---:|---:|---:|---|
| matmul | 128 | 78 | - | 21 | compute-bound |
| matmul | 256 | 98 | - | 43 | compute-bound |
| matmul | 512 | 114 | - | 85 | compute-bound |
| matmul | 1024 | 117 | - | 171 | compute-bound |
| matmul | 2048 | 118 | - | 341 | compute-bound |
| add | 10^4 | 1.4 | 17 | 0.083 | limited by call overhead |
| add | 10^5 | 2.9 | 35 | 0.083 | cache |
| add | 10^6 | 1.6 | 19 | 0.083 | memory-bound |
| add | 10^7 | 1.5 | 18 | 0.083 | memory-bound (DRAM) |
| add | 5x10^7 | 1.6 | 19 | 0.083 | memory-bound (DRAM) |

![roofline](results/roofline.png)

- Matmul does many operations per byte and reaches up to 74% of the compute peak.
- Add does 1 FLOP per 12 bytes, so the processor waits for data. From DRAM it gets about 55% of the published bandwidth.
- Our CNN: about 16.8 MFLOP per image. The conv layers reuse their few weights many times, so they are mostly compute-bound. `fc1` uses each of its 921,600 weights once per image (about 0.5 FLOP/byte), so it depends on memory if the weights are not in cache. I did not measure the layers separately.

## 5. Energy and carbon (task 6)
CodeCarbon offline mode, Poland (0.633 kg CO2 per kWh). The training energy was measured in Lab 7 (`lab07/results/baseline.json`). Inference was measured over 20,000 calls, because one call is too short.

| Run | Time | Energy | gCO2eq |
|---|---:|---:|---:|
| training, 8 epochs | 2,082 s | 9.4e-3 kWh | 5.96 |
| 20,000 inferences | 31.2 s | 1.4e-4 kWh | 0.090 |
| one inference | 1.56 ms | 7.1e-9 kWh | 4.5e-6 |

One training run is about the same energy as 1.3 million inferences.

Why these are only estimates: there is no power meter. CodeCarbon guesses CPU power (7.5 W here) and RAM power (8.9 W), it cannot separate my process from the rest of the machine, the carbon factor is a country average, and the emissions from producing the hardware are not included.

## 6. PyTorch vs ONNX Runtime (task 7)
5 runs of 100 calls each, alternating order, 1 thread. Values are p50.

| Runtime | Mean of p50 | Std between runs | Min | Max |
|---|---:|---:|---:|---:|
| PyTorch eager | 1.91 ms | 0.50 ms | 1.38 ms | 2.46 ms |
| ONNX Runtime | 0.51 ms | 0.04 ms | 0.47 ms | 0.57 ms |

The difference (1.41 ms, ONNX Runtime about 3.8x faster on average) is about 2.8 times the run-to-run std of PyTorch, and the ranges do not overlap, so ONNX Runtime is really faster here. The exact factor is uncertain: PyTorch changed a lot between runs (from 1.38 to 2.46 ms), so the laptop was not a quiet test environment.

## How to reproduce
Run from `lab09/`:
```
python src/run_lab9.py all
```
For a CPU that is not in the `PEAKS` table add `--peak-gflops` and `--peak-bw`.
