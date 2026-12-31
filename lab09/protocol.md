# Lab 9: Benchmark protocol (written before measuring)

**Question.** How fast is single-sample inference of the Fashion-MNIST CNN on a CPU, and what limits it?

**System under test.** Baseline CNN from Lab 7 (`lab07/results/checkpoints/baseline.pt`, 1,023,082 params, 91.83% test accuracy). PyTorch 2.3.1 eager, float32, CPU only.

**Workload.** Single-sample inference (input 1x1x28x28) on test images. Batch size and thread count are changed only in the experiments that study them.

**Metrics.** Latency p50 / p95 / p99 (ms) and throughput (images/s = batch / median latency).

**Procedure.**
- 10 warm-up calls (not counted), then 100 timed repetitions with `time.perf_counter`.
- Seed 42 for `random`, `numpy`, `torch`.
- Cold start is measured separately: a fresh Python process, time of the first forward call (5 processes).
- Default 1 thread (same as Labs 7 and 8), except for the thread scaling and roofline experiments.
- `model.eval()` and `torch.no_grad()`.
- PyTorch vs ONNX Runtime: same input, same thread count, same warm-up and repetitions, 5 independent runs each, alternating order.

**Controlled conditions.** Close other applications, laptop plugged in, no other jobs running. The script saves the machine description to `results/environment.json`, so it is clear where the numbers come from.

**Checklist (Ch. 12.4).**

| Component | Choice |
|---|---|
| Task / problem | 10-class image classification |
| Dataset | Fashion-MNIST test set |
| Model | Lab 7 baseline CNN |
| Metrics | latency percentiles, throughput, accuracy (fixed, from Lab 7) |
| Harness | `src/run_lab9.py` |
| System specification | `results/environment.json`, `results/versions.txt` |
| Run rules | warm-up 10, 100 repetitions, seed 42, fixed threads |
| Result validation | 5 repeated runs for the runtime comparison |

**Out of scope.** Data loading and pre-processing time, GPU, power measurement with a hardware meter.
