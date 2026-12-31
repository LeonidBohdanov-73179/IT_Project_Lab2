# Lab 10: Deployment and MLOps

**Student:** Leonid Bohdanov  **Student ID:** 73179

## 1. Model and schema (task 1)
- Model: Lab 8 baseline exported to ONNX (`model/model.onnx`, 91.83% test accuracy).
- Input: `{"image": [[...]]}`, 28x28 grayscale float32, normalized with mean 0.2860 and std 0.3530.
- Output: 10 class probabilities, plus the predicted index and label.

## 2. Service (task 2)
FastAPI (`app/main.py`). The ONNX Runtime session is created once at startup. `GET /health` returns the status and the model hash, `POST /predict` returns the probabilities. A wrong shape, NaN, values outside the normalized range or a bad body give **400** with a readable message.

```
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

## 3. Tests (task 3)
`pytest` in `tests/`: preprocessing unit tests, API tests with `TestClient`, monitoring tests and a regression test on 1,000 fixed test images with threshold 0.9183 - 0.02 = 0.8983. All 19 tests pass. With `MIN_ACC=0.95` the regression test fails as expected (18 pass, 1 fails).

## 4. Load test (task 4)
Locust, 30 s per level, no waiting between requests, 1 uvicorn worker, client and server on my laptop (i5-7200U, Windows 10).

| Users | Requests | Failures | Requests/s | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,049 | 0 | 180 | 5 ms | 8 ms | 10 ms |
| 10 | 8,236 | 0 | 291 | 28 ms | 43 ms | 61 ms |
| 50 | 8,187 | 0 | 287 | 140 ms | 200 ms | 280 ms |
| 100 | 8,065 | 0 | 283 | 290 ms | 390 ms | 520 ms |

- The server is saturated at about 290 requests/s already with 10 users. More users only wait in the queue, so latency grows roughly with the number of users while throughput stays the same.
- Offline (Lab 9, same laptop) ONNX Runtime needed about 0.5 ms per image. Online the p50 with one user is 5 ms. The rest is HTTP, parsing 784 numbers from JSON, validation and logging. So the model is only a small part of the online latency.
- With 50 users the p50 is already far above 50 ms. Locust also runs on the same CPU, so a separate client machine would give somewhat different numbers.

## 5. CI (task 5)
Workflow: `.github/workflows/lab10-tests.yml`, runs the tests on every push. For the failing run: Actions -> lab10-tests -> Run workflow with `min_acc = 0.95`.

- Passing run: _(add link after the push)_
- Failing run: _(add link after the manual run)_

## 6. Monitoring (task 6)
**Logging.** Every successful request adds a line to `logs/requests.jsonl`: time, input hash, prediction, confidence, latency and the mean of the input (for drift). The image itself is not saved.

**Drift.** `python -m app.monitoring` compares the image means of the last 500 requests with 10,000 training images using a KS test and PSI. It alerts if p < 0.01 or PSI > 0.2 and writes to `logs/alerts.log`.

**Simulation** (`scripts/drift_demo.py`, output in `results/drift_demo.log`):

| Traffic | KS | p-value | PSI | Result |
|---|---:|---:|---:|---|
| 500 clean test images | 0.035 | 0.585 | 0.016 | OK |
| 500 images, brightness +0.15 | 0.432 | 5.8e-81 | 2.325 | **ALERT** |

**Limit of this detector.** It only looks at the mean brightness. I checked the Lab 11 corruptions on 500 images: noise with sigma 0.1 raises an alert (p = 0.0002), but blur with radius 2 does not (p = 0.74), although it drops accuracy to 66%. A better version should also monitor sharpness, confidence and the distribution of predictions.

**Retraining policy** (`should_retrain`): retrain if there is a drift alert 3 days in a row, or if accuracy on labelled samples drops by more than 5 percentage points. Before retraining someone should check that the drift is not a bug in the input pipeline.

## 7. Hidden technical debt
1. **Duplicated preprocessing.** Mean and std are written separately in `lab07/src/common.py`, `app/preprocessing.py` and `scripts/locustfile.py`. If one changes and the others don't, the service silently gets wrong inputs (training-serving skew). Fix: keep them in one file stored with the model.
2. **Manual model handover.** `model.onnx` was copied by hand from Lab 8, and `reference.npy` is made by a separate script. Nothing records which data and code produced the model or forces the reference to be updated with it. Fix: a model registry (for example MLflow) with versioned artifacts.

## Individual project
The milestone "deployed prototype" is **not done** for my price model: the Kaggle data is not downloaded into `project/data/raw/` yet. The service in this lab uses the Fashion-MNIST model.
