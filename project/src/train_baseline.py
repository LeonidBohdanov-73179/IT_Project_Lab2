"""Project baseline: Ridge regression (trivial reference) and HistGradientBoosting (the baseline / future teacher).
Reports MAE, RMSE, MAPE, R2 in PLN, model size and latency, and writes results/metrics.json.

Run from project/ after prepare_data.py :  python src/train_baseline.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
RES = ROOT / cfg["paths"]["results"]
PROC = ROOT / cfg["paths"]["processed"]
target = cfg["data"]["target"]


def load(split):
    df = pd.read_csv(PROC / f"{split}_processed.csv")
    return df.drop(columns=[target]).to_numpy(dtype=float), df[target].values


def regression_metrics(y, pred):
    return {"MAE_pln": float(mean_absolute_error(y, pred)),
            "RMSE_pln": float(np.sqrt(mean_squared_error(y, pred))),
            "MAPE_percent": float(np.mean(np.abs(y - pred) / y) * 100), "R2": float(r2_score(y, pred))}


def median_latency_ms(fn, runs=100, warmup=10):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    Xtr, ytr = load("train")
    Xva, yva = load("val")
    Xte, yte = load("test")
    m = cfg["model"]
    models = {"ridge": (Ridge(alpha=1.0), False),
              "hist_gradient_boosting": (HistGradientBoostingRegressor(
                  max_iter=m["max_iter"], learning_rate=m["learning_rate"], random_state=cfg["seed"]), True)}
    out = {"seed": cfg["seed"], "dataset_rows": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
           "target": "asking price, PLN (models are trained on log(price); metrics are in PLN)"}
    for name, (model, _) in models.items():
        t0 = time.perf_counter()
        model.fit(Xtr, np.log(ytr))
        fit_s = time.perf_counter() - t0
        pred = lambda X: np.exp(model.predict(X))
        path = RES / f"baseline_{name}.joblib"
        joblib.dump(model, path)
        one = Xte[:1]
        out[name] = {"fit_time_s": fit_s, "val": regression_metrics(yva, pred(Xva)), "test": regression_metrics(yte, pred(Xte)),
                     "model_size_kb": path.stat().st_size / 1024,
                     "latency_model_only_b1_ms": median_latency_ms(lambda: model.predict(one)),
                     "share_flagged_good_deal_test": float(np.mean(pred(Xte) * 0.8 >= yte))}
    # full pipeline latency (raw row -> preprocessing -> model) for the baseline
    prep = joblib.load(RES / "preprocessor.joblib")
    raw = pd.read_csv(PROC / "test_raw_clean.csv")
    row = raw[prep["X_cols"]].iloc[[0]]
    gb = models["hist_gradient_boosting"][0]
    out["hist_gradient_boosting"]["latency_full_pipeline_b1_ms"] = median_latency_ms(
        lambda: gb.predict(prep["preprocessor"].transform(row)))
    out["selected_baseline"] = "hist_gradient_boosting"
    out["constraints"] = {"latency_ms_max": 50, "size_mb_max": 5,
                          "latency_ok": out["selected_baseline"] and out["hist_gradient_boosting"]["latency_full_pipeline_b1_ms"] <= 50,
                          "size_ok": out["hist_gradient_boosting"]["model_size_kb"] <= 5 * 1024}
    (RES / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
