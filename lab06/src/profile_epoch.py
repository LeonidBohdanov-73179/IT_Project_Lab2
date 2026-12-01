"""Lab 6, task 2: profile one training epoch with torch.profiler.

Reports the share of time spent on data loading, forward, backward and optimizer step.
Run from lab06/:  python src/profile_epoch.py
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from models import MODELS
from pipeline import DEVICE, RESULTS_DIR, apply_overrides, build_optimizer, get_loaders, load_config, set_seed, sync

LABELS = ["data_loading", "forward", "backward", "optimizer_step"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)

    set_seed(cfg["seed"])
    train_loader, _, _ = get_loaders(cfg)
    model = MODELS[cfg["model"]]().to(DEVICE)
    opt = build_optimizer(model, cfg["train"])
    crit = nn.CrossEntropyLoss()
    model.train()

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEVICE.type == "cuda" else [])
    n = len(train_loader)
    it = iter(train_loader)
    with profile(activities=activities, record_shapes=False) as prof:
        for _ in range(n):
            with record_function("data_loading"):
                x, y = next(it)
                x, y = x.to(DEVICE), y.to(DEVICE)
                sync()
            with record_function("forward"):
                out = model(x)
                loss = crit(out, y)
                sync()
            with record_function("backward"):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                sync()
            with record_function("optimizer_step"):
                opt.step()
                sync()

    totals = {}
    for ev in prof.key_averages():
        if ev.key in LABELS:
            totals[ev.key] = ev.cpu_time_total / 1000.0  # ms (wall time of the region)
    total = sum(totals.values())
    df = pd.DataFrame([{"stage": k, "total_ms": totals.get(k, 0.0),
                        "share_percent": 100 * totals.get(k, 0.0) / total} for k in LABELS])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "profile_breakdown.csv", index=False)
    try:
        md = df.round(2).to_markdown(index=False)
    except Exception:
        md = df.round(2).to_string(index=False)
    (RESULTS_DIR / "profile_breakdown.md").write_text(md, encoding="utf-8")
    sort_key = "cuda_time_total" if DEVICE.type == "cuda" else "cpu_time_total"
    (RESULTS_DIR / "profile_top_ops.txt").write_text(
        prof.key_averages().table(sort_by=sort_key, row_limit=15), encoding="utf-8")
    print(df.round(2).to_string(index=False))

    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri((Path(__file__).resolve().parent.parent / cfg["mlflow"]["tracking_dir"]).resolve().as_uri())
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        with mlflow.start_run(run_name="profile_one_epoch"):
            mlflow.log_params({"device": str(DEVICE), "batch_size": cfg["data"]["batch_size"],
                               "num_workers": cfg["data"]["num_workers"]})
            for _, r in df.iterrows():
                mlflow.log_metric(f"share_{r['stage']}_percent", r["share_percent"])
            mlflow.log_artifact(str(RESULTS_DIR / "profile_breakdown.csv"))
            mlflow.log_artifact(str(RESULTS_DIR / "profile_top_ops.txt"))
