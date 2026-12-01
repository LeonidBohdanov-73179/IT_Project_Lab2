"""Reusable training pipeline for Lab 6. Everything is driven by one config dict (loaded from YAML)."""
import copy
import random
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from models import MODELS

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- config / seed
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg, overrides):
    """overrides: list like ['train.epochs=3', 'data.num_workers=2']"""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


# ----------------------------------------------------------------------------- data
def _worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_loaders(cfg):
    d = cfg["data"]
    data_dir = (LAB_DIR / d["dir"]).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full_train = datasets.FashionMNIST(root=str(data_dir), train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root=str(data_dir), train=False, download=True, transform=tfm)

    n_val = d["val_size"]
    gen = torch.Generator().manual_seed(cfg["seed"])  # same split as Lab 3
    train_ds, val_ds = random_split(full_train, [len(full_train) - n_val, n_val], generator=gen)
    if d.get("train_subset"):
        train_ds = Subset(train_ds, list(range(int(d["train_subset"]))))

    nw = d["num_workers"]
    kw = dict(num_workers=nw, pin_memory=DEVICE.type == "cuda")
    if nw > 0:
        kw.update(persistent_workers=True, worker_init_fn=_worker_init)
    # shuffling uses the global torch RNG, so restoring RNG state makes resume reproducible
    train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True, **kw)
    eval_bs = 512
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


# ----------------------------------------------------------------------------- helpers
class PeakMemory:
    """Peak memory in MB: CUDA allocator peak on GPU, otherwise peak process RSS sampled every 20 ms."""

    def __enter__(self):
        self.peak = 0.0
        self._stop = False
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        else:
            proc = psutil.Process()

            def poll():
                while not self._stop:
                    self.peak = max(self.peak, proc.memory_info().rss / 2**20)
                    time.sleep(0.02)

            self._t = threading.Thread(target=poll, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *a):
        if DEVICE.type == "cuda":
            self.peak = torch.cuda.max_memory_allocated() / 2**20
        else:
            self._stop = True
            self._t.join()
            self.peak = max(self.peak, psutil.Process().memory_info().rss / 2**20)


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss_sum += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def build_optimizer(model, t):
    if t["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"],
                               weight_decay=t["weight_decay"])
    raise ValueError(t["optimizer"])


def build_scheduler(opt, t):
    s = t["scheduler"]
    if s == "none":
        return None
    if s == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=t["step_size"], gamma=t["gamma"])
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    if s == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=t["gamma"],
                                                          patience=t["plateau_patience"])
    raise ValueError(s)


def save_checkpoint(path, model, opt, sched, epoch, history, cfg, run_id):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "history": history,
        "config": cfg,
        "mlflow_run_id": run_id,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


# ----------------------------------------------------------------------------- training
def train_one_epoch(model, loader, criterion, opt, accum):
    """Returns (mean train loss, data_wait_s, compute_s, n_samples). Supports gradient accumulation."""
    model.train()
    loss_sum, n_seen = 0.0, 0
    data_wait, compute = 0.0, 0.0
    opt.zero_grad(set_to_none=True)
    n_batches = len(loader)
    it = iter(loader)
    for i in range(n_batches):
        t0 = time.perf_counter()
        x, y = next(it)
        x, y = x.to(DEVICE), y.to(DEVICE)
        sync()
        t1 = time.perf_counter()
        out = model(x)
        loss = criterion(out, y)
        (loss / accum).backward()
        if (i + 1) % accum == 0 or (i + 1) == n_batches:
            opt.step()
            opt.zero_grad(set_to_none=True)
        loss_sum += loss.item() * y.size(0)
        n_seen += y.size(0)
        sync()
        t2 = time.perf_counter()
        data_wait += t1 - t0
        compute += t2 - t1
    return loss_sum / n_seen, data_wait, compute, n_seen


def run_training(cfg, run_name=None, stop_after_epoch=None, resume_from=None,
                 log_mlflow=True, ckpt_name=None, run_test=True, verbose=True, tags=None):
    """Train according to cfg. Returns dict with history (one row per epoch) and summary numbers."""
    t = cfg["train"]
    set_seed(cfg["seed"])
    train_loader, val_loader, test_loader = get_loaders(cfg)
    model = MODELS[cfg["model"]]().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    opt = build_optimizer(model, t)
    sched = build_scheduler(opt, t)

    history, start_epoch, run_id = [], 0, None
    ckpt_path = LAB_DIR / cfg["checkpoint"]["dir"] / (ckpt_name or cfg["checkpoint"]["name"])
    if resume_from:
        ck = load_checkpoint(resume_from)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched is not None and ck["scheduler"] is not None:
            sched.load_state_dict(ck["scheduler"])
        history, start_epoch, run_id = ck["history"], ck["epoch"], ck.get("mlflow_run_id")
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if verbose:
            print(f"Resumed from {resume_from} at epoch {start_epoch}")

    mlf = None
    if log_mlflow:
        import mlflow
        mlf = mlflow
        mlflow.set_tracking_uri((LAB_DIR / cfg["mlflow"]["tracking_dir"]).resolve().as_uri())
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        run = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name=run_name)
        run_id = run.info.run_id
        if not resume_from:
            mlflow.log_params({k: ("None" if v is None else v) for k, v in flatten(cfg).items()})
            mlflow.log_param("device", str(DEVICE))
            mlflow.log_param("n_params", sum(p.numel() for p in model.parameters()))
        for k, v in (tags or {}).items():
            mlflow.set_tag(k, v)
        if resume_from:
            mlflow.set_tag("resumed_at_epoch", start_epoch)

    final_epoch = t["epochs"] if stop_after_epoch is None else min(stop_after_epoch, t["epochs"])
    total_start = time.perf_counter()
    with PeakMemory() as mem:
        for ep in range(start_epoch, final_epoch):
            lr_now = opt.param_groups[0]["lr"]
            tr_loss, wait, comp, n = train_one_epoch(model, train_loader, criterion, opt, t["accum_steps"])
            va_loss, va_acc = evaluate(model, val_loader, criterion)
            if sched is not None:
                sched.step(va_loss) if t["scheduler"] == "plateau" else sched.step()
            row = {"epoch": ep + 1, "lr": lr_now, "train_loss": tr_loss, "val_loss": va_loss,
                   "val_acc": va_acc, "data_wait_s": wait, "compute_s": comp,
                   "epoch_time_s": wait + comp, "samples_per_s": n / (wait + comp)}
            history.append(row)
            if verbose:
                print(f"Epoch {ep + 1}/{t['epochs']} | lr {lr_now:.5f} | train {tr_loss:.4f} | "
                      f"val {va_loss:.4f} | val acc {va_acc * 100:.2f}% | {n / (wait + comp):.0f} samples/s")
            save_checkpoint(ckpt_path, model, opt, sched, ep + 1, history, cfg, run_id)
            if mlf:
                mlf.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=ep + 1)
    total_time = time.perf_counter() - total_start

    result = {"history": history, "peak_mem_mb": mem.peak, "total_time_s": total_time,
              "completed": len(history) >= t["epochs"], "checkpoint": str(ckpt_path), "run_id": run_id}
    if run_test and result["completed"]:
        te_loss, te_acc = evaluate(model, test_loader, criterion)
        result.update(test_acc=te_acc, test_loss=te_loss)
        if mlf:
            mlf.log_metrics({"test_acc": te_acc, "test_loss": te_loss})
    if mlf:
        mlf.log_metric("peak_mem_mb", mem.peak)
        mlf.log_metric("final_val_acc", history[-1]["val_acc"])
        import pandas as pd
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        hp = RESULTS_DIR / "history_tmp.csv"
        pd.DataFrame(history).to_csv(hp, index=False)
        mlf.log_artifact(str(hp), artifact_path="history")
        cp = RESULTS_DIR / "config_used.yaml"
        cp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        mlf.log_artifact(str(cp), artifact_path="config")
        mlf.log_artifact(str(ckpt_path), artifact_path="checkpoint")
        mlf.end_run()
    return result
