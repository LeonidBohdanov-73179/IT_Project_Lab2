"""Lab 6, tasks 3-7: the studies. Run from lab06/ :

  python src/studies.py workers      # task 3: num_workers [0,1,2,4,8]
  python src/studies.py batch        # task 4: batch size [32,64,128,256,512], 5 epochs
  python src/studies.py schedulers   # task 5: StepLR / Cosine / Plateau and SGD vs Adam, 10 epochs
  python src/studies.py accum        # task 6: batch 256 vs batch 64 x accumulation 4
  python src/studies.py resume       # task 7: interrupt at epoch 3, resume, compare with uninterrupted run
  python src/studies.py all

Add --quick for a fast smoke test on a small subset (numbers from --quick must NOT go into the report).
All runs are logged to MLflow (experiment from config.yaml).
"""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipeline import RESULTS_DIR, apply_overrides, load_config, run_training

CFG_PATH = Path(__file__).resolve().parent / "config.yaml"


def table_md(df, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    try:
        txt = df.round(4).to_markdown(index=False)
    except Exception:
        txt = df.round(4).to_string(index=False)
    (RESULTS_DIR / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def study_workers(cfg, quick):
    rows = []
    for nw in [0, 1, 2, 4, 8]:
        c = apply_overrides(cfg, [f"data.num_workers={nw}", "train.epochs=2"])
        r = run_training(c, run_name=f"workers_{nw}", log_mlflow=True, run_test=False,
                         ckpt_name=f"workers_{nw}.pt", tags={"study": "workers"})
        h = r["history"][-1]  # second epoch: workers are already started
        rows.append({"num_workers": nw, "epoch_time_s": h["epoch_time_s"],
                     "samples_per_s": h["samples_per_s"], "data_wait_s": h["data_wait_s"],
                     "compute_s": h["compute_s"], "data_wait_share_percent": 100 * h["data_wait_s"] / h["epoch_time_s"]})
    df = pd.DataFrame(rows)
    table_md(df, "workers_study")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df["num_workers"], df["samples_per_s"], "o-")
    ax[0].set_xlabel("num_workers"); ax[0].set_ylabel("samples / s"); ax[0].set_title("Throughput"); ax[0].grid(alpha=.4)
    ax[1].bar(df["num_workers"].astype(str), df["data_wait_s"], label="waiting for data")
    ax[1].bar(df["num_workers"].astype(str), df["compute_s"], bottom=df["data_wait_s"], label="model compute")
    ax[1].set_xlabel("num_workers"); ax[1].set_ylabel("seconds per epoch"); ax[1].set_title("Where the epoch time goes")
    ax[1].legend()
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "workers_study.png", dpi=150); plt.close()


def study_batch(cfg, quick):
    rows = []
    for bs in [32, 64, 128, 256, 512]:
        c = apply_overrides(cfg, [f"data.batch_size={bs}", "train.epochs=5"])
        r = run_training(c, run_name=f"batch_{bs}", ckpt_name=f"batch_{bs}.pt", tags={"study": "batch_size"})
        rows.append({"batch_size": bs,
                     "samples_per_s": sum(h["samples_per_s"] for h in r["history"]) / len(r["history"]),
                     "peak_mem_mb": r["peak_mem_mb"], "val_acc_after_5_epochs": r["history"][-1]["val_acc"],
                     "test_acc": r.get("test_acc")})
    df = pd.DataFrame(rows)
    table_md(df, "batch_size_study")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, col, title in zip(ax, ["samples_per_s", "peak_mem_mb", "val_acc_after_5_epochs"],
                             ["Throughput (samples/s)", "Peak memory (MB)", "Validation accuracy after 5 epochs"]):
        a.plot(df["batch_size"], df[col], "o-"); a.set_xscale("log", base=2)
        a.set_xlabel("batch size"); a.set_title(title); a.grid(alpha=.4)
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "batch_size_study.png", dpi=150); plt.close()


def study_schedulers(cfg, quick):
    base = ["train.epochs=10"]
    # equal 10-epoch budget for everything; Adam lr 1e-3, SGD lr 0.05 + momentum 0.9
    variants = {
        "adam_const": ["train.optimizer=adam", "train.lr=0.001", "train.scheduler=none"],
        "adam_step": ["train.optimizer=adam", "train.lr=0.001", "train.scheduler=step", "train.step_size=3", "train.gamma=0.5"],
        "adam_cosine": ["train.optimizer=adam", "train.lr=0.001", "train.scheduler=cosine"],
        "adam_plateau": ["train.optimizer=adam", "train.lr=0.001", "train.scheduler=plateau", "train.gamma=0.5"],
        "sgd_momentum_const": ["train.optimizer=sgd", "train.lr=0.05", "train.momentum=0.9", "train.scheduler=none"],
    }
    rows, curves = [], {}
    for name, ov in variants.items():
        c = apply_overrides(cfg, base + ov)
        r = run_training(c, run_name=name, ckpt_name=f"{name}.pt", tags={"study": "schedulers_optimizers"})
        h = pd.DataFrame(r["history"]); curves[name] = h
        rows.append({"run": name, "final_train_loss": h["train_loss"].iloc[-1], "final_val_loss": h["val_loss"].iloc[-1],
                     "final_val_acc": h["val_acc"].iloc[-1], "best_val_acc": h["val_acc"].max(),
                     "test_acc": r.get("test_acc"), "total_time_s": r["total_time_s"]})
    table_md(pd.DataFrame(rows), "scheduler_optimizer_study")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, h in curves.items():
        ax[0].plot(h["epoch"], h["val_acc"], label=name); ax[1].plot(h["epoch"], h["train_loss"], label=name)
        ax[2].plot(h["epoch"], h["lr"], label=name)
    for a, t in zip(ax, ["Validation accuracy", "Train loss", "Learning rate"]):
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.4)
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(RESULTS_DIR / "scheduler_optimizer_study.png", dpi=150); plt.close()


def study_accum(cfg, quick):
    runs = {"batch256_accum1": ["data.batch_size=256", "train.accum_steps=1"],
            "batch64_accum4": ["data.batch_size=64", "train.accum_steps=4"]}
    rows, curves = [], {}
    for name, ov in runs.items():
        c = apply_overrides(cfg, ov + ["train.epochs=5"])
        r = run_training(c, run_name=name, ckpt_name=f"{name}.pt", tags={"study": "grad_accumulation"})
        h = pd.DataFrame(r["history"]); curves[name] = h
        rows.append({"run": name, "final_train_loss": h["train_loss"].iloc[-1], "final_val_acc": h["val_acc"].iloc[-1],
                     "test_acc": r.get("test_acc"), "peak_mem_mb": r["peak_mem_mb"], "total_time_s": r["total_time_s"]})
    table_md(pd.DataFrame(rows), "grad_accumulation_study")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in curves.items():
        ax[0].plot(h["epoch"], h["train_loss"], "o-", label=name); ax[1].plot(h["epoch"], h["val_acc"], "o-", label=name)
    ax[0].set_title("Train loss"); ax[1].set_title("Validation accuracy")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=.4); a.legend()
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "grad_accumulation_study.png", dpi=150); plt.close()


def study_resume(cfg, quick):
    total = 6
    c = apply_overrides(cfg, [f"train.epochs={total}", "train.scheduler=cosine"])  # scheduler state must survive resume
    full = run_training(c, run_name="resume_reference_uninterrupted", ckpt_name="resume_ref.pt",
                        tags={"study": "resume"})
    part = run_training(c, run_name="resume_interrupted_at_3", ckpt_name="resume_test.pt",
                        stop_after_epoch=3, tags={"study": "resume"})
    print("Training interrupted after epoch 3. Resuming from checkpoint...")
    cont = run_training(c, ckpt_name="resume_test.pt", resume_from=part["checkpoint"], tags={"study": "resume"})
    a, b = pd.DataFrame(full["history"]), pd.DataFrame(cont["history"])
    df = pd.DataFrame({"epoch": a["epoch"], "uninterrupted_val_acc": a["val_acc"], "resumed_val_acc": b["val_acc"],
                       "uninterrupted_train_loss": a["train_loss"], "resumed_train_loss": b["train_loss"]})
    df["abs_diff_train_loss"] = (df["uninterrupted_train_loss"] - df["resumed_train_loss"]).abs()
    table_md(df, "resume_study")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(a["epoch"], a["train_loss"], "o-", label="uninterrupted"); ax[0].plot(b["epoch"], b["train_loss"], "x--", label="interrupted at 3 + resumed")
    ax[1].plot(a["epoch"], a["val_acc"], "o-", label="uninterrupted"); ax[1].plot(b["epoch"], b["val_acc"], "x--", label="interrupted at 3 + resumed")
    for x in ax:
        x.axvline(3, color="gray", linestyle=":"); x.set_xlabel("epoch"); x.grid(alpha=.4); x.legend()
    ax[0].set_title("Train loss"); ax[1].set_title("Validation accuracy")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "resume_study.png", dpi=150); plt.close()


STUDIES = {"workers": study_workers, "batch": study_batch, "schedulers": study_schedulers,
           "accum": study_accum, "resume": study_resume}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=list(STUDIES) + ["all"])
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, NOT for the report")
    a = ap.parse_args()
    cfg = load_config(CFG_PATH)
    if a.quick:
        cfg["data"]["train_subset"] = 4000
        cfg["mlflow"]["experiment"] = "lab06_smoke_test"
    for name in (STUDIES if a.study == "all" else [a.study]):
        print(f"\n######## study: {name} ########")
        STUDIES[name](copy.deepcopy(cfg), a.quick)
