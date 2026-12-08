"""Lab 7: pruning and distillation. Run from lab07/ :

  python src/run_lab7.py baseline    # task 1: big CNN (~1M params)
  python src/run_lab7.py prune       # task 2: global / layer-wise pruning + structured (filters)
  python src/run_lab7.py latency     # task 3: latency, dense vs sparse size, sparse matmul
  python src/run_lab7.py distill     # task 4: student with / without teacher (3 seeds)
  python src/run_lab7.py summary     # task 5: table by pillars
  python src/run_lab7.py all

--quick is a fast test run (saves to results_quick/, don't use these numbers in the report).
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common as C

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
STRUCT = [0.10, 0.25, 0.50]
SEEDS = [0, 1, 2]


def md(df, name):
    df.to_csv(C.RESULTS / f"{name}.csv", index=False)
    try:
        txt = df.to_markdown(index=False, floatfmt=".4g")
    except Exception:
        txt = df.to_string(index=False, float_format=lambda v: f"{v:.4g}")
    (C.RESULTS / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def epochs(n):
    return 1 if C.QUICK else n


def measure(model, data, name, extra=None):
    total, nonzero = C.param_counts(model)
    row = {"model": name, "params": total, "nonzero_params": nonzero,
           "val_acc": C.accuracy(model, data["Xva"], data["yva"]),
           "test_acc": C.accuracy(model, data["Xte"], data["yte"]),
           "size_kb": C.size_bytes(model) / 1024,
           "latency_b1_ms": C.latency_ms(model, 1, 100), "latency_b128_ms": C.latency_ms(model, 128, 20),
           "macs": C.macs_of(model)}
    row.update(extra or {})
    return row


# ----------------------------------------------------------------------------- task 1
def stage_baseline():
    data = C.load_data()
    model = C.baseline_model()
    t0 = time.perf_counter()
    _, kwh = C.with_energy(lambda: C.train(model, data, epochs(8), lr=1e-3, seed=42, tag="baseline"))
    row = measure(model, data, "baseline", {"epochs": epochs(8), "train_time_s": time.perf_counter() - t0,
                                             "train_energy_kwh": kwh})
    C.save_model(model, C.CKPT / "baseline.pt")
    (C.RESULTS / "baseline.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    md(pd.DataFrame([row]), "baseline")


# ----------------------------------------------------------------------------- task 2
def stage_prune():
    data = C.load_data()
    base = C.load_model(C.CKPT / "baseline.pt")
    rows = []
    for mode in ["global", "layerwise"]:
        for s in SPARSITIES:
            model = copy.deepcopy(base)
            masks = C.make_masks(model, s, mode)
            C.apply_masks(model, masks)
            acc_before = C.accuracy(model, data["Xte"], data["yte"])
            kwh = None
            if s > 0:  # sparsity 0 is just the baseline, no fine-tuning for it
                _, kwh = C.with_energy(lambda: C.train(model, data, epochs(3), lr=5e-4, masks=masks, seed=1,
                                                       tag=f"{mode} {s}"))
            C.apply_masks(model, masks)  # just to be sure the mask is applied
            name = f"{mode}_{s}"
            r = measure(model, data, name, {"type": mode, "target": s, "weight_sparsity": C.weight_sparsity(model),
                                            "test_acc_before_finetune": acc_before, "finetune_energy_kwh": kwh})
            r["param_sparsity"] = 1 - r["nonzero_params"] / rows[0]["params"] if rows else 0.0
            rows.append(r)
            C.save_model(model, C.CKPT / f"{name}.pt")
    base_params = C.param_counts(base)[0]
    for frac in STRUCT:
        model = C.structured_prune(base, frac)
        acc_before = C.accuracy(model, data["Xte"], data["yte"])
        _, kwh = C.with_energy(lambda: C.train(model, data, epochs(3), lr=5e-4, seed=1, tag=f"structured {frac}"))
        name = f"structured_{frac}"
        r = measure(model, data, name, {"type": "structured", "target": frac, "test_acc_before_finetune": acc_before,
                                        "finetune_energy_kwh": kwh, "weight_sparsity": 0.0})
        r["param_sparsity"] = 1 - r["params"] / base_params
        rows.append(r)
        C.save_model(model, C.CKPT / f"{name}.pt")
    # the sparsity 0 row (baseline) is the same for global and layerwise
    df = pd.DataFrame(rows)
    cols = ["model", "type", "target", "weight_sparsity", "param_sparsity", "params", "nonzero_params",
            "test_acc_before_finetune", "test_acc", "val_acc", "size_kb", "latency_b1_ms", "latency_b128_ms", "macs",
            "finetune_energy_kwh"]
    md(df[cols], "prune_results")

    ref = df[(df["type"] == "global") & (df["target"] == 0)]["test_acc"].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for t, style in [("global", "o-"), ("layerwise", "s--"), ("structured", "^-")]:
        d = df[df["type"] == t].sort_values("param_sparsity")
        ax[0].plot(d["param_sparsity"] * 100, d["test_acc"] * 100, style, label=t)
        ax[1].plot(d["param_sparsity"] * 100, d["test_acc_before_finetune"] * 100, style, label=t)
    for a, title in zip(ax, ["After 3 epochs of fine-tuning", "Right after pruning (no fine-tuning)"]):
        a.axhline(ref * 100, color="gray", linestyle=":", label="dense baseline")
        a.set_xlabel("parameters removed (%)"); a.set_ylabel("test accuracy (%)"); a.set_title(title); a.grid(alpha=.4)
    ax[0].legend()
    ax[1].set_ylim(0, 100)
    plt.tight_layout(); plt.savefig(C.RESULTS / "prune_curves.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 3
def fc1_sparse_vs_dense(model, runs=500):
    """Time one matrix-vector product with fc1: dense weight vs the same weight as sparse CSR."""
    try:
        w = model.fc1.weight.detach()
        x = torch.randn(w.shape[1])
        csr = w.to_sparse_csr()
        torch.set_num_threads(1)
        out = {}
        for label, fn in [("dense", lambda: torch.mv(w, x)), ("csr", lambda: torch.mv(csr, x))]:
            for _ in range(20):
                fn()
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e6)
            out[label] = float(np.median(ts))
        return out
    except Exception as e:  # this torch build may not have sparse kernels
        return {"dense": None, "csr": None, "error": str(e)[:80]}


def stage_latency():
    """Latency of all models measured together (see common.robust_latency_ms)."""
    names = ["baseline", "global_0.5", "global_0.9", "global_0.95", "layerwise_0.9", "layerwise_0.95",
             "structured_0.1", "structured_0.25", "structured_0.5", "student_plain_seed0", "student_distilled_seed0"]
    loaded = {}
    for n in names:
        p = C.CKPT / f"{n}.pt"
        if p.exists():
            loaded[n] = C.load_model(p)
    lat1 = C.robust_latency_ms(loaded, 1, rounds=7, runs=60)
    lat128 = C.robust_latency_ms(loaded, 128, rounds=5, runs=10)
    rows, mv = [], []
    for n, m in loaded.items():
        total, nonzero = C.param_counts(m)
        dense, sparse = C.size_bytes(m), C.sparse_size_bytes(m)
        rows.append({"model": n, "params": total, "nonzero_params": nonzero, "weight_sparsity": C.weight_sparsity(m),
                     "dense_size_kb": dense / 1024, "csr_size_kb": sparse / 1024, "csr_vs_dense": sparse / dense,
                     "latency_b1_ms": lat1[n], "latency_b128_ms": lat128[n]})
        if n.startswith(("global", "layerwise")) or n == "baseline":
            r = fc1_sparse_vs_dense(m)
            mv.append({"model": n, "fc1_sparsity": float((m.fc1.weight == 0).float().mean()),
                       "dense_mv_us": r["dense"], "csr_mv_us": r["csr"]})
    md(pd.DataFrame(rows), "latency_size")
    md(pd.DataFrame(mv), "fc1_sparse_matmul")


# ----------------------------------------------------------------------------- task 4
def stage_distill():
    data = C.load_data()
    teacher = C.load_model(C.CKPT / "baseline.pt")
    t_logits = C.logits_of(teacher, data["Xtr"])
    t_row = measure(teacher, data, "teacher (baseline)")
    rows = []
    for seed in SEEDS[:1] if C.QUICK else SEEDS:
        for kind in ["plain", "distilled"]:
            torch.manual_seed(seed)
            s = C.student_model()
            tl = t_logits if kind == "distilled" else None
            _, kwh = C.with_energy(lambda: C.train(s, data, epochs(8), lr=1e-3, teacher_logits=tl, alpha=0.5, T=4.0,
                                                   seed=seed, tag=f"student {kind} seed{seed}"))
            r = measure(s, data, f"student_{kind}", {"seed": seed, "train_energy_kwh": kwh})
            rows.append(r)
            C.save_model(s, C.CKPT / f"student_{kind}_seed{seed}.pt")
    df = pd.DataFrame(rows)
    df["train_energy_kwh"] = pd.to_numeric(df["train_energy_kwh"], errors="coerce")
    df.to_csv(C.RESULTS / "distill_runs.csv", index=False)
    agg = df.groupby("model").agg(params=("params", "first"), size_kb=("size_kb", "first"),
                                  test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
                                  val_acc_mean=("val_acc", "mean"), latency_b1_ms=("latency_b1_ms", "mean"),
                                  latency_b128_ms=("latency_b128_ms", "mean"), macs=("macs", "first"),
                                  train_energy_kwh=("train_energy_kwh", "mean")).reset_index()
    teacher_agg = pd.DataFrame([{"model": "teacher (baseline)", "params": t_row["params"], "size_kb": t_row["size_kb"],
                                 "test_acc_mean": t_row["test_acc"], "test_acc_std": np.nan,
                                 "val_acc_mean": t_row["val_acc"], "latency_b1_ms": t_row["latency_b1_ms"],
                                 "latency_b128_ms": t_row["latency_b128_ms"], "macs": t_row["macs"],
                                 "train_energy_kwh": np.nan}])
    md(pd.concat([teacher_agg, agg], ignore_index=True), "distillation_results")


# ----------------------------------------------------------------------------- task 5
def stage_summary():
    pr = pd.read_csv(C.RESULTS / "prune_results.csv").set_index("model")
    ds = pd.read_csv(C.RESULTS / "distillation_results.csv").set_index("model")
    base = json.loads((C.RESULTS / "baseline.json").read_text())
    lat = pd.read_csv(C.RESULTS / "latency_size.csv").set_index("model")  # latency from task 3

    def L(k):
        return lat.loc[k, "latency_b1_ms"], lat.loc[k, "latency_b128_ms"]
    n_train = 5000 if C.QUICK else 55000

    def row(label, data_txt, params, nonzero, size, macs, lat1, lat128, kwh, acc):
        return {"variant": label, "DATA: training data": data_txt, "MODEL: params": int(params),
                "MODEL: non-zero params": int(nonzero), "MODEL: size (KB)": round(size, 1),
                "COMPUTE: MACs (dense)": macs, "COMPUTE: latency batch 1 (ms)": round(lat1, 3),
                "COMPUTE: latency batch 128 (ms)": round(lat128, 2),
                "ENERGY: training/fine-tune energy (kWh)": kwh, "test accuracy (%)": round(acc * 100, 2)}

    rows = [row("baseline (oversized CNN)", f"{n_train} images, {base['epochs']} epochs", base["params"],
                base["nonzero_params"], base["size_kb"], base["macs"], *L("baseline"),
                base["train_energy_kwh"], base["test_acc"])]
    for name, label in [("global_0.9", "global unstructured pruning 90%"),
                        ("layerwise_0.9", "layer-wise unstructured pruning 90%"),
                        ("structured_0.5", "structured pruning 50% of filters")]:
        r = pr.loc[name]
        rows.append(row(label, f"same data + 3 fine-tune epochs", r["params"], r["nonzero_params"], r["size_kb"],
                        r["macs"], *L(name), r["finetune_energy_kwh"], r["test_acc"]))
    for name, label in [("student_plain", "student, no teacher (~106k params)"),
                        ("student_distilled", "student, distilled (T=4, alpha=0.5)")]:
        r = ds.loc[name]
        rows.append(row(label, f"same data, 8 epochs" + (" + teacher soft labels" if "distilled" in name else ""),
                        r["params"], r["params"], r["size_kb"], r["macs"], *L(name + "_seed0"),
                        r["train_energy_kwh"], r["test_acc_mean"]))
    md(pd.DataFrame(rows), "summary_by_pillars")


STAGES = {"baseline": stage_baseline, "prune": stage_prune, "latency": stage_latency,
          "distill": stage_distill, "summary": stage_summary}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    C.configure(a.quick)
    for s in (STAGES if a.stage == "all" else [a.stage]):
        print(f"\n######## {s} ########")
        STAGES[s]()
