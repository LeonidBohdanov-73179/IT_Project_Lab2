"""Lab 9: benchmarking. Read protocol.md first. Needs the baseline checkpoint from Lab 7. Run from lab09/ :

  python src/run_lab9.py latency    # task 2: p50/p95/p99, histogram, cold start
  python src/run_lab9.py batch      # task 3: throughput vs batch size
  python src/run_lab9.py threads    # task 4: thread scaling
  python src/run_lab9.py roofline   # task 5: matmul and element-wise add
  python src/run_lab9.py energy     # task 6: CodeCarbon
  python src/run_lab9.py runtimes   # task 7: PyTorch vs ONNX Runtime
  python src/run_lab9.py all
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

LAB9 = Path(__file__).resolve().parent.parent
ROOT = LAB9.parent
sys.path.insert(0, str(ROOT / "lab07" / "src"))
import common as C  # noqa: E402

OUT = LAB9 / "results"
CKPT = ROOT / "lab07" / "results" / "checkpoints" / "baseline.pt"
ONNX = OUT / "baseline.onnx"
SEED, WARMUP, REPS = 42, 10, 100


# published peaks: single precision GFLOP/s = cores * base GHz * 32 (two AVX2 FMA units),
# bandwidth = Intel ARK "max memory bandwidth"
PEAKS = {"i3-7100U": (153.6, 34.1), "i5-7200U": (160.0, 34.1), "i5-7300U": (166.4, 34.1), "i7-7500U": (172.8, 34.1)}


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def md(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    txt = df.to_markdown(index=False, floatfmt=".4g")
    (OUT / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def save_environment():
    import psutil
    env = {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
           "logical_cores": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
           "platform": platform.platform()}
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    pkgs = ["numpy", "torch", "onnx", "onnxruntime", "codecarbon", "matplotlib", "pandas"]
    lines = [f"python=={platform.python_version()}", f"platform={platform.platform()}", f"processor={cpu_name()}", ""]
    lines += [f"{p}=={version(p)}" for p in pkgs]
    (OUT / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env


def time_calls(fn, reps=REPS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts)


def pct(ts):
    return {"p50_ms": np.percentile(ts, 50), "p95_ms": np.percentile(ts, 95), "p99_ms": np.percentile(ts, 99)}


def test_images(n):
    return C.load_data()["Xte"][:n]


# ----------------------------------------------------------------------------- task 2
def cold_once():
    """Runs in a fresh process: load the model, time the first calls."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    model = C.load_model(CKPT)
    load_ms = (time.perf_counter() - t0) * 1000
    x = torch.randn(1, 1, 28, 28)
    calls = []
    with torch.no_grad():
        for _ in range(30):
            t0 = time.perf_counter(); model(x); calls.append((time.perf_counter() - t0) * 1000)
    print(json.dumps({"load_ms": load_ms, "calls_ms": calls}))


def stage_latency():
    cold = []
    for _ in range(5):
        r = subprocess.run([sys.executable, __file__, "cold"], capture_output=True, text=True, check=True)
        cold.append(json.loads(r.stdout.strip().splitlines()[-1]))
    model = C.load_model(CKPT)
    X = test_images(REPS)
    torch.set_num_threads(1)
    i = [0]

    def one():
        model(X[i[0] % len(X)].unsqueeze(0))
        i[0] += 1

    with torch.no_grad():
        ts = time_calls(one)
    row = {"runs": len(ts), **pct(ts), "mean_ms": ts.mean(), "std_ms": ts.std(),
           "cold_first_call_ms (median of 5)": np.median([c["calls_ms"][0] for c in cold]),
           "cold_calls_21_30_ms": np.median([np.median(c["calls_ms"][20:]) for c in cold]),
           "model_load_ms": np.median([c["load_ms"] for c in cold])}
    md(pd.DataFrame([row]), "latency")
    pd.DataFrame({"latency_ms": ts}).to_csv(OUT / "latency_raw.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(ts, bins=30)
    for k, v in pct(ts).items():
        ax[0].axvline(v, ls="--", color="k", lw=1)
        ax[0].text(v, ax[0].get_ylim()[1] * 0.9, k[:3], rotation=90, fontsize=8)
    ax[0].set_xlabel("latency (ms)"); ax[0].set_ylabel("count"); ax[0].set_title("single-sample latency, 100 runs")
    first = np.median([c["calls_ms"] for c in cold], axis=0)
    ax[1].plot(range(1, 31), first, marker="o")
    ax[1].set_xlabel("call number in a new process"); ax[1].set_ylabel("latency (ms)"); ax[1].set_title("cold start")
    ax[1].grid(alpha=.4)
    plt.tight_layout(); plt.savefig(OUT / "latency_hist.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 3
def stage_batch():
    model = C.load_model(CKPT)
    X = test_images(128)
    torch.set_num_threads(1)
    rows = []
    with torch.no_grad():
        for b in [1, 2, 4, 8, 16, 32, 64, 128]:
            ts = time_calls(lambda: model(X[:b]))
            rows.append({"batch": b, **pct(ts), "images_per_s": b / np.median(ts) * 1000})
    df = pd.DataFrame(rows)
    md(df, "batch_throughput")
    plt.figure(figsize=(7, 4))
    plt.plot(df["batch"], df["images_per_s"], marker="o")
    plt.xscale("log", base=2); plt.xlabel("batch size"); plt.ylabel("images / s"); plt.grid(alpha=.4)
    plt.title("Throughput vs batch size (1 thread)")
    plt.tight_layout(); plt.savefig(OUT / "batch_throughput.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 4
def stage_threads():
    model = C.load_model(CKPT)
    X = test_images(64)
    n_max = os.cpu_count()
    counts = sorted({t for t in [1, 2, 4, 8, n_max] if t <= n_max})
    rows = []
    with torch.no_grad():
        for b in [1, 64]:
            base = None
            for t in counts:
                torch.set_num_threads(t)
                med = np.median(time_calls(lambda: model(X[:b])))
                base = base or med
                rows.append({"batch": b, "threads": t, "p50_ms": med, "speedup": base / med,
                             "efficiency": base / med / t})
    torch.set_num_threads(1)
    df = pd.DataFrame(rows)
    md(df, "thread_scaling")
    plt.figure(figsize=(6, 5))
    for b, d in df.groupby("batch"):
        plt.plot(d["threads"], d["speedup"], marker="o", label=f"batch {b}")
    plt.plot(counts, counts, "k--", label="ideal")
    plt.xlabel("threads"); plt.ylabel("speedup vs 1 thread"); plt.legend(); plt.grid(alpha=.4)
    plt.tight_layout(); plt.savefig(OUT / "thread_scaling.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 5
def stage_roofline(peak_gflops, peak_bw):
    import psutil
    cores = psutil.cpu_count(logical=False)
    torch.set_num_threads(cores)
    for model_name, (gf, bw) in PEAKS.items():
        if model_name in cpu_name():
            peak_gflops, peak_bw = peak_gflops or gf, peak_bw or bw
    if not (peak_gflops and peak_bw):
        print("CPU not in the PEAKS table: pass --peak-gflops and --peak-bw to get the roofline plot")
    rows = []
    for n in [128, 256, 512, 1024, 2048]:
        a, b = torch.rand(n, n), torch.rand(n, n)
        reps = REPS if n <= 1024 else 20
        t = np.median(time_calls(lambda: torch.mm(a, b), reps=reps)) / 1000
        flops = 2 * n ** 3
        bytes_ = 3 * 4 * n * n
        rows.append({"workload": "matmul", "size": n, "time_ms": t * 1000, "GFLOP/s": flops / t / 1e9,
                     "GB/s": np.nan, "intensity (FLOP/byte)": flops / bytes_})
    for N in [10_000, 100_000, 1_000_000, 10_000_000, 50_000_000]:
        a, b, c = torch.rand(N), torch.rand(N), torch.empty(N)
        reps = REPS if N <= 10_000_000 else 20
        t = np.median(time_calls(lambda: torch.add(a, b, out=c), reps=reps)) / 1000
        rows.append({"workload": "add", "size": N, "time_ms": t * 1000, "GFLOP/s": N / t / 1e9,
                     "GB/s": 3 * 4 * N / t / 1e9, "intensity (FLOP/byte)": 1 / 12})
    df = pd.DataFrame(rows)
    peaks = {"cpu": cpu_name(), "threads": cores, "peak_gflops": peak_gflops, "peak_bandwidth_gb_s": peak_bw}
    (OUT / "peaks.json").write_text(json.dumps(peaks, indent=2), encoding="utf-8")
    md(df, "roofline")
    if peak_gflops and peak_bw:
        x = np.logspace(-2, 3, 200)
        plt.figure(figsize=(8, 5))
        plt.loglog(x, np.minimum(peak_gflops, peak_bw * x), "k", label="roof (peak)")
        for w, m in [("matmul", "o"), ("add", "s")]:
            d = df[df["workload"] == w]
            plt.scatter(d["intensity (FLOP/byte)"], d["GFLOP/s"], marker=m, label=w)
        plt.xlabel("arithmetic intensity (FLOP/byte)"); plt.ylabel("GFLOP/s"); plt.legend(); plt.grid(alpha=.3, which="both")
        plt.tight_layout(); plt.savefig(OUT / "roofline.png", dpi=150); plt.close()
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------- task 6
def stage_energy():
    from codecarbon import OfflineEmissionsTracker
    model = C.load_model(CKPT)
    x = test_images(1)
    torch.set_num_threads(1)
    n = 20_000  # one inference is too short to measure, so we run many and divide
    tracker = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error",
                                      measure_power_secs=2)
    tracker.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n):
            model(x)
    seconds = time.perf_counter() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    kg_per_kwh = d.emissions / d.energy_consumed
    train = json.loads((ROOT / "lab07" / "results" / "baseline.json").read_text())
    rows = [{"run": "training (8 epochs, measured in Lab 7)", "time_s": train["train_time_s"],
             "energy_kWh": train["train_energy_kwh"], "gCO2eq": train["train_energy_kwh"] * kg_per_kwh * 1000},
            {"run": f"inference x {n}", "time_s": seconds, "energy_kWh": d.energy_consumed, "gCO2eq": d.emissions * 1000},
            {"run": "one inference (average)", "time_s": seconds / n, "energy_kWh": d.energy_consumed / n,
             "gCO2eq": d.emissions * 1000 / n}]
    md(pd.DataFrame(rows), "energy")
    info = {"country": "POL", "kgCO2_per_kWh": kg_per_kwh, "cpu_power_W": d.cpu_power, "ram_power_W": d.ram_power,
            "cpu_model_seen_by_codecarbon": d.cpu_model}
    (OUT / "energy_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- task 7
def stage_runtimes():
    import onnxruntime as ort
    model = C.load_model(CKPT)
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(ONNX), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    torch.set_num_threads(1)
    x = test_images(1)
    xn = x.numpy()
    fns = {"pytorch": lambda: model(x), "onnxruntime": lambda: sess.run(None, {"image": xn})}
    rows = []
    with torch.no_grad():
        for run in range(5):
            order = list(fns) if run % 2 == 0 else list(fns)[::-1]
            for name in order:
                rows.append({"runtime": name, "run": run + 1, **pct(time_calls(fns[name]))})
    df = pd.DataFrame(rows).sort_values(["runtime", "run"])
    md(df, "runtime_runs")
    s = df.groupby("runtime")["p50_ms"].agg(["mean", "std", "min", "max"]).reset_index()
    md(s, "runtime_summary")


STAGES = ["latency", "batch", "threads", "roofline", "energy", "runtimes"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "cold"])
    ap.add_argument("--peak-gflops", type=float, help="published peak of your CPU (single precision, all cores)")
    ap.add_argument("--peak-bw", type=float, help="published peak memory bandwidth, GB/s")
    a = ap.parse_args()
    if a.stage == "cold":
        cold_once()
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    seed_all()
    save_environment()
    for s in (STAGES if a.stage == "all" else [a.stage]):
        print(f"\n######## {s} ########")
        if s == "roofline":
            stage_roofline(a.peak_gflops, a.peak_bw)
        else:
            globals()[f"stage_{s}"]()
