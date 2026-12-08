"""Lab 8: quantization and export. Needs the checkpoints from Lab 7 (run it first). Run from lab08/ :

  python src/run_lab8.py manual     # task 1: quantize a weight tensor by hand (8/4/2 bit, per-tensor vs per-channel)
  python src/run_lab8.py dynamic    # task 2: dynamic quantization
  python src/run_lab8.py static     # task 3: static quantization, 500 calibration images
  python src/run_lab8.py onnx       # task 4: ONNX export, 1e-4 check, ONNX Runtime latency
  python src/run_lab8.py variants   # task 6: table of all variants + plots
  python src/run_lab8.py all

--quick is a fast test run (reads lab07/results_quick, writes lab08/results_quick, not for the report).
--backend qnnpack for Apple Silicon (fbgemm is the default for Intel/AMD).
"""
import argparse
import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LAB8 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB8.parent / "lab07" / "src"))
import common as C  # noqa: E402  (code from Lab 7: data, models, measurements)

OUT = LAB8 / "results"
BACKEND = "fbgemm"
PRUNED = "structured_0.5"  # which pruned model from Lab 7 we use as "pruned"


def md(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    try:
        txt = df.to_markdown(index=False, floatfmt=".4g")
    except Exception:
        txt = df.to_string(index=False, float_format=lambda v: f"{v:.4g}")
    (OUT / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def ckpt(name):
    return C.CKPT / f"{name}.pt"


# ----------------------------------------------------------------------------- task 1
def quantize_symmetric(W, bits, per_channel):
    """Symmetric quantization with zero-point 0: scale = max|W| / (2^(bits-1) - 1), q = round(W / scale)."""
    qmax = 2 ** (bits - 1) - 1  # 127, 7, 1
    if per_channel:
        absmax = W.abs().flatten(1).max(dim=1).values.view(-1, *([1] * (W.dim() - 1)))
    else:
        absmax = W.abs().max()
    scale = absmax / qmax
    q = torch.clamp(torch.round(W / scale), -qmax, qmax)
    return q * scale, q.to(torch.int8), scale


def stage_manual():
    model = C.load_model(ckpt("baseline"))
    tensors = {"fc1.weight": model.fc1.weight.detach(), "conv3.weight": model.conv3.weight.detach()}
    rows, example = [], []
    for tname, W in tensors.items():
        for bits in [8, 4, 2]:
            for per_channel in [False, True]:
                deq, q, scale = quantize_symmetric(W, bits, per_channel)
                mse = ((W - deq) ** 2).mean().item()
                rows.append({"tensor": tname, "shape": "x".join(map(str, W.shape)), "bits": bits,
                             "scaling": "per-channel" if per_channel else "per-tensor",
                             "scale (mean)": scale.mean().item(), "MSE": mse,
                             "SQNR (dB)": 10 * np.log10(W.pow(2).mean().item() / max(mse, 1e-30)),
                             "distinct levels used": int(q.unique().numel())})
        deq8, q8, s8 = quantize_symmetric(W, 8, False)
        flat = W.flatten()[:6]
        example.append(f"{tname}: scale = max|W|/127 = {s8.item():.6f}\n"
                       f"  W[:6]          = {[round(v, 5) for v in flat.tolist()]}\n"
                       f"  int8 q[:6]     = {q8.flatten()[:6].tolist()}\n"
                       f"  dequantized[:6]= {[round(v, 5) for v in deq8.flatten()[:6].tolist()]}\n")
    df = pd.DataFrame(rows)
    md(df, "manual_quantization")
    (OUT / "manual_quantization_example.txt").write_text("\n".join(example), encoding="utf-8")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for a, tname in zip(ax, tensors):
        d = df[df["tensor"] == tname]
        for i, sc in enumerate(["per-tensor", "per-channel"]):
            dd = d[d["scaling"] == sc]
            a.bar(np.arange(3) + i * 0.38, dd["MSE"], width=0.38, label=sc)
        a.set_xticks(np.arange(3) + 0.19); a.set_xticklabels(["8-bit", "4-bit", "2-bit"])
        a.set_yscale("log"); a.set_title(f"{tname}: reconstruction MSE"); a.legend(); a.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(OUT / "manual_quantization.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- tasks 2 and 3
def dynamic_quantize(model):
    torch.backends.quantized.engine = BACKEND
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, data, n_calib=500, mode="random", seed=0):
    """Static quantization: fuse layers, add observers, run n_calib train images through, then convert."""
    torch.backends.quantized.engine = BACKEND
    m = copy.deepcopy(model).eval()
    torch.ao.quantization.fuse_modules(m, m.fuse_list(), inplace=True)
    m.qconfig = torch.ao.quantization.get_default_qconfig(BACKEND)
    torch.ao.quantization.prepare(m, inplace=True)
    X, y = data["Xtr"], data["ytr"]
    if mode == "random":
        idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))[:n_calib]
    else:  # bad calibration on purpose: only images of class 0
        idx = (y == 0).nonzero().flatten()[:n_calib]
    with torch.no_grad():
        for i in range(0, len(idx), 100):
            m(X[idx[i:i + 100]])
    torch.ao.quantization.convert(m, inplace=True)
    return m


def evaluate_variant(model, data, name, kind, extra=None):
    """Accuracy and size. Latency is added later for all variants together (add_latency)."""
    row = {"variant": name, "backend": BACKEND if kind != "float" else "-",
           "test_acc": C.accuracy(model, data["Xte"], data["yte"]), "size_kb": C.size_bytes(model) / 1024}
    row.update(extra or {})
    return row


def add_latency(rows, models):
    """models = {variant name: model}. Measured in rounds so the noise affects all variants the same."""
    lat1 = C.robust_latency_ms(models, 1, rounds=7, runs=60)
    lat128 = C.robust_latency_ms(models, 128, rounds=5, runs=10)
    for r in rows:
        r["latency_b1_ms"], r["latency_b128_ms"] = lat1[r["variant"]], lat128[r["variant"]]
    return rows


def models_for_quant():
    return {"baseline": "baseline", "pruned": PRUNED, "distilled": "student_distilled_seed0"}


def stage_dynamic():
    data = C.load_data()
    rows, models = [], {}
    for label, ck in models_for_quant().items():
        f = C.load_model(ckpt(ck))
        q = dynamic_quantize(f)
        rows.append(evaluate_variant(f, data, f"{label} (fp32)", "float", {"checkpoint": ck}))
        rows.append(evaluate_variant(q, data, f"{label} + dynamic int8", "quant",
                                     {"checkpoint": ck, "quantized layers": "nn.Linear only"}))
        models[f"{label} (fp32)"], models[f"{label} + dynamic int8"] = f, q
    md(pd.DataFrame(add_latency(rows, models)), "dynamic_quantization")


def stage_static():
    data = C.load_data()
    rows, models = [], {}
    for label, ck in models_for_quant().items():
        f = C.load_model(ckpt(ck))
        q = static_quantize(f, data, 500, "random")
        n1, n2 = f"{label} (fp32)", f"{label} + static int8 (500 random images)"
        rows.append(evaluate_variant(f, data, n1, "float", {"checkpoint": ck}))
        rows.append(evaluate_variant(q, data, n2, "quant", {"checkpoint": ck}))
        models[n1], models[n2] = f, q
    f = C.load_model(ckpt("baseline"))
    q = static_quantize(f, data, 500, "single_class")
    n3 = "baseline + static int8 (calibrated on class 0 only)"
    rows.append(evaluate_variant(q, data, n3, "quant", {"checkpoint": "baseline"}))
    models[n3] = q
    md(pd.DataFrame(add_latency(rows, models)), "static_quantization")


# ----------------------------------------------------------------------------- task 4
def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_latency_ms(sess, batch=1, runs=100, warmup=10):
    import time
    x = np.random.randn(batch, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"image": x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); sess.run(None, {"image": x}); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def stage_onnx():
    data = C.load_data()
    X = data["Xte"][:1000]
    rows = []
    torch_models = {label: C.load_model(ckpt(ck)) for label, ck in models_for_quant().items()}
    plat = C.robust_latency_ms(torch_models, 1, rounds=7, runs=60)
    for label, ck in models_for_quant().items():
        m = torch_models[label]
        path = OUT / f"{label}.onnx"
        torch.onnx.export(m, torch.randn(1, 1, 28, 28), str(path), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
        sess = ort_session(path)
        with torch.no_grad():
            ref = m(X).numpy()
        out = sess.run(None, {"image": X.numpy()})[0]
        diff = float(np.abs(ref - out).max())
        acc_ort = float((out.argmax(1) == data["yte"][:1000].numpy()).mean())
        rows.append({"model": label, "checkpoint": ck, "max_abs_diff_vs_pytorch": diff, "within_1e-4": diff < 1e-4,
                     "prediction_agreement": float((ref.argmax(1) == out.argmax(1)).mean()),
                     "acc_first_1000_test (ONNX)": acc_ort, "onnx_size_kb": path.stat().st_size / 1024,
                     "pytorch_latency_b1_ms": plat[label], "onnxruntime_latency_b1_ms": ort_latency_ms(sess, 1),
                     "onnxruntime_latency_b128_ms": ort_latency_ms(sess, 128, 20)})
    md(pd.DataFrame(rows), "onnx_validation")


# ----------------------------------------------------------------------------- task 6
def stage_variants():
    data = C.load_data()
    f = {k: C.load_model(ckpt(v)) for k, v in models_for_quant().items()}
    variants = [("baseline", f["baseline"], "float"), ("pruned", f["pruned"], "float"),
                ("distilled", f["distilled"], "float"),
                ("dynamic quant", dynamic_quantize(f["baseline"]), "quant"),
                ("static quant", static_quantize(f["baseline"], data), "quant"),
                ("pruned + dynamic quant", dynamic_quantize(f["pruned"]), "quant"),
                ("pruned + static quant", static_quantize(f["pruned"], data), "quant"),
                ("distilled + dynamic quant", dynamic_quantize(f["distilled"]), "quant"),
                ("distilled + static quant", static_quantize(f["distilled"], data), "quant")]
    rows = [evaluate_variant(m, data, name, kind) for name, m, kind in variants]
    df = pd.DataFrame(add_latency(rows, {name: m for name, m, _ in variants}))
    df["meets 50 ms"] = df["latency_b1_ms"] <= 50
    df["meets 5 MB"] = df["size_kb"] <= 5 * 1024
    md(df, "variant_comparison")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a, col, xl in [(ax[0], "latency_b1_ms", "latency, batch 1 (ms)"), (ax[1], "size_kb", "size on disk (KB, log scale)")]:
        a.scatter(df[col], df["test_acc"] * 100, s=70)
        for _, r in df.iterrows():
            a.annotate(r["variant"], (r[col], r["test_acc"] * 100), textcoords="offset points", xytext=(4, 5), fontsize=8)
        a.set_xlabel(xl); a.set_ylabel("test accuracy (%)"); a.grid(alpha=.4)
    ax[1].set_xscale("log")
    plt.suptitle(f"Accuracy vs latency and size (pruned variant = {PRUNED}, backend {BACKEND})")
    plt.tight_layout(); plt.savefig(OUT / "variant_comparison.png", dpi=150); plt.close()


STAGES = {"manual": stage_manual, "dynamic": stage_dynamic, "static": stage_static,
          "onnx": stage_onnx, "variants": stage_variants}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="fbgemm", choices=["fbgemm", "qnnpack"])
    ap.add_argument("--pruned", default=PRUNED, help="Lab 7 pruned checkpoint name, e.g. structured_0.5 or global_0.9")
    a = ap.parse_args()
    C.configure(a.quick)  # this also sets where the Lab 7 checkpoints are (results or results_quick)
    BACKEND, PRUNED = a.backend, a.pruned
    OUT = LAB8 / ("results_quick" if a.quick else "results")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.quantized.engine = BACKEND
    for s in (STAGES if a.stage == "all" else [a.stage]):
        print(f"\n######## {s} (backend {BACKEND}) ########")
        STAGES[s]()
