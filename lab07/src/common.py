"""Common code for Lab 7 and Lab 8: data, model, training, pruning, measurements.
Everything runs on CPU. The dataset is just kept in memory as tensors (no DataLoader) so it's faster.
"""
import copy
import io
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import DeQuantStub, QuantStub
from torch.utils.data import random_split
from torchvision import datasets

LAB_DIR = Path(__file__).resolve().parent.parent
ROOT = LAB_DIR.parent
DATA_DIR = ROOT / "data"
MEAN, STD = 0.2860, 0.3530

RESULTS = LAB_DIR / "results"
CKPT = RESULTS / "checkpoints"
SUBSET = None  # gets set in configure(quick=True)
QUICK = False


def configure(quick=False):
    """quick=True is a fast test run, saves to results_quick/ (these numbers are not for the report)."""
    global RESULTS, CKPT, SUBSET, QUICK
    QUICK = quick
    RESULTS = LAB_DIR / ("results_quick" if quick else "results")
    CKPT = RESULTS / "checkpoints"
    SUBSET = 5000 if quick else None
    RESULTS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- model
class CNN(nn.Module):
    """CNN with configurable size. (32, 64, 128) + hidden 800 is about 1.02M params (baseline / teacher),
    (16, 32) + hidden 64 is about 106k (student). Layers have names so they can be fused in Lab 8."""

    def __init__(self, channels=(32, 64, 128), hidden=800):
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        self.hidden = int(hidden)
        self.n_conv = len(self.channels)
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        cin, size = 1, 28
        for i, c in enumerate(self.channels, 1):
            setattr(self, f"conv{i}", nn.Conv2d(cin, c, 3, padding=1))
            setattr(self, f"relu{i}", nn.ReLU())
            setattr(self, f"pool{i}", nn.MaxPool2d(2))
            cin, size = c, size // 2
        self.area = size * size
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(cin * self.area, self.hidden)
        self.relu_fc = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden, 10)

    def forward(self, x):
        x = self.quant(x)
        for i in range(1, self.n_conv + 1):
            x = getattr(self, f"pool{i}")(getattr(self, f"relu{i}")(getattr(self, f"conv{i}")(x)))
        x = self.fc2(self.relu_fc(self.fc1(self.flatten(x))))
        return self.dequant(x)

    def fuse_list(self):
        return [[f"conv{i}", f"relu{i}"] for i in range(1, self.n_conv + 1)] + [["fc1", "relu_fc"]]


def baseline_model():
    return CNN((32, 64, 128), 800)


def student_model():
    return CNN((16, 32), 64)


def save_model(model, path):
    torch.save({"channels": list(model.channels), "hidden": model.hidden, "state": model.state_dict()}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    m = CNN(ck["channels"], ck["hidden"])
    m.load_state_dict(ck["state"])
    return m.eval()


# ----------------------------------------------------------------------------- data
def load_data(seed=42):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr = datasets.FashionMNIST(str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(str(DATA_DIR), train=False, download=True)

    def prep(d):
        return ((d.data.float() / 255 - MEAN) / STD).unsqueeze(1), d.targets.clone()

    X, y = prep(tr)
    Xte, yte = prep(te)
    gen = torch.Generator().manual_seed(seed)  # same 55k/5k split as in Lab 3 and Lab 6
    a, b = random_split(range(len(X)), [55000, 5000], generator=gen)
    itr, iva = torch.tensor(a.indices), torch.tensor(b.indices)
    data = {"Xtr": X[itr], "ytr": y[itr], "Xva": X[iva], "yva": y[iva], "Xte": Xte, "yte": yte}
    if SUBSET:
        data["Xtr"], data["ytr"] = data["Xtr"][:SUBSET], data["ytr"][:SUBSET]
    return data


@torch.no_grad()
def accuracy(model, X, y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        correct += (model(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(X)


@torch.no_grad()
def logits_of(model, X, bs=1000):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


# ----------------------------------------------------------------------------- training
def train(model, data, epochs, lr=1e-3, bs=128, masks=None, teacher_logits=None,
          alpha=0.5, T=4.0, seed=0, tag="", log=print):
    """Simple Adam training loop.
    masks: {param_name: 0/1 tensor}, used to keep pruned weights at zero.
    teacher_logits: teacher outputs for the train set (computed before), if given we use the distillation
    loss alpha*CE + (1-alpha)*T^2*KL."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    params = dict(model.named_parameters())
    Xtr, ytr = data["Xtr"], data["ytr"]
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        loss_sum, t0 = 0.0, time.perf_counter()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model(Xtr[idx])
            if teacher_logits is None:
                loss = F.cross_entropy(out, ytr[idx])
            else:
                kd = F.kl_div(F.log_softmax(out / T, 1), F.softmax(teacher_logits[idx] / T, 1),
                              reduction="batchmean") * T * T
                loss = alpha * F.cross_entropy(out, ytr[idx]) + (1 - alpha) * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if masks:
                for name, m in masks.items():
                    params[name].grad.mul_(m)
            opt.step()
            if masks:
                with torch.no_grad():
                    for name, m in masks.items():
                        params[name].mul_(m)
            loss_sum += loss.item() * len(idx)
        va = accuracy(model, data["Xva"], data["yva"])
        log(f"  [{tag}] epoch {ep + 1}/{epochs} | loss {loss_sum / n:.4f} | val acc {va * 100:.2f}% "
            f"| {time.perf_counter() - t0:.0f}s")
    return model


def with_energy(fn):
    """Run fn() and return its result + energy in kWh from CodeCarbon (None if codecarbon doesn't work)."""
    tracker = None
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(save_to_file=False, log_level="error", measure_power_secs=2)
        tracker.start()
    except Exception:
        tracker = None
    out = fn()
    kwh = None
    if tracker is not None:
        try:
            tracker.stop()
            kwh = float(tracker.final_emissions_data.energy_consumed)
        except Exception:
            kwh = None
    return out, kwh


# ----------------------------------------------------------------------------- measurements
def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum((p != 0).sum().item() for p in model.parameters())
    return total, nonzero


def size_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def sparse_size_bytes(model):
    """Size if every weight matrix is saved in CSR format (values + column indices + row pointers)."""
    import scipy.sparse as sp
    arrays = {}
    for name, t in model.state_dict().items():
        a = t.detach().cpu().numpy()
        if a.ndim > 1:
            m = sp.csr_matrix(a.reshape(a.shape[0], -1))
            arrays[name + ".data"], arrays[name + ".indices"], arrays[name + ".indptr"] = m.data, m.indices, m.indptr
        else:
            arrays[name] = a
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # no compression, on purpose
    return buf.getbuffer().nbytes


def latency_ms(model, batch=1, runs=100, warmup=10, threads=1):
    """Median forward time in ms (CPU, no_grad, after warm-up)."""
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(prev)
    return float(np.median(times))


def robust_latency_ms(models, batch=1, rounds=7, runs=60, warmup=10, threads=1):
    """Latency for several models at once, because my PC is noisy. models = {name: model}.
    We go through the models in rounds (each round: every model, `runs` calls, median), so background load
    affects all of them about the same. Result is the best round for each model."""
    x = torch.randn(batch, 1, 28, 28)
    res = {k: [] for k in models}
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    for r in range(rounds):
        for k, m in models.items():
            m.eval()
            ts = []
            with torch.no_grad():
                for _ in range(warmup if r == 0 else 3):
                    m(x)
                for _ in range(runs):
                    t0 = time.perf_counter()
                    m(x)
                    ts.append((time.perf_counter() - t0) * 1000)
            res[k].append(float(np.median(ts)))
    torch.set_num_threads(prev)
    return {k: min(v) for k, v in res.items()}


def macs_of(model):
    try:
        import thop
        macs, _ = thop.profile(copy.deepcopy(model).eval(), inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
        return int(macs)
    except Exception:
        return None


# ----------------------------------------------------------------------------- pruning
def prunable(model):
    """Weights of conv and linear layers (biases are not pruned)."""
    return [(n, p) for n, p in model.named_parameters() if p.dim() > 1]


def make_masks(model, sparsity, mode):
    """Mask the smallest `sparsity` fraction of weights by |w|.
    global = one threshold for all layers, layerwise = a separate threshold in each layer."""
    params = prunable(model)
    if sparsity <= 0:
        return {n: torch.ones_like(p) for n, p in params}
    if mode == "global":
        allw = torch.cat([p.detach().abs().flatten() for _, p in params])
        k = max(1, int(sparsity * allw.numel()))
        thr = torch.kthvalue(allw, k).values
        return {n: (p.detach().abs() > thr).float() for n, p in params}
    masks = {}
    for n, p in params:
        w = p.detach().abs()
        k = max(1, int(sparsity * w.numel()))
        thr = torch.kthvalue(w.flatten(), k).values
        masks[n] = (w > thr).float()
    return masks


def apply_masks(model, masks):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, m in masks.items():
            params[n].mul_(m)


def weight_sparsity(model):
    ws = [p for _, p in prunable(model)]
    zeros = sum((p == 0).sum().item() for p in ws)
    return zeros / sum(p.numel() for p in ws)


def structured_prune(model, frac):
    """Throw away the conv filters with the smallest L2 norm in every conv layer and build a new smaller
    network. The input channels of the next layer (and fc1 inputs) are cut to match."""
    keeps = []
    for i in range(1, model.n_conv + 1):
        w = getattr(model, f"conv{i}").weight.detach()
        k = max(1, int(round(w.shape[0] * (1 - frac))))
        keeps.append(torch.topk(w.flatten(1).norm(dim=1), k).indices.sort().values)
    new = CNN([len(k) for k in keeps], model.hidden)
    prev = None
    for i, keep in enumerate(keeps, 1):
        old, nc = getattr(model, f"conv{i}"), getattr(new, f"conv{i}")
        w = old.weight.detach()[keep]
        if prev is not None:
            w = w[:, prev]
        nc.weight.data.copy_(w)
        nc.bias.data.copy_(old.bias.detach()[keep])
        prev = keep
    cols = (prev[:, None] * model.area + torch.arange(model.area)[None, :]).flatten()
    new.fc1.weight.data.copy_(model.fc1.weight.detach()[:, cols])
    new.fc1.bias.data.copy_(model.fc1.bias.detach())
    new.fc2.load_state_dict(model.fc2.state_dict())
    return new
