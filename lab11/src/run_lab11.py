"""Lab 11: robustness and fairness. Needs the baseline checkpoint from Lab 7. Run from lab11/ :

  python src/run_lab11.py advtrain   # task 2: adversarial training (FGSM eps=0.03)
  python src/run_lab11.py corrupt    # task 1: noise, blur, brightness
  python src/run_lab11.py fgsm       # task 2: FGSM attack on both models
  python src/run_lab11.py fairness   # task 3: Adult, sex and race
  python src/run_lab11.py all
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAB11 = Path(__file__).resolve().parent.parent
ROOT = LAB11.parent
sys.path.insert(0, str(ROOT / "lab07" / "src"))
sys.path.insert(0, str(ROOT / "lab04" / "src"))
import common as C  # noqa: E402
import preprocessing as P  # noqa: E402  (Lab 4)

OUT = LAB11 / "results"
BASE = ROOT / "lab07" / "results" / "checkpoints" / "baseline.pt"
ADV = OUT / "checkpoints" / "adversarial.pt"
SEED = 42


def md(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    txt = df.to_markdown(index=False, floatfmt=".4g")
    (OUT / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def norm(x):
    return (x - C.MEAN) / C.STD


def pixels():
    """Images in [0,1] (corruptions and FGSM work on pixels, normalization happens after)."""
    d = C.load_data()
    back = lambda x: (x * C.STD + C.MEAN).clamp(0, 1)
    return {"Xtr": back(d["Xtr"]), "ytr": d["ytr"], "Xva": back(d["Xva"]), "yva": d["yva"],
            "Xte": back(d["Xte"]), "yte": d["yte"]}


def acc(model, x, y):
    return C.accuracy(model, norm(x), y)


# ----------------------------------------------------------------------------- task 2
def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(norm(x)), y, reduction="sum")
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def fgsm_all(model, x, y, eps, bs=1000):
    model.eval()
    return torch.cat([fgsm(model, x[i:i + bs], y[i:i + bs], eps) for i in range(0, len(x), bs)])


def stage_advtrain(epochs=8, eps=0.03):
    d = pixels()
    torch.manual_seed(SEED)
    model = C.baseline_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    log = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(d["Xtr"]))
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            x, y = d["Xtr"][idx], d["ytr"][idx]
            x_adv = fgsm(model, x, y, eps)
            loss = 0.5 * F.cross_entropy(model(norm(x)), y) + 0.5 * F.cross_entropy(model(norm(x_adv)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        va = acc(model, d["Xva"], d["yva"])
        va_adv = acc(model, fgsm_all(model, d["Xva"], d["yva"], eps), d["yva"])
        log.append({"epoch": ep + 1, "val_acc_clean": va, "val_acc_fgsm_0.03": va_adv})
        print(log[-1], flush=True)
    ADV.parent.mkdir(parents=True, exist_ok=True)
    C.save_model(model, ADV)
    md(pd.DataFrame(log), "adv_training_log")


def both_models():
    return {"baseline": C.load_model(BASE), "adversarial training": C.load_model(ADV)}


def stage_fgsm():
    d = pixels()
    rows = []
    for name, m in both_models().items():
        for eps in [0, 0.01, 0.02, 0.05, 0.1]:
            x = fgsm_all(m, d["Xte"], d["yte"], eps) if eps else d["Xte"]
            rows.append({"model": name, "epsilon": eps, "test_acc": acc(m, x, d["yte"])})
    df = pd.DataFrame(rows)
    md(df, "fgsm")
    plt.figure(figsize=(7, 4))
    for name, g in df.groupby("model", sort=False):
        plt.plot(g["epsilon"], g["test_acc"] * 100, marker="o", label=name)
    plt.xlabel("FGSM epsilon"); plt.ylabel("test accuracy (%)"); plt.grid(alpha=.4); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "fgsm.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 1
def add_noise(x, sigma):
    g = torch.Generator().manual_seed(SEED)
    return (x + sigma * torch.randn(x.shape, generator=g)).clamp(0, 1)


def blur(x, radius):
    if radius == 0:
        return x
    out = []
    for img in (x[:, 0] * 255).round().byte().numpy():
        out.append(np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32))
    return torch.from_numpy(np.stack(out) / 255).unsqueeze(1)


def brightness(x, factor):
    return (x * factor).clamp(0, 1)


def stage_corrupt():
    d = pixels()
    corruptions = [("gaussian noise (sigma)", add_noise, [0, 0.05, 0.1, 0.2]),
                   ("blur (radius)", blur, [0, 1, 2]),
                   ("brightness (factor)", brightness, [0.5, 0.75, 1.0, 1.25, 1.5])]
    models = both_models()
    rows = []
    for cname, fn, levels in corruptions:
        for level in levels:
            x = fn(d["Xte"], level)
            for name, m in models.items():
                rows.append({"corruption": cname, "severity": level, "model": name, "test_acc": acc(m, x, d["yte"])})
    df = pd.DataFrame(rows)
    md(df, "corruption")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for a, (cname, _, _) in zip(ax, corruptions):
        for name, g in df[df["corruption"] == cname].groupby("model", sort=False):
            a.plot(g["severity"], g["test_acc"] * 100, marker="o", label=name)
        a.set_xlabel(cname); a.grid(alpha=.4)
    ax[0].set_ylabel("test accuracy (%)"); ax[0].legend()
    plt.tight_layout(); plt.savefig(OUT / "robustness_curves.png", dpi=150); plt.close()


# ----------------------------------------------------------------------------- task 3
def group_metrics(y, pred, group):
    rows = []
    for g in np.unique(group):
        m = group == g
        rows.append({"group": g, "n": int(m.sum()), "n_positive": int(y[m].sum()),
                     "accuracy": (pred[m] == y[m]).mean(), "positive_rate": pred[m].mean(),
                     "TPR": pred[m & (y == 1)].mean(), "FPR": pred[m & (y == 0)].mean()})
    return pd.DataFrame(rows)


def gaps(t):
    diff = lambda c: t[c].max() - t[c].min()
    return {"demographic_parity_diff": diff("positive_rate"), "equalized_odds_diff": max(diff("TPR"), diff("FPR"))}


def pick_thresholds(score, y, group, target, kind):
    """Threshold per group so that TPR (kind='tpr') or positive rate (kind='rate') on val is close to target."""
    grid = np.linspace(0.01, 0.99, 197)
    out = {}
    for g in np.unique(group):
        s = score[(group == g) & (y == 1)] if kind == "tpr" else score[group == g]
        rates = np.array([(s >= t).mean() for t in grid])
        out[g] = float(grid[np.abs(rates - target).argmin()])
    return out


def stage_fairness():
    df = pd.read_csv(ROOT / "data" / "raw" / "adult_raw.csv")
    y = (df[P.TARGET].astype(str).str.strip().str.rstrip(".") == P.POSITIVE).astype(int).to_numpy()
    idx = np.arange(len(df))
    trva, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
    tr, va = train_test_split(trva, test_size=1 / 7, stratify=y[trva], random_state=SEED)  # 60 / 10 / 30

    prep = P.AdultPreprocessor().fit(df.iloc[tr])
    frame = lambda i: P.add_derived(prep.transform(df.iloc[i]))
    cat = [c for c in P.CATEGORICAL if c not in ("race", "sex")]  # sensitive attributes are not features
    enc = ColumnTransformer([("num", StandardScaler(), P.NUMERIC + P.DERIVED),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    model = LogisticRegression(max_iter=2000, random_state=SEED)
    model.fit(enc.fit_transform(frame(tr)), y[tr])
    s_va = model.predict_proba(enc.transform(frame(va)))[:, 1]
    s_te = model.predict_proba(enc.transform(frame(te)))[:, 1]
    base_va, base_te = (s_va >= 0.5).astype(int), (s_te >= 0.5).astype(int)

    group_rows, summary = [], []

    def report(method, attr, pred):
        g = df[attr].to_numpy()[te]
        t = group_metrics(y[te], pred, g)
        summary.append({"attribute": attr, "method": method, "accuracy": (pred == y[te]).mean(), **gaps(t)})
        group_rows.append(t.assign(attribute=attr, method=method))

    for attr in ["sex", "race"]:
        report("baseline (threshold 0.5)", attr, base_te)
        g_va, g_te = df[attr].to_numpy()[va], df[attr].to_numpy()[te]
        for kind, label, target in [("tpr", "per-group thresholds, equal TPR", base_va[y[va] == 1].mean()),
                                    ("rate", "per-group thresholds, equal positive rate", base_va.mean())]:
            th = pick_thresholds(s_va, y[va], g_va, target, kind)
            print(attr, kind, {k: round(v, 3) for k, v in th.items()})
            report(label, attr, (s_te >= np.array([th[g] for g in g_te])).astype(int))
    groups = pd.concat(group_rows)
    md(groups[["attribute", "method", "group", "n", "n_positive", "accuracy", "positive_rate", "TPR", "FPR"]],
       "fairness_groups")
    md(pd.DataFrame(summary), "fairness_summary")


STAGES = {"advtrain": stage_advtrain, "corrupt": stage_corrupt, "fgsm": stage_fgsm, "fairness": stage_fairness}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for s in (STAGES if a.stage == "all" else [a.stage]):
        print(f"\n######## {s} ########")
        STAGES[s]()
