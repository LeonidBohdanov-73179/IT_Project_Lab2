"""Lab 11 task 5: corruption test and error slices for the price model, then one fix.

Run from project/ after prepare_data.py and train_baseline.py :  python src/harden.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
RES = ROOT / cfg["paths"]["results"]
PROC = ROOT / cfg["paths"]["processed"]
target, SEED = cfg["data"]["target"], cfg["seed"]


def md(df, name):
    df.to_csv(RES / f"{name}.csv", index=False)
    txt = df.to_markdown(index=False, floatfmt=".4g")
    (RES / f"{name}.md").write_text(txt, encoding="utf-8")
    print(f"\n{name}\n{txt}\n")


def blank(X, cols, frac, rng):
    """Set a random fraction of the cells in `cols` to missing."""
    X = X.copy()
    for c in cols:
        X[c] = X[c].mask(rng.random(len(X)) < frac)
    return X


def corruptions(X, rng):
    yield "clean", X
    for f in [0.1, 0.3, 0.5]:
        yield f"{int(f * 100)}% of all values missing", blank(X, X.columns, f, rng)
    for c in ["squareMeters", "latitude", "city", "buildYear"]:
        if c in X.columns:
            yield f"'{c}' always missing", blank(X, [c], 1.0, rng)
    if "squareMeters" in X.columns:
        for s in [0.05, 0.1]:
            yield f"area typed with {int(s * 100)}% noise", X.assign(
                squareMeters=X["squareMeters"] * (1 + rng.normal(0, s, len(X))))


def mape(y, pred):
    return float(np.mean(np.abs(y - pred) / y) * 100)


def main():
    prep = joblib.load(RES / "preprocessor.joblib")
    pre, cols, names = prep["preprocessor"], prep["X_cols"], prep["feature_names"]
    test = pd.read_csv(PROC / "test_raw_clean.csv")
    train = pd.read_csv(PROC / "train_raw_clean.csv")
    y, ytr = test[target].to_numpy(), train[target].to_numpy()

    def predict(model, X):
        return np.exp(model.predict(pre.transform(X[cols])))

    base = joblib.load(RES / "baseline_hist_gradient_boosting.joblib")

    # fix: train also on a copy of the train set with 20% of the raw values missing,
    # so the model learns what to do with imputed values
    rng = np.random.default_rng(SEED)
    augmented = pd.concat([train[cols], blank(train[cols], cols, 0.2, rng)], ignore_index=True)
    fixed = HistGradientBoostingRegressor(max_iter=cfg["model"]["max_iter"], learning_rate=cfg["model"]["learning_rate"],
                                          random_state=SEED)
    fixed.fit(pre.transform(augmented), np.log(np.concatenate([ytr, ytr])))
    joblib.dump(fixed, RES / "hardened_model.joblib")

    rows = []
    for name, X in corruptions(test[cols], np.random.default_rng(SEED)):
        rows.append({"test condition": name, "MAPE baseline (%)": mape(y, predict(base, X)),
                     "MAPE after fix (%)": mape(y, predict(fixed, X))})
    md(pd.DataFrame(rows), "hardening_corruptions")

    slices = {"price quartile": pd.qcut(test[target], 4, labels=["Q1 cheapest", "Q2", "Q3", "Q4 most expensive"])}
    if "city" in test.columns:
        slices["city"] = test["city"]
    if "squareMeters" in test.columns:
        slices["area m2"] = pd.cut(test["squareMeters"], [0, 40, 60, 80, np.inf], labels=["<=40", "40-60", "60-80", ">80"])
    if "buildYear" in test.columns:
        slices["build year"] = pd.cut(test["buildYear"], [0, 1945, 1990, 2010, np.inf],
                                      labels=["<=1945", "1946-1990", "1991-2010", ">2010"]).astype(str)
    preds = {"baseline": predict(base, test), "after fix": predict(fixed, test)}
    rows = []
    for sname, groups in slices.items():
        groups = np.asarray(groups).astype(str)
        for g in np.unique(groups):
            m = groups == g
            rows.append({"slice": sname, "group": g, "n": int(m.sum()),
                         **{f"MAPE {k} (%)": mape(y[m], p[m]) for k, p in preds.items()},
                         "false good deals (%)": float(np.mean(preds["baseline"][m] * 0.8 >= y[m]) * 100)})
    md(pd.DataFrame(rows).rename(columns={"false good deals (%)": "flagged as good deal (%)"}), "hardening_slices")
    (RES / "hardening_summary.json").write_text(json.dumps({"test_rows": len(test), "augment_missing": 0.2}, indent=2))


if __name__ == "__main__":
    main()
