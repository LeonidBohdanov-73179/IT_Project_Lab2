"""Project data pipeline (same pattern as Lab 4): load -> validate -> deduplicate -> split -> fit preprocessing on
train only -> save processed files + manifest with SHA256 + data statistics for data_card.md.

Run from project/ :  python src/prepare_data.py
"""
import glob
import hashlib
import json
import logging
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
RES = ROOT / cfg["paths"]["results"]
PROC = ROOT / cfg["paths"]["processed"]
RES.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(RES / "pipeline.log", mode="w", encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.info


def sha256_of(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def main():
    seed, d = cfg["seed"], cfg["data"]
    files = sorted(glob.glob(str(ROOT / d["raw_glob"])))
    if not files:
        sys.exit(f"No CSV files match {d['raw_glob']}. Download the dataset from Kaggle "
                 f"('Apartment Prices in Poland') and unzip the CSV file(s) into project/data/raw/.")
    df = pd.concat([pd.read_csv(f).assign(source_file=Path(f).name) for f in files], ignore_index=True)
    raw_rows, raw_cols = df.shape
    log(f"loaded {len(files)} file(s): {raw_rows} rows x {raw_cols} columns")

    target = d["target"]
    if target not in df.columns:
        sys.exit(f"Target column '{target}' not found. Columns: {list(df.columns)}. Fix data.target in config.yaml.")

    # ---- validation (invalid rows are removed and counted)
    missing_pct = (df.isna().mean() * 100).round(2)
    missing_pct = missing_pct[missing_pct > 0].to_dict()
    bad = df[target].isna() | (df[target] < cfg["cleaning"]["min_price"])
    if "squareMeters" in df.columns:
        bad |= df["squareMeters"].isna() | (df["squareMeters"] < cfg["cleaning"]["min_area"])
    n_invalid = int(bad.sum())
    df = df[~bad].copy()
    log(f"removed {n_invalid} invalid rows (missing/implausible price or area)")

    # ---- deduplicate (same listing can appear in several monthly files: keep the latest snapshot)
    before = len(df)
    id_col = d.get("id_col") if d.get("id_col") in df.columns else None
    if id_col:
        df = df.sort_values("source_file").drop_duplicates(subset=id_col, keep="last")
    feature_cols = [c for c in df.columns if c not in d["drop_cols"]]
    df = df.drop_duplicates(subset=feature_cols)
    n_dups = before - len(df)
    log(f"removed {n_dups} duplicate rows")
    df = df.reset_index(drop=True)

    # ---- split 70/15/15, grouped by listing id so one listing never lands in two splits
    groups = df[id_col] if id_col else np.arange(len(df))
    s = cfg["split"]
    gss = GroupShuffleSplit(n_splits=1, test_size=1 - s["train"], random_state=seed)
    tr_idx, tmp_idx = next(gss.split(df, groups=groups))
    tmp = df.iloc[tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=s["test"] / (s["val"] + s["test"]), random_state=seed)
    va_rel, te_rel = next(gss2.split(tmp, groups=(tmp[id_col] if id_col else np.arange(len(tmp)))))
    parts = {"train": df.iloc[tr_idx], "val": tmp.iloc[va_rel], "test": tmp.iloc[te_rel]}
    log({k: len(v) for k, v in parts.items()})

    # ---- preprocessing fitted on train only
    X_cols = [c for c in feature_cols if c != target]
    num_cols = [c for c in X_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in X_cols if c not in num_cols]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)])
    pre.fit(parts["train"][X_cols])
    names = list(pre.get_feature_names_out())
    out_files = []
    for k, part in parts.items():
        X = pd.DataFrame(pre.transform(part[X_cols]), columns=names)
        X[target] = part[target].values
        p = PROC / f"{k}_processed.csv"
        X.to_csv(p, index=False)
        part.to_csv(PROC / f"{k}_raw_clean.csv", index=False)  # raw columns, used for single-row latency tests
        out_files.append(p)
    joblib.dump({"preprocessor": pre, "X_cols": X_cols, "num_cols": num_cols, "cat_cols": cat_cols,
                 "feature_names": names, "target": target}, RES / "preprocessor.joblib")

    digest = sha256_of(out_files)
    stats = {"raw_rows": raw_rows, "raw_cols": raw_cols, "files": [Path(f).name for f in files],
             "invalid_rows_removed": n_invalid, "duplicates_removed": n_dups,
             "rows": {k: len(v) for k, v in parts.items()}, "n_features_after_encoding": len(names),
             "numeric_features": num_cols, "categorical_features": cat_cols, "missing_percent": missing_pct,
             "price_pln": {k: {"median": float(v[target].median()), "mean": float(v[target].mean()),
                               "min": float(v[target].min()), "max": float(v[target].max())} for k, v in parts.items()},
             "cities": (df["city"].value_counts().to_dict() if "city" in df.columns else None)}
    manifest = {"config": cfg, "processed_sha256": digest, "files_hashed": [p.name for p in out_files],
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__}}
    (RES / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (RES / "data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"processed SHA256 = {digest}")
    log("done. Use results/data_stats.json to fill in data_card.md")


if __name__ == "__main__":
    main()
