"""Drift detection and retraining policy. Run from lab10/ :  python -m app.monitoring

The monitored feature is the mean of every input image. The reference is the same feature on training images
(model/reference.npy, made by scripts/make_fixtures.py)."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

LAB10 = Path(__file__).resolve().parent.parent
P_LIMIT, PSI_LIMIT = 0.01, 0.2


def psi(reference, recent, bins=10):
    """Population stability index, bins are quantiles of the reference."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    frac = lambda a: np.clip(np.bincount(np.searchsorted(edges, a), minlength=bins) / len(a), 1e-4, None)
    e, a = frac(reference), frac(recent)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(reference, recent):
    ks = ks_2samp(reference, recent)
    value = psi(reference, recent)
    return {"n": len(recent), "ks_statistic": float(ks.statistic), "p_value": float(ks.pvalue), "psi": value,
            "alert": bool(ks.pvalue < P_LIMIT or value > PSI_LIMIT)}


def should_retrain(daily_alerts, reference_acc=None, recent_acc=None):
    """Retrain if there was a drift alert 3 days in a row, or accuracy dropped by more than 5 points.
    daily_alerts: one bool per day, oldest first. Accuracy needs labelled samples, so it can be None."""
    if len(daily_alerts) >= 3 and all(daily_alerts[-3:]):
        return True, "drift alert for 3 consecutive days"
    if reference_acc is not None and recent_acc is not None and reference_acc - recent_acc > 0.05:
        return True, "accuracy dropped by more than 5 points"
    return False, "no trigger"


def recent_means(log_file, window):
    lines = Path(log_file).read_text(encoding="utf-8").splitlines()[-window:]
    return np.array([json.loads(line)["input_mean"] for line in lines])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=LAB10 / "logs" / "requests.jsonl")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--alerts", default=LAB10 / "logs" / "alerts.log")
    a = ap.parse_args()
    r = check_drift(np.load(LAB10 / "model" / "reference.npy"), recent_means(a.log, a.window))
    line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {'ALERT drift' if r['alert'] else 'OK'} "
            f"n={r['n']} KS={r['ks_statistic']:.3f} p={r['p_value']:.3g} PSI={r['psi']:.3f}")
    Path(a.alerts).parent.mkdir(parents=True, exist_ok=True)
    with open(a.alerts, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
