import numpy as np

from app.monitoring import check_drift, should_retrain


def test_no_alert_on_same_distribution():
    ref = np.random.default_rng(0).normal(size=5000)
    assert not check_drift(ref, np.random.default_rng(1).normal(size=500))["alert"]


def test_alert_on_shift():
    ref = np.random.default_rng(0).normal(size=5000)
    assert check_drift(ref, np.random.default_rng(1).normal(1.0, 1.0, size=500))["alert"]


def test_retrain_policy():
    assert not should_retrain([True, True, False])[0]
    assert should_retrain([False, True, True, True])[0]
    assert should_retrain([], reference_acc=0.92, recent_acc=0.85)[0]
    assert not should_retrain([], reference_acc=0.92, recent_acc=0.90)[0]
