import json
import os

import numpy as np
import pytest

from app.preprocessing import normalize


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict(client, test_set):
    images, labels = test_set
    r = client.post("/predict", json={"image": normalize(images[0]).tolist()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert body["prediction"] == int(labels[0])


@pytest.mark.parametrize("payload", [
    {},
    {"image": "cat"},
    {"image": np.zeros((28, 27)).tolist()},
    {"image": np.full((28, 28), 100.0).tolist()},
    [1, 2, 3],
])
def test_bad_input_gives_400(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert r.json()["detail"]


def test_request_is_logged(client, test_set):
    client.post("/predict", json={"image": normalize(test_set[0][1]).tolist()})
    with open(os.environ["REQUEST_LOG"]) as f:
        rec = json.loads(f.readlines()[-1])
    assert {"time", "input_hash", "prediction", "confidence", "latency_ms"} <= rec.keys()
