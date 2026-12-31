from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

LAB10 = Path(__file__).resolve().parent.parent
image = np.load(LAB10 / "tests" / "fixtures" / "test1000.npz")["images"][0]
PAYLOAD = {"image": ((image.astype(np.float32) / 255 - 0.2860) / 0.3530).tolist()}


class Client(HttpUser):
    wait_time = constant(0)  # every user sends the next request right after the answer

    @task
    def predict(self):
        self.client.post("/predict", json=PAYLOAD)
