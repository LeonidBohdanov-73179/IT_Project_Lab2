"""Accuracy on the fixed 1000 test images must stay above Lab 8 accuracy (91.83%) minus 0.02.
MIN_ACC can override the threshold (used to show a failing CI run)."""
import os

import numpy as np
import onnxruntime as ort

from app.main import MODEL_PATH
from app.preprocessing import normalize

THRESHOLD = float(os.getenv("MIN_ACC") or 0.9183 - 0.02)


def test_accuracy_on_fixed_images(test_set):
    images, labels = test_set
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": normalize(images)[:, None]})[0]
    acc = float(np.mean(out.argmax(1) == labels))
    print(f"accuracy {acc:.4f}, threshold {THRESHOLD:.4f}")
    assert acc >= THRESHOLD
