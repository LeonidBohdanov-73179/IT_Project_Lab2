"""Make the small files that tests and monitoring need (they are committed, the dataset is not).
Run from lab10/ :  python scripts/make_fixtures.py"""
import sys
from pathlib import Path

import numpy as np
from torchvision import datasets

LAB10 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB10))
from app.preprocessing import normalize  # noqa: E402

data = str(LAB10.parent / "data")
test = datasets.FashionMNIST(data, train=False, download=True)
train = datasets.FashionMNIST(data, train=True, download=True)
(LAB10 / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
np.savez_compressed(LAB10 / "tests" / "fixtures" / "test1000.npz",
                    images=test.data[:1000].numpy(), labels=test.targets[:1000].numpy())
idx = np.random.default_rng(42).choice(len(train), 10000, replace=False)
np.save(LAB10 / "model" / "reference.npy", normalize(train.data.numpy()[idx]).mean(axis=(1, 2)))
print("saved tests/fixtures/test1000.npz and model/reference.npy")
