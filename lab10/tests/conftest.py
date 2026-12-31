import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

LAB10 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB10))


@pytest.fixture(scope="session")
def test_set():
    d = np.load(LAB10 / "tests" / "fixtures" / "test1000.npz")
    return d["images"], d["labels"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    from app.main import app
    with TestClient(app) as c:
        yield c
