"""Send normal and then shifted images to the service and run the drift check after each part.
Run from lab10/ :  python scripts/drift_demo.py"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

LAB10 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB10))
from app.preprocessing import normalize  # noqa: E402

LOG, ALERTS = LAB10 / "logs" / "requests.jsonl", LAB10 / "logs" / "alerts.log"
LOG.unlink(missing_ok=True)
ALERTS.unlink(missing_ok=True)
os.environ["REQUEST_LOG"] = str(LOG)
from app.main import app  # noqa: E402

images = np.load(LAB10 / "tests" / "fixtures" / "test1000.npz")["images"].astype(np.float32)
parts = {"normal traffic (test images 0-499)": images[:500],
         "shifted traffic (images 500-999, brightness +0.15)": np.clip(images[500:] + 0.15 * 255, 0, 255)}
out = []
with TestClient(app) as client:
    for name, batch in parts.items():
        for img in batch:
            client.post("/predict", json={"image": normalize(img).tolist()}).raise_for_status()
        r = subprocess.run([sys.executable, "-m", "app.monitoring"], cwd=LAB10, capture_output=True, text=True, check=True)
        out.append(f"{name}\n  {r.stdout.strip()}")
lines = LOG.read_text(encoding="utf-8").splitlines()
out.append("first request log lines:\n  " + "\n  ".join(lines[:3]))
out.append("first shifted request log lines:\n  " + "\n  ".join(lines[500:503]))
(LAB10 / "results" / "drift_demo.log").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
