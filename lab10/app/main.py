"""Lab 10 inference service. Run from lab10/ :  uvicorn app.main:app --port 8000"""
import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.preprocessing import softmax, validate

LAB10 = Path(__file__).resolve().parent.parent
MODEL_PATH = LAB10 / "model" / "model.onnx"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
state = {}
log_lock = threading.Lock()


def log_path():
    return Path(os.getenv("REQUEST_LOG", LAB10 / "logs" / "requests.jsonl"))


@asynccontextmanager
async def lifespan(app):
    # the model is loaded once, when the server starts
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    state["session"] = ort.InferenceSession(str(MODEL_PATH), so, providers=["CPUExecutionProvider"])
    state["version"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
    log_path().parent.mkdir(parents=True, exist_ok=True)
    yield
    state.clear()


app = FastAPI(title="Fashion-MNIST classifier", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": "body must be JSON like {\"image\": [[...28x28...]]}"})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "session" in state, "model_version": state.get("version")}


@app.post("/predict")
def predict(payload: dict = Body(...)):
    t0 = time.perf_counter()
    if "image" not in payload:
        raise HTTPException(400, "missing field 'image'")
    try:
        x = validate(payload["image"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    logits = state["session"].run(None, {"image": x[None, None]})[0]
    probs = softmax(logits)[0]
    pred = int(probs.argmax())
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "input_hash": hashlib.sha256(x.tobytes()).hexdigest()[:16], "prediction": pred,
              "confidence": round(float(probs[pred]), 5),
              "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
              "input_mean": round(float(x.mean()), 5)}  # used by the drift check
    with log_lock, open(log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"probabilities": [float(p) for p in probs], "prediction": pred, "label": CLASSES[pred]}
