"""Phase 3: the model as a network service (the 'target system' the Kali attacker will hit).

Run from the repo root:
    MODEL_PATH=weights/baseline.pt uvicorn api.app:app --host 0.0.0.0 --port 8000

Config (environment variables):
    MODEL_PATH          weights file (default weights/baseline.pt)
    RETURN_MODE         what the attacker sees: "all" (10 probabilities), "top1" (label + confidence, default),
                        or "label" (label only = hardest case for an attacker)
    RATE_LIMIT_PER_MIN  max requests per client IP per minute; 0 = off (default). Used as a defence in Phase 5.
Images must be 32x32 PNG (lossless, so tiny perturbations are not destroyed by JPEG compression).
"""
import io, os, sys, threading, time
from collections import defaultdict, deque

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CLASSES, make_model

MODEL_PATH = os.getenv("MODEL_PATH", "weights/baseline.pt")
RETURN_MODE = os.getenv("RETURN_MODE", "top1")
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "0"))
MAX_BYTES = 100_000

if RETURN_MODE not in ("all", "top1", "label"):
    raise SystemExit("RETURN_MODE must be all, top1 or label")

torch.set_num_threads(2)
model = make_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

app = FastAPI(title="CIFAR-10 classifier (adversarial ML lab target)")
_lock = threading.Lock()
_total = 0
_hits = defaultdict(deque)   # ip -> timestamps of recent requests


def _check_rate(ip: str):
    if RATE_LIMIT <= 0:
        return
    now = time.time()
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        q.append(now)


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL_PATH), "return_mode": RETURN_MODE,
            "rate_limit_per_min": RATE_LIMIT, "queries_served": _total}


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    global _total
    _check_rate(request.client.host if request.client else "unknown")

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "not a valid image")
    if img.format != "PNG":
        raise HTTPException(415, "send a PNG (JPEG would destroy small perturbations)")
    img = img.convert("RGB")
    if img.size != (32, 32):
        raise HTTPException(400, "image must be 32x32")

    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = int(probs.argmax())
    with _lock:
        _total += 1

    if RETURN_MODE == "label":
        return {"label": CLASSES[top]}
    out = {"label": CLASSES[top], "confidence": round(float(probs[top]), 4)}
    if RETURN_MODE == "all":
        out["probabilities"] = {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}
    return out
