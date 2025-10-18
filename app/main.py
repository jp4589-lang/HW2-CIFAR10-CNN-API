from pathlib import Path
from typing import Optional
import json, torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from src.infer import load_model, preprocess_image, decode_base64_image, predict_topk

APP_VERSION = "0.1.0"
WEIGHTS_PATH = Path("models/cifar10_cnn.pt")
LABELS_PATH = Path("models/labels.json")

app = FastAPI(title="Assignment 2: CIFAR10 CNN API", version=APP_VERSION)

class PredictJSON(BaseModel):
    image_base64: str
    top_k: Optional[int] = 3

def ensure_model():
    if not WEIGHTS_PATH.exists():
        raise HTTPException(status_code=503, detail="Model weights not found. Train first.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(str(WEIGHTS_PATH), device=device)
    labels = json.loads(LABELS_PATH.read_text()) if LABELS_PATH.exists() else [str(i) for i in range(10)]
    return model, labels

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/version")
def version():
    return {"app_version": APP_VERSION}

@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    model, labels = ensure_model()
    x = preprocess_image(await file.read())
    idx, conf = predict_topk(model, x, k=top_k)
    return {"predictions": [{"label": labels[i] if i < len(labels) else str(i), "confidence": float(c)} for i, c in zip(idx, conf)]}

@app.post("/predict_json")
async def predict_json(body: PredictJSON):
    model, labels = ensure_model()
    x = preprocess_image(decode_base64_image(body.image_base64))
    idx, conf = predict_topk(model, x, k=body.top_k or 3)
    return {"predictions": [{"label": labels[i] if i < len(labels) else str(i), "confidence": float(c)} for i, c in zip(idx, conf)]}
